"""Physics-informed (GSE) LoRA pre-training of MolFormer, label-free with respect to solubility (configs/physics.yaml).

Model: MolFormer truncated at its best probe layer, LoRA on the attention projections, masked-mean pooling, three
heads h_P (logP), h_M (melting point) and h_S (logS). Loss on a batch B of molecules (M subset of B has a melting point):

    L = l_P * mean_B (zP_hat - zP)^2 + l_M * mean_M (zM_hat - zM)^2 + l_G * mean_B | logS_hat - (0.5 - 0.01 (MP_hat - 25) - logP_hat) |

where zP is Crippen logP standardised, zM the melting point standardised, and the last term is the residual of
Yalkowsky's General Solubility Equation evaluated at the model's own logP_hat and MP_hat (PINN-style collocation).
Variants (configs/physics.yaml -> variants): ``bradley`` (experimental MP, cohort structures as label-free collocation
points), ``gdb17_gse`` (Crippen logP + Joback Tm on a GDB-17 sample; fully structure-derived, no cohort molecule seen),
``gdb17_logp`` (ablation: logP head only). No experimental solubility value is used anywhere.
Afterwards the adapted encoder's pooled hidden states for the cohort are written as a latent set for the probe pipeline,
the logS head (if trained) is evaluated zero-shot on every split/fold, and the adapters are saved for a warm-started
supervised LoRA run (train_lora.py --init-adapters).

    python src/solu/lora/physics_pretrain.py --variant bradley|gdb17_gse|gdb17_logp [--smoke]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from solu.analysis.metrics import write_preds  # noqa: E402
from solu.baselines import common  # noqa: E402
from solu.baselines.common import iter_folds, load_cohort, load_split, record_cost, version_tag  # noqa: E402
from solu.latents.pooling import masked_mean  # noqa: E402
from solu.lora.model import count_trainable, truncate_encoder  # noqa: E402
from solu.lora.train_lora import CFG as LCFG, ENCODERS, tokenize  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
CFG = yaml.safe_load((ROOT / "configs" / "physics.yaml").read_text(encoding="utf-8"))
RESULTS = ROOT / "results"
LATENTS = ROOT / "latents"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
H, T = CFG["heads"], CFG["training"]


def gse(mp_c: torch.Tensor, logp: torch.Tensor) -> torch.Tensor:
    """General Solubility Equation (Yalkowsky): logS = 0.5 - 0.01 (MP - 25) - logP, MP in deg C."""
    return 0.5 - 0.01 * (mp_c - 25.0) - logp


class PhysicsHeads(nn.Module):
    def __init__(self, d: int, hidden: int):
        super().__init__()
        self.heads = nn.ModuleDict({k: nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.Linear(hidden, 1)) for k in ("logp", "mp", "logs")})

    def forward(self, pooled):
        return {k: head(pooled).squeeze(-1) for k, head in self.heads.items()}


class PhysicsModel(nn.Module):
    def __init__(self, encoder, d):
        super().__init__()
        self.encoder = encoder
        self.heads = PhysicsHeads(d, H["hidden"])

    def pooled(self, ids, att, pool):
        out = self.encoder(input_ids=ids, attention_mask=att, output_hidden_states=True)
        return masked_mean(out.hidden_states[-1].float(), pool), out.hidden_states

    def forward(self, ids, att, pool):
        pooled, _ = self.pooled(ids, att, pool)
        z = self.heads(pooled.to(self.heads.heads["logp"][0].weight.dtype))
        logp = H["logp_scale"][0] + H["logp_scale"][1] * z["logp"].float()
        mp = H["mp_scale"][0] + H["mp_scale"][1] * z["mp"].float()
        logs = H["logs_scale"][0] + H["logs_scale"][1] * z["logs"].float()
        return dict(logp=logp, mp=mp, logs=logs)


def build(best_layer: int):
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModel, AutoTokenizer

    spec = ENCODERS[CFG["encoder"]]
    tokenizer = AutoTokenizer.from_pretrained(spec["repo"], trust_remote_code=spec["remote"], padding_side="right")
    base = AutoModel.from_pretrained(spec["repo"], trust_remote_code=spec["remote"], dtype=torch.float32)
    base = truncate_encoder(base, best_layer)
    lcfg = LoraConfig(r=CFG["lora"]["rank"], lora_alpha=CFG["lora"]["alpha_multiplier"] * CFG["lora"]["rank"], lora_dropout=CFG["lora"]["dropout"],
                      target_modules=LCFG["lora"]["targets"][spec["family"]], bias="none")
    base = get_peft_model(base, lcfg)
    model = PhysicsModel(base, base.config.hidden_size).to(DEVICE)
    return tokenizer, model, spec


def batch_loss(pred, logp_true, mp_true, has_mp, lam):
    lp = ((pred["logp"] - logp_true) / H["logp_scale"][1]) ** 2
    lm = ((pred["mp"] - mp_true) / H["mp_scale"][1]) ** 2
    lg = (pred["logs"] - gse(pred["mp"], pred["logp"])).abs()
    n_mp = has_mp.sum().clamp(min=1)
    terms = dict(logp=lp.mean(), mp=(lm * has_mp).sum() / n_mp, gse=lg.mean())
    total = lam["logp"] * terms["logp"] + lam["mp"] * terms["mp"] + lam["gse"] * terms["gse"]
    return total, terms


@torch.no_grad()
def predict(model, ids, att, pool, batch=128):
    model.eval()
    out = {k: [] for k in ("logp", "mp", "logs")}
    for i in range(0, len(ids), batch):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            p = model(ids[i:i + batch].to(DEVICE), att[i:i + batch].to(DEVICE), pool[i:i + batch].to(DEVICE))
        for k in out:
            out[k].append(p[k].float().cpu())
    return {k: torch.cat(v).numpy() for k, v in out.items()}


def training_pool(variant: dict, cohort: pd.DataFrame, smoke: bool) -> pd.DataFrame:
    """Rows: smiles, logp (Crippen), mp (deg C, 0 when absent), has_mp, is_val. Never a solubility label."""
    if variant["source"] == "bradley":
        bradley = pd.read_parquet(ROOT / "data" / "interim" / "bradley_mp.parquet")
        labelled = bradley[~bradley["in_cohort"]].reset_index(drop=True)
        rng = np.random.default_rng(CFG["bradley"]["seed"])
        is_val = rng.random(len(labelled)) < CFG["bradley"]["validation_fraction"]
        frame = pd.DataFrame(dict(smiles=labelled["canonical_smiles"], logp=labelled["clogp"], mp=labelled["mp_c"], has_mp=1.0, is_val=is_val))
    elif variant["source"] == "gdb17":
        gdb = pd.read_parquet(ROOT / "data" / "interim" / "gdb17_sample.parquet")
        rng = np.random.default_rng(CFG["gdb17"]["seed"])
        is_val = rng.random(len(gdb)) < CFG["gdb17"]["validation_fraction"]
        frame = pd.DataFrame(dict(smiles=gdb["canonical_smiles"], logp=gdb["clogp"], mp=gdb["joback_tm_c"], has_mp=1.0, is_val=is_val))
    else:
        raise SystemExit(f"unknown source {variant['source']}")
    if smoke:
        frame = frame.iloc[:512]
    if variant["collocate_cohort"]:
        coll = pd.DataFrame(dict(smiles=cohort["canonical_smiles"], logp=cohort["clogp"], mp=0.0, has_mp=0.0, is_val=False))
        frame = pd.concat([frame, coll.iloc[-256:] if smoke else coll], ignore_index=True)
    return frame.reset_index(drop=True)


def run(variant_name: str, smoke=False, version=None):
    variant = CFG["variants"][variant_name]
    lam = variant["lambda"]
    torch.manual_seed(T["seed"])
    np.random.seed(T["seed"])
    best_layer = json.loads((RESULTS / "best_layers.json").read_text(encoding="utf-8"))[CFG["encoder"]]["best_layer"]
    cohort = load_cohort(version)
    pool_df = training_pool(variant, cohort, smoke)
    tokenizer, model, spec = build(best_layer)
    ids, att, pool = tokenize(tokenizer, pool_df["smiles"].tolist(), spec["template"], T["max_length"], spec["remote"])
    logp_t = torch.tensor(pool_df["logp"].to_numpy(), dtype=torch.float32)
    mp_t = torch.tensor(pool_df["mp"].to_numpy(), dtype=torch.float32)
    has_mp = torch.tensor(pool_df["has_mp"].to_numpy(), dtype=torch.float32)
    train_idx = np.flatnonzero(~pool_df["is_val"].to_numpy())
    val_idx = np.flatnonzero(pool_df["is_val"].to_numpy())
    head_params = list(model.heads.parameters())
    lora_params = [p for n, p in model.encoder.named_parameters() if p.requires_grad]
    opt = torch.optim.AdamW([dict(params=head_params, lr=T["lr_head"]), dict(params=lora_params, lr=T["lr_lora"])], weight_decay=T["weight_decay"])
    epochs = 1 if smoke else variant["epochs"]
    steps_per_epoch = math.ceil(len(train_idx) / T["batch_size"])
    total = steps_per_epoch * epochs
    warm = max(1, int(T["warmup_fraction"] * total))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: s / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    history, best, best_state, bad = [], np.inf, None, 0
    print(f"[physics:{variant_name}] encoder {CFG['encoder']} layer {best_layer}, r={CFG['lora']['rank']}, lambda {lam}, trainable {count_trainable(model):,}; "
          f"train {len(train_idx):,} molecules ({int(has_mp[train_idx].sum()):,} with MP), val {len(val_idx):,}", flush=True)
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(len(train_idx))
        sums = dict(logp=0.0, mp=0.0, gse=0.0)
        for i in range(0, len(train_idx), T["batch_size"]):
            idx = torch.as_tensor(train_idx)[perm[i:i + T["batch_size"]]]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = model(ids[idx].to(DEVICE), att[idx].to(DEVICE), pool[idx].to(DEVICE))
            loss, terms = batch_loss(pred, logp_t[idx].to(DEVICE), mp_t[idx].to(DEVICE), has_mp[idx].to(DEVICE), lam)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head_params + lora_params, 1.0)
            opt.step()
            sched.step()
            for k in sums:
                sums[k] += float(terms[k]) * len(idx)
        pv = predict(model, ids[val_idx], att[val_idx], pool[val_idx])
        val = dict(mp_mae_c=float(np.mean(np.abs(pv["mp"] - mp_t[val_idx].numpy()))), logp_mae=float(np.mean(np.abs(pv["logp"] - logp_t[val_idx].numpy()))),
                   gse_residual=float(np.mean(np.abs(pv["logs"] - gse(torch.tensor(pv["mp"]), torch.tensor(pv["logp"])).numpy()))))
        val_loss = (val["mp_mae_c"] / H["mp_scale"][1] if lam["mp"] > 0 else 0.0) + (val["logp_mae"] / H["logp_scale"][1])
        row = dict(epoch=epoch, **{f"train_{k}": v / len(train_idx) for k, v in sums.items()}, **val, val_loss=val_loss, seconds=round(time.monotonic() - started, 1))
        history.append(row)
        print(f"    epoch {epoch}: train logP {row['train_logp']:.3f} MP {row['train_mp']:.3f} GSE {row['train_gse']:.3f} | "
              f"val MP MAE {val['mp_mae_c']:.1f} C, logP MAE {val['logp_mae']:.3f}, residual {val['gse_residual']:.3f} ({row['seconds']}s)", flush=True)
        if val_loss < best - 1e-4:
            best, bad = val_loss, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if "lora" in k or k.startswith("heads")}
        else:
            bad += 1
            if bad >= T["patience"]:
                break
    model.load_state_dict(best_state, strict=False)
    seconds = time.monotonic() - started
    peak = torch.cuda.max_memory_allocated() / 1e9
    # ---- save adapters + heads ---------------------------------------------------------------------------------
    out_dir = ROOT / variant["adapters_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    model.encoder.save_pretrained(out_dir)
    torch.save(model.heads.state_dict(), out_dir / "heads.pt")
    # ---- latents for the probe pipeline (cohort order, all kept layers, same pooling as extraction) --------------
    tag = version_tag(version)
    name = variant["latents_name"]
    c_ids, c_att, c_pool = tokenize(tokenizer, cohort["canonical_smiles"].tolist(), spec["template"], CFG["outputs"]["extract_max_length"], spec["remote"])
    model.eval()
    layers = None
    with torch.no_grad():
        for i in range(0, len(cohort), 128):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, hs = model.pooled(c_ids[i:i + 128].to(DEVICE), c_att[i:i + 128].to(DEVICE), c_pool[i:i + 128].to(DEVICE))
            pooled = [masked_mean(h.float(), c_pool[i:i + 128].to(DEVICE)).to(torch.float16).cpu().numpy() for h in hs]
            if layers is None:
                layers = [[] for _ in pooled]
            for k, arr in enumerate(pooled):
                layers[k].append(arr)
    lat_dir = LATENTS / name
    lat_dir.mkdir(parents=True, exist_ok=True)
    for k, chunks in enumerate(layers):
        np.save(lat_dir / f"layer_{k:02d}.npy", np.concatenate(chunks))
    meta = dict(model_id=spec["repo"], name=name.split("_")[0], input="smiles", template=spec["template"], adapted=f"physics LoRA variant {variant_name} (configs/physics.yaml)",
                dtype_model="torch.float32 + bf16 autocast", dtype_store="float16", n=len(cohort), d=int(layers[0][0].shape[1]), n_layers=len(layers),
                layer_00="embedding output", pooling="mean over non-special tokens", max_length=CFG["outputs"]["extract_max_length"], order="cohort.parquet row order",
                cohort_version=common.resolve_version(version), first_inchikey=str(cohort["inchikey"].iloc[0]), created=dt.datetime.now().isoformat(timespec="seconds"),
                truncated_at_layer=best_layer, variant=variant)
    (lat_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    # ---- zero-shot logS head (if trained) and the Crippen-only GSE reference on every split / fold --------------
    pc = predict(model, c_ids, c_att, c_pool)
    y = cohort["logS"].to_numpy(dtype=np.float32)
    keys = cohort["inchikey"].to_numpy()
    clogp_only = gse(torch.full((len(cohort),), 25.0), torch.tensor(cohort["clogp"].to_numpy(dtype=np.float32))).numpy()
    for split_name in ("random", "scaffold", "size"):
        split = load_split(split_name, version)
        for repeat, fold, _, _, test in iter_folds(split, cohort, None):
            if variant.get("zero_shot_model"):
                write_preds(variant["zero_shot_model"], split_name, fold, repeat, keys[test], y[test], pc["logs"][test], version=tag)
            write_preds(CFG["outputs"]["clogp_baseline_model"], split_name, fold, repeat, keys[test], y[test], clogp_only[test], version=tag)
    zero_shot_mae = float(np.mean(np.abs(pc["logs"] - y))) if variant.get("zero_shot_model") else None
    report = dict(variant=variant_name, config=variant, encoder=CFG["encoder"], best_layer=best_layer, rank=CFG["lora"]["rank"], trainable_params=count_trainable(model),
                  n_train=int(len(train_idx)), n_train_with_mp=int(has_mp[train_idx].sum()), n_val=int(len(val_idx)), epochs_run=len(history), best_val_loss=best, history=history,
                  seconds=round(seconds, 1), peak_gpu_gb=round(peak, 2), cohort_zero_shot_mae=zero_shot_mae, cohort_clogp_only_mae=float(np.mean(np.abs(clogp_only - y))),
                  cohort_pred_mp_c=dict(mean=float(pc["mp"].mean()), sd=float(pc["mp"].std())), cohort_pred_logp_vs_crippen_mae=float(np.mean(np.abs(pc["logp"] - cohort["clogp"].to_numpy()))),
                  heads=H, training=T, smoke=smoke)
    (RESULTS / f"physics_pretrain_{variant_name}{'_smoke' if smoke else ''}.json").write_text(json.dumps(report, indent=2, default=float) + "\n", encoding="utf-8")
    if not smoke:
        record_cost(f"physics_pretrain_{variant_name}", "all", seconds, "cuda", peak_gpu_gb=round(peak, 2), trainable_params=count_trainable(model))
        common.update_manifest(f"physics_{variant_name}", {k: v for k, v in report.items() if k != "history"})
    zs = f"{zero_shot_mae:.3f}" if zero_shot_mae is not None else "n/a"
    print(f"[physics:{variant_name}] done in {seconds:.0f}s, peak {peak:.2f} GB; cohort zero-shot MAE {zs} (Crippen-only GSE {report['cohort_clogp_only_mae']:.3f}); "
          f"latents -> {lat_dir}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", default="bradley", choices=list(CFG["variants"]))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--version", default=None)
    args = parser.parse_args()
    run(args.variant, args.smoke, args.version)

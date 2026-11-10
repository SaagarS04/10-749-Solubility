"""Stage 6 - LoRA fine-tuning of the chosen encoder (Qwen3-4B SMILES or MolFormer), truncated at its best
probe layer, plus the matched head-only run.

Choice rule (configs/lora.yaml): lower scaffold best-layer ridge inner-validation MAE from results/best_layers.json,
ties -> MolFormer. Per fold: bf16 base weights (QLoRA 4-bit NF4 if a profiled step exceeds the memory threshold),
gradient checkpointing, PEFT LoRA on attention projections (r in {4, 16}, alpha = 2r, dropout 0.05), head lr 1e-3,
LoRA lr 1e-4, AdamW, cosine schedule with 5 % warm-up, effective batch 32, max 20 epochs, early stopping on
inner-validation MAE (patience 3). Head-only = frozen encoder, same truncation and head.

Predictions: results/preds/{lora_r4,lora_r16,headonly}_{split}_fold{k}_seed0.csv. Run log: results/lora_runs.csv.

    python src/solu/lora/train_lora.py [--encoder qwen3-4b_smiles|molformer_smiles] [--ranks 4 16] [--head-only]
                                       [--splits scaffold random] [--smoke] [--profile-only]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from solu.analysis.metrics import pred_path, write_preds  # noqa: E402
from solu.baselines import common  # noqa: E402
from solu.baselines.common import iter_folds, load_cohort, load_split, record_cost, version_tag  # noqa: E402
from solu.latents.pooling import molecule_token_mask, template_spans  # noqa: E402
from solu.lora.model import EncoderRegressor, count_trainable, truncate_encoder  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
CFG = yaml.safe_load((ROOT / "configs" / "lora.yaml").read_text(encoding="utf-8"))
XCFG = yaml.safe_load((ROOT / "configs" / "extract.yaml").read_text(encoding="utf-8"))
RESULTS = ROOT / "results"
DEVICE = torch.device("cuda")
T = CFG["training"]

ENCODERS = {
    "qwen3-4b_smiles": dict(repo="Qwen/Qwen3-4B", family="qwen3-4b", template=XCFG["templates"]["smiles"], remote=False),
    "molformer_smiles": dict(repo=XCFG["molformer"]["id"], family="molformer", template="{smiles}", remote=True),
}


def choose_encoder() -> tuple[str, dict]:
    best = json.loads((RESULTS / "best_layers.json").read_text(encoding="utf-8"))
    scores = {c: best[c]["val_mae"] for c in CFG["choice"]["candidates"] if c in best}
    if not scores:
        raise SystemExit("run the probes first (results/best_layers.json)")
    ordered = sorted(scores.items(), key=lambda kv: (round(kv[1], 4), 0 if kv[0].startswith("molformer") else 1))
    chosen = ordered[0][0]
    report = dict(candidates=scores, chosen=chosen, rule=CFG["choice"]["criterion"], best_layer=best[chosen]["best_layer"])
    (RESULTS / "lora_choice.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[lora] choice: {report}", flush=True)
    return chosen, best[chosen]


def tokenize(tokenizer, strings, template, max_length, remote):
    texts, starts, ends = template_spans(template, strings)
    if remote:  # MolFormer tokenizer: special tokens flagged, no template
        enc = tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=max_length, return_special_tokens_mask=True)
        pool = enc["attention_mask"].bool() & ~enc.pop("special_tokens_mask").bool()
    else:
        enc = tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=max_length, return_offsets_mapping=True)
        pool = molecule_token_mask(enc.pop("offset_mapping"), enc["attention_mask"], starts, ends)
    return enc["input_ids"], enc["attention_mask"], pool


def build(encoder_name, best_layer, rank, head_only, qlora, y_mean, y_std, init_adapters=None):
    from transformers import AutoModel, AutoTokenizer

    spec = ENCODERS[encoder_name]
    tokenizer = AutoTokenizer.from_pretrained(spec["repo"], trust_remote_code=spec["remote"], padding_side="right")
    kwargs = dict(trust_remote_code=spec["remote"])
    if qlora:
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
        kwargs["device_map"] = {"": 0}
    else:
        kwargs["dtype"] = getattr(torch, T["dtype"]) if spec["family"].startswith("qwen") else torch.float32
    base = AutoModel.from_pretrained(spec["repo"], **kwargs)
    base = truncate_encoder(base, best_layer)
    if T["gradient_checkpointing"] and hasattr(base, "gradient_checkpointing_enable"):
        try:
            base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            base.gradient_checkpointing_enable()
    if hasattr(base, "config"):
        base.config.use_cache = False
    if init_adapters:
        # warm start from saved adapters (e.g. the GSE physics stage); head-only keeps them frozen, LoRA keeps training them
        from peft import PeftModel

        base = PeftModel.from_pretrained(base, str(init_adapters), is_trainable=not head_only)
        if head_only:
            for p in base.parameters():
                p.requires_grad_(False)
        elif T["gradient_checkpointing"]:
            base.enable_input_require_grads()
    elif head_only:
        for p in base.parameters():
            p.requires_grad_(False)
    else:
        from peft import LoraConfig, get_peft_model

        if qlora:
            from peft import prepare_model_for_kbit_training

            base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=T["gradient_checkpointing"])
        lcfg = LoraConfig(r=rank, lora_alpha=CFG["lora"]["alpha_multiplier"] * rank, lora_dropout=CFG["lora"]["dropout"],
                          target_modules=CFG["lora"]["targets"][spec["family"]], bias="none")
        base = get_peft_model(base, lcfg)
        if T["gradient_checkpointing"]:
            base.enable_input_require_grads()
    model = EncoderRegressor(base, base.config.hidden_size, T["head"], T["head_hidden"], y_mean, y_std)
    if not qlora:
        model.to(DEVICE)
    else:
        model.head.to(DEVICE)
        model.y_mean, model.y_std = model.y_mean.to(DEVICE), model.y_std.to(DEVICE)
    return tokenizer, model, spec


def evaluate(model, ids, att, pool, y, batch):
    model.eval()
    out = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(ids), batch):
            out.append(model.predict_logS(ids[i:i + batch].to(DEVICE), att[i:i + batch].to(DEVICE), pool[i:i + batch].to(DEVICE)).float().cpu())
    pred = torch.cat(out).numpy()
    return pred, float(np.mean(np.abs(pred - y)))


def train_fold(encoder_name, best_layer, rank, head_only, strings, y, train, val, test, qlora, max_epochs, profile_only=False, init_adapters=None):
    torch.manual_seed(T["seed"])
    np.random.seed(T["seed"])
    y_mean, y_std = float(y[train].mean()), float(y[train].std())
    tokenizer, model, spec = build(encoder_name, best_layer, rank, head_only, qlora, y_mean, y_std, init_adapters)
    ids, att, pool = tokenize(tokenizer, strings, spec["template"], T["max_length"], spec["remote"])
    yt = torch.tensor(y, dtype=torch.float32)
    head_params = list(model.head.parameters())
    lora_params = [p for n, p in model.encoder.named_parameters() if p.requires_grad]
    groups = [dict(params=head_params, lr=T["lr_head"])]
    if lora_params:
        groups.append(dict(params=lora_params, lr=T["lr_lora"]))
    opt = torch.optim.AdamW(groups, weight_decay=T["weight_decay"])
    steps_per_epoch = math.ceil(len(train) / (T["batch_size"] * T["grad_accumulation"]))
    total = steps_per_epoch * max_epochs
    warm = max(1, int(T["warmup_fraction"] * total))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: s / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    torch.cuda.reset_peak_memory_stats()
    best, best_state, bad, best_epoch, step = np.inf, None, 0, -1, 0
    started = time.monotonic()
    for epoch in range(max_epochs):
        model.train()
        perm = torch.randperm(len(train))
        opt.zero_grad()
        for b, i in enumerate(range(0, len(train), T["batch_size"])):
            idx = torch.as_tensor(train)[perm[i:i + T["batch_size"]]]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = model(ids[idx].to(DEVICE), att[idx].to(DEVICE), pool[idx].to(DEVICE))
            loss = torch.nn.functional.mse_loss(pred.float(), ((yt[idx] - y_mean) / y_std).to(DEVICE)) / T["grad_accumulation"]
            loss.backward()
            if (b + 1) % T["grad_accumulation"] == 0:
                torch.nn.utils.clip_grad_norm_([p for g in groups for p in g["params"]], 1.0)
                opt.step()
                sched.step()
                opt.zero_grad()
                step += 1
            if profile_only and b == 2:
                peak = torch.cuda.max_memory_allocated() / 1e9
                return None, dict(peak_gpu_gb=round(peak, 2), trainable_params=count_trainable(model), profile_only=True)
        _, val_mae = evaluate(model, ids[val], att[val], pool[val], y[val], 64)
        print(f"    epoch {epoch}: val MAE {val_mae:.4f} ({time.monotonic() - started:.0f}s, peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB)", flush=True)
        if val_mae < best - 1e-4:
            best, bad, best_epoch = val_mae, 0, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if "lora" in k or k.startswith("head") or k.startswith("y_")}
        else:
            bad += 1
            if bad >= T["patience"]:
                break
    model.load_state_dict(best_state, strict=False)
    pred, test_mae = evaluate(model, ids[test], att[test], pool[test], y[test], 64)
    info = dict(val_mae=best, best_epoch=best_epoch, epochs_run=epoch + 1, test_mae=test_mae, seconds=round(time.monotonic() - started, 1),
                peak_gpu_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2), trainable_params=count_trainable(model), qlora=qlora)
    del model, opt
    torch.cuda.empty_cache()
    return pred, info


def run(encoder_name=None, ranks=None, head_only_too=True, splits=None, smoke=False, profile_only=False, version=None, init_adapters=None, label_suffix=None, fresh=False):
    chosen_name = None
    if encoder_name is None:
        encoder_name, entry = choose_encoder()
    else:
        entry = json.loads((RESULTS / "best_layers.json").read_text(encoding="utf-8"))[encoder_name]
        if (RESULTS / "lora_choice.json").exists():
            chosen_name = json.loads((RESULTS / "lora_choice.json").read_text(encoding="utf-8"))["chosen"]
    # A second encoder (not the pre-registered choice) gets its own labels and results file so nothing is overwritten.
    suffix = "" if chosen_name in (None, encoder_name) else "_" + ENCODERS[encoder_name]["family"]
    if label_suffix is not None:
        suffix = label_suffix
    if init_adapters:
        print(f"[lora] warm start from adapters at {init_adapters} (labels '{suffix}')", flush=True)
    best_layer = entry["best_layer"]
    cohort = load_cohort(version)
    y = cohort["logS"].to_numpy(dtype=np.float32)
    keys = cohort["inchikey"].to_numpy()
    strings = cohort["canonical_smiles"].tolist()
    tag = version_tag(version)
    max_epochs = 1 if smoke else T["max_epochs"]
    variants = [(r, False) for r in (ranks or CFG["ranks"])] + ([(0, True)] if head_only_too else [])
    # ---- memory profile with the largest rank -------------------------------------------------------------------
    first_split = load_split((splits or CFG["splits"])[0], version)
    _, _, tr, va, te = next(iter(iter_folds(first_split, cohort, [0])))
    qlora = False
    _, prof = train_fold(encoder_name, best_layer, max(ranks or CFG["ranks"]), False, strings, y, tr, va, te, False, 1, profile_only=True, init_adapters=init_adapters)
    print(f"[lora] profile ({encoder_name}, layer {best_layer}, r={max(ranks or CFG['ranks'])}): {prof}", flush=True)
    if prof["peak_gpu_gb"] > CFG["memory"]["qlora_threshold_gb"]:
        qlora = True
        print("[lora] -> switching to QLoRA (4-bit NF4 base)", flush=True)
    common.update_manifest("lora" + suffix, dict(encoder=encoder_name, best_layer=best_layer, profile=prof, qlora=qlora))
    if profile_only:
        return
    runs_csv = RESULTS / f"lora_runs{suffix}{'_smoke' if smoke else ''}.csv"
    rows = [] if (fresh or not runs_csv.exists()) else pd.read_csv(runs_csv).to_dict("records")
    if rows:
        print(f"[lora] resuming: {len(rows)} completed fold(s) found in {runs_csv.name}; folds with a saved row and prediction file are skipped", flush=True)
    for split_name in splits or CFG["splits"]:
        split = load_split(split_name, version)
        folds = list(iter_folds(split, cohort, [0] if split_name == "random" else None))
        if smoke:
            folds = folds[:1]
        for rank, head_only in variants:
            label = ("headonly" if head_only else f"lora_r{rank}") + suffix
            for repeat, fold, train, val, test in folds:
                done = any(r["model"] == label and r["split"] == split_name and int(r["fold"]) == fold and int(r["seed"]) == repeat for r in rows)
                if done and pred_path(label, split_name, fold, repeat, version=tag).exists():
                    print(f"[{label}] {split_name} fold {fold}: already done, skipped", flush=True)
                    continue
                print(f"[{label}] {split_name} fold {fold}", flush=True)
                pred, info = train_fold(encoder_name, best_layer, rank, head_only, strings, y, train, val, test, qlora, max_epochs, init_adapters=init_adapters)
                write_preds(label, split_name, fold, repeat, keys[test], y[test], pred, version=tag)
                rows.append(dict(model=label, encoder=encoder_name, best_layer=best_layer, split=split_name, fold=fold, seed=repeat, rank=rank, **info))
                pd.DataFrame(rows).to_csv(runs_csv, index=False)
                print(f"[{label}] {split_name} fold {fold}: val {info['val_mae']:.3f} test {info['test_mae']:.3f} ({info['epochs_run']} ep, {info['seconds']}s, {info['peak_gpu_gb']} GB)", flush=True)
            if not smoke:
                # per-fold training seconds summed over all folds (so a resumed run reports the full cost, not the remainder)
                seconds = float(sum(r["seconds"] for r in rows if r["model"] == label and r["split"] == split_name))
                record_cost(label, split_name, seconds, "cuda", version=common.resolve_version(version), n_runs=len(folds),
                            peak_gpu_gb=max(r["peak_gpu_gb"] for r in rows if r["model"] == label and r["split"] == split_name),
                            trainable_params=rows[-1]["trainable_params"], encoder=encoder_name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoder", default=None, choices=list(ENCODERS))
    parser.add_argument("--ranks", nargs="+", type=int, default=None)
    parser.add_argument("--no-head-only", action="store_true")
    parser.add_argument("--splits", nargs="+", default=None)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--profile-only", action="store_true")
    parser.add_argument("--version", default=None)
    parser.add_argument("--init-adapters", default=None, help="directory with saved PEFT adapters to warm-start from (e.g. results/physics_adapters)")
    parser.add_argument("--label-suffix", default=None, help="override the label/results suffix, e.g. _molformer_gse")
    parser.add_argument("--fresh", action="store_true", help="ignore completed folds in lora_runs*.csv and retrain everything")
    args = parser.parse_args()
    run(args.encoder, args.ranks, not args.no_head_only, args.splits, args.smoke, args.profile_only, args.version, args.init_adapters, args.label_suffix, args.fresh)

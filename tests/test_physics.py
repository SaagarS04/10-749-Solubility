"""GSE physics stage: the equation, the loss masks, and the Bradley parser's filters on a tiny fixture."""
import numpy as np
import pandas as pd
import torch

from solu.lora import physics_pretrain as pp


def test_gse_reproduces_yalkowsky_examples():
    # a liquid (MP = 25 C) with logP 2 -> logS = -1.5 ; a solid with MP 125 C, logP 3 -> -3.5
    assert torch.allclose(pp.gse(torch.tensor([25.0, 125.0]), torch.tensor([2.0, 3.0])), torch.tensor([-1.5, -3.5]))


def test_batch_loss_masks_mp_term_to_labelled_molecules_and_residual_is_zero_when_consistent():
    pred = dict(logp=torch.tensor([1.0, 2.0]), mp=torch.tensor([100.0, 50.0]))
    pred["logs"] = pp.gse(pred["mp"], pred["logp"])  # exactly consistent -> residual 0
    logp_true = torch.tensor([1.0, 2.0])
    mp_true = torch.tensor([100.0, 999.0])  # second molecule has no MP label; its (wrong) value must be ignored
    has_mp = torch.tensor([1.0, 0.0])
    lam = dict(logp=1.0, mp=1.0, gse=1.0)
    total, terms = pp.batch_loss(pred, logp_true, mp_true, has_mp, lam)
    assert float(terms["logp"]) == 0.0 and float(terms["mp"]) == 0.0 and float(terms["gse"]) == 0.0 and float(total) == 0.0
    pred["logs"] = pred["logs"] + 0.5
    _, terms = pp.batch_loss(pred, logp_true, mp_true, has_mp, lam)
    assert abs(float(terms["gse"]) - 0.5) < 1e-6
    # the logP-only ablation must ignore the MP and GSE terms entirely
    total_abl, _ = pp.batch_loss(pred, logp_true, torch.tensor([0.0, 0.0]), has_mp, dict(logp=1.0, mp=0.0, gse=0.0))
    assert float(total_abl) == 0.0


def test_joback_tm_is_structure_only_and_in_celsius():
    from solu.data.gdb17 import joback_tm_c

    tm = joback_tm_c("CC(=O)Oc1ccccc1C(=O)O")  # aspirin: Joback ~433 K -> ~160 C (experimental 135 C)
    assert 100 < tm < 220
    assert np.isnan(joback_tm_c("not_a_smiles"))


def test_bradley_filters(monkeypatch, tmp_path):
    from solu.data import bradley

    raw = pd.DataFrame(dict(
        key=[1, 2, 3, 4, 5], name=list("abcde"),
        smiles=["CCO", "CCO", "c1ccccc1", "not_a_smiles", "CC(=O)O"],
        mpC=[-114.0, -116.0, 5.5, 10.0, 9999.0], csid=range(5), link="", source="",
        donotuse=[None, None, None, None, None], donotusebecause=None))
    raw.loc[2, "donotuse"] = "x"  # benzene row flagged -> dropped
    monkeypatch.setattr(bradley, "verify", lambda path: None)
    monkeypatch.setattr(pd, "read_excel", lambda path: raw)
    monkeypatch.setattr(bradley.common, "load_cohort", lambda version=None: pd.DataFrame(dict(inchikey=["LFQSCWFLJHTTHZ-UHFFFAOYSA-N"])))  # ethanol is 'in cohort'
    monkeypatch.setattr(bradley, "OUT", tmp_path / "b.parquet")
    monkeypatch.setattr(bradley, "ROOT", tmp_path)
    (tmp_path / "results").mkdir()
    (tmp_path / "data" / "raw" / "bradley").mkdir(parents=True)
    (tmp_path / "data" / "raw" / "bradley" / "BradleyMeltingPointDataset.xlsx").write_bytes(b"")
    table = bradley.build()
    assert len(table) == 1  # ethanol kept (two measurements -> median), benzene flagged, bad SMILES and 9999 C dropped
    assert table["n_measurements"].iloc[0] == 2 and abs(table["mp_c"].iloc[0] + 115.0) < 1e-9
    assert bool(table["in_cohort"].iloc[0]) is True
    assert np.isfinite(table["clogp"].iloc[0])


def test_physics_ablation_orders_arms_and_signs_the_paired_deltas(monkeypatch, tmp_path):
    """The ablation verdict must follow the paired comparison, not the arm order in the dict."""
    from solu.analysis import aggregate as agg

    n = 60
    keys = [f"MOL{i:04d}-UHFFFAOYSA-N" for i in range(n)]
    rng = np.random.default_rng(0)
    y = rng.normal(-3.0, 2.0, n)
    # constant per-arm error so the ranking is unambiguous: logp_only is the best arm,
    # gdb_gse is worse than it, bradley_gse is better than it.
    offsets = {"probe_molformer_smiles_best": 1.0, "probe_molformer-gdblogp_smiles_best": 0.5,
               "probe_molformer-gdb_smiles_best": 0.7, "probe_molformer-gse_smiles_best": 0.3}

    def fake_load_preds(model, split):
        return pd.DataFrame(dict(inchikey=keys, y_true=y, y_pred=y + offsets[model],
                                 seed=0, fold=[i % 2 for i in range(n)]))

    monkeypatch.setattr(agg, "load_preds", fake_load_preds)
    monkeypatch.setattr(agg, "RESULTS", tmp_path)
    out = agg.physics_ablation()

    arms = out["arms"]["scaffold"]
    assert abs(arms["logp_only"]["mae_mean"] - 0.5) < 1e-6
    assert arms["logp_only"]["mae_mean"] < arms["gdb_gse"]["mae_mean"] < arms["plain"]["mae_mean"]
    pairs = out["pairs"]["scaffold"]
    # Delta is reported as mean_b - mean_a, so a positive delta must mean the candidate won
    assert pairs["logp_only_vs_plain"]["mean_b"] - pairs["logp_only_vs_plain"]["mean_a"] > 0
    assert pairs["logp_only_vs_plain"]["candidate_better"] is True
    assert pairs["gdb_gse_vs_logp_only"]["candidate_better"] is False
    assert pairs["bradley_gse_vs_logp_only"]["candidate_better"] is True
    assert out["gse_beyond_logp"]["scaffold"] == dict(structure_only=False, experimental_mp=True)
    assert (tmp_path / "physics_ablation.csv").exists()

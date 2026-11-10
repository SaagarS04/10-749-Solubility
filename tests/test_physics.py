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

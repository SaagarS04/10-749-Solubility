"""Pooling checks (AGENT_PLAN section 9): template and padding tokens excluded, pooled vector equals a manual
mean on a toy example, deterministic across runs."""
import numpy as np
import pytest
import torch

from solu.latents.pooling import last_masked_token, masked_mean, molecule_token_mask, template_spans


def test_masked_mean_equals_manual_mean_and_ignores_padding():
    hidden = torch.arange(2 * 4 * 3, dtype=torch.float32).view(2, 4, 3)
    mask = torch.tensor([[1, 1, 0, 0], [0, 1, 1, 0]], dtype=torch.bool)
    pooled = masked_mean(hidden, mask)
    assert torch.allclose(pooled[0], hidden[0, :2].mean(0))
    assert torch.allclose(pooled[1], hidden[1, 1:3].mean(0))
    hidden[0, 2:] = 1e6  # padding positions must not matter
    assert torch.allclose(masked_mean(hidden, mask)[0], pooled[0])


def test_last_masked_token():
    hidden = torch.arange(2 * 4 * 2, dtype=torch.float32).view(2, 4, 2)
    mask = torch.tensor([[1, 1, 1, 0], [1, 0, 0, 0]], dtype=torch.bool)
    out = last_masked_token(hidden, mask)
    assert torch.equal(out[0], hidden[0, 2]) and torch.equal(out[1], hidden[1, 0])


def test_molecule_token_mask_excludes_template_tokens():
    # toy offsets for "Molecule: CCO" -> tokens: "Molecule"(0,8) ":"(8,9) " CC"(9,12) "O"(12,13) pad(0,0)
    offsets = torch.tensor([[[0, 8], [8, 9], [9, 12], [12, 13], [0, 0]]])
    attention = torch.tensor([[1, 1, 1, 1, 0]])
    mask = molecule_token_mask(offsets, attention, [10], [13])
    assert mask.tolist() == [[False, False, True, True, False]]  # " CC" overlaps the span, "O" is inside, pad excluded


def test_template_spans():
    texts, starts, ends = template_spans("Molecule (SMILES): {smiles}", ["CCO", "c1ccccc1"])
    assert texts == ["Molecule (SMILES): CCO", "Molecule (SMILES): c1ccccc1"]
    assert all(t[s:e] == m for t, s, e, m in zip(texts, starts, ends, ["CCO", "c1ccccc1"]))


@pytest.mark.skipif(not pytest.importorskip("transformers"), reason="transformers missing")
def test_real_tokenizer_mask_covers_exactly_the_molecule():
    from transformers import AutoTokenizer

    try:
        tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B", local_files_only=True)
    except Exception:  # noqa: BLE001
        pytest.skip("Qwen3-0.6B tokenizer not in the local HF cache")
    texts, starts, ends = template_spans("Molecule (SMILES): {smiles}", ["CCO", "O=C(O)c1ccccc1O"])
    enc = tok(texts, return_tensors="pt", padding=True, return_offsets_mapping=True)
    mask = molecule_token_mask(enc["offset_mapping"], enc["attention_mask"], starts, ends)
    for b, (text, s, e) in enumerate(zip(texts, starts, ends)):
        covered = "".join(text[int(o[0]):int(o[1])] for o, m in zip(enc["offset_mapping"][b], mask[b]) if m)
        assert covered.strip() == text[s:e]  # exactly the molecule string (a leading space may be attached to the first token)
        excluded = "".join(text[int(o[0]):int(o[1])] for o, m in zip(enc["offset_mapping"][b], mask[b]) if not m)
        assert excluded == "Molecule (SMILES):"  # every template token excluded, no molecule character excluded


def test_pooling_is_deterministic():
    torch.manual_seed(0)
    hidden = torch.randn(3, 7, 5)
    mask = torch.rand(3, 7) > 0.3
    a = masked_mean(hidden, mask).numpy()
    b = masked_mean(hidden.clone(), mask.clone()).numpy()
    assert np.array_equal(a, b)

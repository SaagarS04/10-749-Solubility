"""Transfer the existing paired graph modules using solvation supervision."""
import copy
import hashlib

import torch
from torch import nn

from ensol.model import EnSolModel


PAIRED_MODULES = ("solute_embedding", "solvent_embedding", "solute_to_solvent",
                  "solvent_to_solute", "solute_encoder", "solvent_encoder")


def remaining_digest(model):
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        if name.split(".")[0] not in PAIRED_MODULES:
            digest.update(name.encode())
            digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


class SolvationPairRegressor(nn.Module):
    def __init__(self, downstream):
        super().__init__()
        for name in PAIRED_MODULES:
            setattr(self, name, copy.deepcopy(getattr(downstream, name)))
        dim = downstream.solute_embedding.out_features
        self.head = nn.Sequential(nn.Linear(2*dim, 128), nn.ReLU(), nn.Linear(128, 1))

    def forward(self, solute, solvent):
        x = self.solute_embedding(solute.x)
        y = self.solvent_embedding(solvent.x)
        x, y = EnSolModel._cross_attention(self, x, solute.batch, y, solvent.batch)
        x = self.solute_encoder(x, solute.edge_index, solute.edge_attr, batch=solute.batch)
        y = self.solvent_encoder(y, solvent.edge_index, solvent.edge_attr, batch=solvent.batch)
        return self.head(torch.cat((x, y), dim=-1)).squeeze(-1)


def load_solvation_pair(model, path):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload["format"] != "solvation_pair_v1":
        raise ValueError("Unexpected solvation export format")
    before = remaining_digest(model)
    if before != payload["original_remaining_digest"]:
        raise ValueError("Downstream initialization differs from the matched baseline")
    rng = torch.get_rng_state().clone()
    for name in PAIRED_MODULES:
        getattr(model, name).load_state_dict(payload["paired_module_states"][name], strict=True)
    if before != remaining_digest(model) or not torch.equal(rng, torch.get_rng_state()):
        raise AssertionError("Solvation transfer changed other weights or RNG")
    return {"method": payload.get('method', "CombiSolv-QM supervised paired graph pretraining"),
            'sequential_aqueous': payload.get('sequential_aqueous'),
            "path": str(path), "best_pretraining_epoch": payload["best_epoch"],
            "auxiliary_validation": payload["validation"], "dataset_sha256": payload["dataset_sha256"],
            "transferred_modules": list(PAIRED_MODULES), "remaining_weights_unchanged": True,
            "rng_unchanged_by_transfer": True, "original_remaining_digest": before}

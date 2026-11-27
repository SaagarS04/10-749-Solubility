"""Small supervised auxiliary task with an EnSol-compatible solute encoder."""
import copy
import hashlib

import torch
from torch import nn


class AqueousSoluteRegressor(nn.Module):
    def __init__(self, downstream_model):
        super().__init__()
        self.solute_embedding = copy.deepcopy(downstream_model.solute_embedding)
        self.solute_encoder = copy.deepcopy(downstream_model.solute_encoder)
        dim = downstream_model.solute_embedding.out_features
        self.head = nn.Sequential(nn.Linear(dim, 128), nn.ReLU(), nn.Linear(128, 1))

    def forward(self, graphs):
        nodes = self.solute_embedding(graphs.x)
        embedding = self.solute_encoder(nodes, graphs.edge_index, graphs.edge_attr, batch=graphs.batch)
        return self.head(embedding).squeeze(-1)

    def transfer_to(self, downstream_model):
        downstream_model.solute_embedding.load_state_dict(self.solute_embedding.state_dict())
        downstream_model.solute_encoder.load_state_dict(self.solute_encoder.state_dict())


def auxiliary_loss(prediction, target):
    return torch.nn.functional.huber_loss(prediction, target, delta=1.)


def combined_pair_export(source, aqueous_model, *, seed, best_epoch, validation, dataset_sha256):
    """Replace only the two solute modules; retain paired transfer provenance."""
    if source['format'] != 'solvation_pair_v1' or source.get('seed', 42) != seed:
        raise ValueError('Solvation source format or seed mismatch')
    result = copy.deepcopy(source)
    for name in ('solute_embedding', 'solute_encoder'):
        result['paired_module_states'][name] = copy.deepcopy(getattr(aqueous_model, name).state_dict())
    result['method'] = 'Sequential CombiSolv-QM then aqueous-solubility pretraining'
    result['sequential_aqueous'] = {'seed': seed, 'best_epoch': best_epoch,
                                   'validation': validation, 'dataset_sha256': dataset_sha256}
    return result


def non_solute_digest(model):
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        if not name.startswith(("solute_embedding.", "solute_encoder.")):
            digest.update(name.encode())
            digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def load_aqueous_encoder(model, path):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload["format"] != "aqueous_solute_v1":
        raise ValueError("Unexpected aqueous pretraining export format")
    before = non_solute_digest(model)
    if before != payload["original_non_solute_digest"]:
        raise ValueError("Downstream initialization differs from the fixed baseline initialization")
    rng = torch.get_rng_state().clone()
    model.solute_embedding.load_state_dict(payload["solute_embedding_state"], strict=True)
    model.solute_encoder.load_state_dict(payload["solute_encoder_state"], strict=True)
    after = non_solute_digest(model)
    if before != after or not torch.equal(rng, torch.get_rng_state()):
        raise AssertionError("Aqueous transfer changed non-solute initialization or RNG")
    return {"method": "Supervised aqueous solubility pretraining, full solute encoder including pooling",
            "path": str(path), "auxiliary_best_epoch": payload["best_epoch"],
            "auxiliary_validation": payload["validation"], "auxiliary_dataset_sha256": payload["dataset_sha256"],
            "non_solute_weights_unchanged": True, "rng_unchanged_by_transfer": True,
            "original_non_solute_digest": before}

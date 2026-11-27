"""Frozen paired representations with the original trainable downstream heads."""
import hashlib
import json
import os

import numpy as np
import torch
from torch.utils.data import Dataset
from torch_geometric.data import Batch

from ensol.hybrid import DescriptorEnSol
from pretraining.solvation import PAIRED_MODULES


def paired_digest(model):
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        if name.split(".")[0] in PAIRED_MODULES:
            digest.update(name.encode())
            digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


class FrozenDescriptorEnSol(DescriptorEnSol):
    def add_residual_adapters(self, bottleneck=32, seed=42):
        if hasattr(self, "solute_adapter"):
            raise ValueError("Adapters already initialized")
        if bottleneck < 1:
            raise ValueError("Adapter bottleneck must be positive")
        dim = self.solute_embedding.out_features
        # Preserve the baseline's RNG stream and minibatch order. Zero output
        # projections make the initial adapted function exactly the frozen one.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed + 10000)
            def adapter():
                module = torch.nn.Sequential(torch.nn.Linear(dim,bottleneck),torch.nn.ReLU(),
                                             torch.nn.Linear(bottleneck,dim))
                torch.nn.init.zeros_(module[-1].weight)
                torch.nn.init.zeros_(module[-1].bias)
                return module
            self.solute_adapter = adapter()
            self.solvent_adapter = adapter()

    def adapt_pair(self,solute,solvent):
        if hasattr(self,"solute_adapter"):
            return solute+self.solute_adapter(solute), solvent+self.solvent_adapter(solvent)
        return solute,solvent

    def encode_pair(self,solute_graphs,solvent_graphs,temperature):
        solute,solvent=self.encode_graph_pair(solute_graphs,solvent_graphs)
        solute,solvent=self.adapt_pair(solute,solvent)
        return torch.cat((solute,self.temperature_film(solvent,temperature)),dim=-1)

    def freeze_pair(self):
        for name in PAIRED_MODULES:
            getattr(self, name).requires_grad_(False)
            getattr(self, name).eval()

    def train(self, mode=True):
        super().train(mode)
        for name in PAIRED_MODULES:
            getattr(self, name).eval()
        return self

    def forward(self, pair_features, descriptors, temperature):
        solute, solvent = pair_features.chunk(2, dim=-1)
        solute, solvent = self.adapt_pair(solute,solvent)
        solute_descriptors, solvent_descriptors = descriptors.chunk(2, dim=-1)
        graph_pair = torch.cat((solute, self.temperature_film(solvent, temperature)), dim=-1)
        solute_extra = self.solute_descriptor_encoder(solute_descriptors)
        solvent_extra = self.solvent_descriptor_encoder(solvent_descriptors)
        return self.mixture_head(torch.cat((graph_pair, solute_extra, solvent_extra), dim=-1))


@torch.no_grad()
def build_pair_features(model, frame, graph_cache, path, include_test=False):
    if any(p.requires_grad for name in PAIRED_MODULES for p in getattr(model,name).parameters()):
        raise ValueError("Paired graph modules must be frozen before caching")
    if next(model.parameters()).device.type != "cpu":
        raise ValueError("Frozen pilot uses CPU representations")
    use = frame if include_test else frame.loc[frame.split.isin(["train", "validation"])]
    pairs = use[["solute_smiles", "solvent_smiles"]].drop_duplicates().sort_values(
        ["solute_smiles", "solvent_smiles"]).reset_index(drop=True)
    keys = list(pairs.itertuples(index=False, name=None))
    fingerprint = paired_digest(model)
    rng = torch.get_rng_state().clone()
    was_training = model.training
    if path.exists():
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if payload["paired_digest"] != fingerprint or payload["pairs"] != keys:
            raise ValueError("Saved frozen representations differ from model or input scope")
        features = payload["features"]
        print(f"Reusing {len(keys):,} frozen pair representations", flush=True)
    else:
        model.eval()
        result = []
        for start in range(0, len(keys), 32):
            rows = keys[start:start+32]
            solute = Batch.from_data_list([graph_cache[s] for s, _ in rows])
            solvent = Batch.from_data_list([graph_cache[v] for _, v in rows])
            a, b = model.encode_graph_pair(solute, solvent)
            result.append(torch.cat((a,b), dim=-1).cpu())
        features = torch.cat(result)
        if not torch.isfinite(features).all():
            raise ValueError("Nonfinite frozen representations")
        temporary = path.with_suffix(".pt.tmp")
        torch.save({"paired_digest": fingerprint, "pairs": keys, "features": features,
                    "labels_used": False, "includes_test_inputs": include_test}, temporary)
        os.replace(temporary,path)
        print(f"Cached {len(keys):,} frozen pair representations", flush=True)
    lookup = {key: index for index,key in enumerate(keys)}
    # Compare cached and direct predictions, without changing the optimizer/RNG.
    sample = use.groupby("split", sort=True).head(8)
    solute = Batch.from_data_list([graph_cache[s] for s in sample.solute_smiles])
    solvent = Batch.from_data_list([graph_cache[v] for v in sample.solvent_smiles])
    temperature = torch.tensor(sample.temperature.to_numpy(), dtype=torch.float32)
    rows = [lookup[(s,v)] for s,v in zip(sample.solute_smiles,sample.solvent_smiles)]
    descriptors = torch.cat((solute.solute_descriptors,solvent.solvent_descriptors),dim=-1)
    model.eval()
    direct = DescriptorEnSol.forward(model,solute,solvent,temperature)
    cached = model(features[rows],descriptors,temperature)
    errors = [float((a-b).abs().max()) for a,b in zip(direct,cached)]
    for a,b in zip(direct,cached):
        torch.testing.assert_close(a,b,rtol=1e-4,atol=1e-5)
    model.train(was_training)
    if not torch.equal(rng,torch.get_rng_state()):
        raise AssertionError("Representation caching changed training RNG state")
    audit = {"paired_digest":fingerprint,"pairs":len(keys),"labels_used":False,
             "test_inputs_included":include_test,"rng_preserved":True,
             "max_abs_difference_mu_sigma_pi":errors}
    path.with_suffix(".json").write_text(json.dumps(audit,indent=2))
    return features,lookup


class FrozenPairs(Dataset):
    def __init__(self,frame,row_indices,graph_cache,features,lookup):
        rows = frame.iloc[row_indices]
        self.features = features
        self.pair_index = np.array([lookup[(s,v)] for s,v in zip(rows.solute_smiles,rows.solvent_smiles)])
        self.solute = [graph_cache[s].solute_descriptors.squeeze(0) for s in rows.solute_smiles]
        self.solvent = [graph_cache[v].solvent_descriptors.squeeze(0) for v in rows.solvent_smiles]
        self.temperature = rows.temperature.to_numpy(dtype=np.float32)
        self.target = rows.logS.to_numpy(dtype=np.float32)
        self.ids = rows.raw_row_id.to_numpy(dtype=np.int64)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self,index):
        return (self.features[self.pair_index[index]], torch.cat((self.solute[index],self.solvent[index])),
                float(self.temperature[index]),float(self.target[index]),int(self.ids[index]))

"""Read-only structural checks and validation error analysis for geometry pilots."""
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Lipinski
import torch
from torch_geometric.loader import DataLoader

from ensol.features import smiles_to_graph
from ensol.geometry import GeometryEnSol
from ensol.model import EnSolModel
from ensol.train import SolubilityPairs, collate, evaluate


def audit():
    torch.set_num_threads(6)
    output = Path("artifacts/ensol_geometry/audit")
    output.mkdir(exist_ok=True)
    frame = pd.read_csv("data/processed/dataset.csv.gz")
    graphs = torch.load("data/processed/geometry/graphs.pt", weights_only=False)
    provenance = json.loads(Path("data/processed/geometry/audit.json").read_text())
    rows = []
    for smiles, graph in graphs.items():
        original = smiles_to_graph(smiles)
        mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
        bond_pairs = {tuple(edge) for edge in original.edge_index.t().tolist()}
        spatial_pairs = {tuple(edge) for edge in graph.edge_index.t().tolist()}
        lookup = {tuple(pair): i for i, pair in enumerate(graph.edge_index.t().tolist())}
        feature_match = all(torch.equal(graph.edge_attr[j, :6], original.edge_attr[k])
            for k, edge in enumerate(original.edge_index.t().tolist())
            for j in [lookup[tuple(edge)]])
        labels = torch.empty(len(graph.x), dtype=torch.long)
        for i, fragment in enumerate(Chem.GetMolFrags(mol)):
            labels[list(fragment)] = i
        stereo_mismatch = 0
        if graph.geometry_valid.item():
            shaped = Chem.Mol(mol)
            conf = Chem.Conformer(len(graph.x))
            for i, xyz in enumerate(graph.pos.tolist()):
                conf.SetAtomPosition(i, xyz)
            shaped.AddConformer(conf)
            Chem.AssignAtomChiralTagsFromStructure(shaped, replaceExistingTags=True)
            for atom, assigned in zip(mol.GetAtoms(), shaped.GetAtoms()):
                tag = atom.GetChiralTag()
                if tag in (Chem.ChiralType.CHI_TETRAHEDRAL_CW, Chem.ChiralType.CHI_TETRAHEDRAL_CCW):
                    stereo_mismatch += int(tag != assigned.GetChiralTag())
        rows.append({"smiles": smiles, "nodes": len(graph.x),
            "bond_edges": len(bond_pairs), "spatial_edges": len(spatial_pairs),
            "edge_ratio": len(spatial_pairs) / max(len(bond_pairs), 1),
            "atom_features_equal": torch.equal(graph.x, original.x),
            "bonds_preserved": bond_pairs.issubset(spatial_pairs),
            "bond_features_equal": feature_match,
            "finite_coordinates": bool(torch.isfinite(graph.pos).all()),
            "cross_fragment_edges": int((labels[graph.edge_index[0]] != labels[graph.edge_index[1]]).sum()),
            "specified_tetrahedral_mismatches": stereo_mismatch,
            "rotatable_bonds": Lipinski.NumRotatableBonds(Chem.MolFromSmiles(smiles)),
            "method": provenance[smiles]["method"]})
    structures = pd.DataFrame(rows).set_index("smiles")
    structures.to_csv(output / "molecule_checks.csv")
    validation_indices = np.flatnonzero(frame.split.eq("validation"))
    labels = frame.iloc[validation_indices].reset_index(drop=True)
    predictions = labels[["raw_row_id", "solute_smiles", "solvent_smiles", "logS"]].copy()
    predictions["flexibility"] = labels.solute_smiles.map(structures.rotatable_bonds).map(
        lambda n: "rigid (0)" if n == 0 else "moderate (1-3)" if n <= 3 else "flexible (4+)")
    predictions["fallback"] = [
        "MMFF both" if all(provenance[s]["method"] == "ETKDGv3 + MMFF94" for s in (a, b)) else "fallback involved"
        for a, b in zip(labels.solute_smiles, labels.solvent_smiles)]
    predictions["edge_density"] = labels.solute_smiles.map(structures.edge_ratio)
    grouped = {}
    activations = {}
    for variant in ("baseline", "early", "late"):
        torch.manual_seed(42)
        temperatures = frame.loc[frame.split.eq("train"), "temperature"].to_numpy()
        model = EnSolModel(temperatures) if variant == "baseline" else GeometryEnSol(temperatures, order=variant)
        path = Path("artifacts/ensol") if variant == "baseline" else Path("artifacts/ensol_geometry") / variant
        checkpoint = torch.load(path / "ensol_seed_42_best.pt", weights_only=False)
        model.load_state_dict(checkpoint["model_state"])
        cache = {s: smiles_to_graph(s) for s in graphs} if variant == "baseline" else graphs
        loader = DataLoader(SolubilityPairs(frame, validation_indices, cache), batch_size=32, collate_fn=collate)
        score, truth, prediction, _, ids = evaluate(model, loader, torch.device("cpu"))
        assert np.array_equal(ids, labels.raw_row_id.to_numpy())
        predictions[variant] = prediction
        grouped[variant] = {"overall": score}
        for grouping in ("flexibility", "fallback"):
            grouped[variant][grouping] = {}
            for group, subset in predictions.groupby(grouping):
                residual = subset[variant] - subset.logS
                grouped[variant][grouping][group] = {"rows": len(subset),
                    "solutes": subset.solute_smiles.nunique(), "rmse": float(np.sqrt(np.mean(residual**2))),
                    "mae": float(np.mean(np.abs(residual)))}
        # Diagnostic only: first validation batch, before the first atom GRU.
        capture = []
        hook = model.solute_encoder.gate_conv.register_forward_hook(lambda module, args, out: capture.append(out.detach()))
        solute, solvent, temp, *_ = next(iter(loader))
        with torch.no_grad(): model(solute, solvent, temp)
        hook.remove()
        states = capture[0]
        norm = float(states.norm(dim=-1).mean())
        normalized = torch.nn.functional.normalize(states, dim=-1)
        similarity = []
        for i in range(solute.num_graphs):
            x = normalized[solute.batch == i]
            if len(x) > 1:
                matrix = x @ x.T
                similarity.append(float((matrix.sum()-matrix.diag().sum())/(len(x)*(len(x)-1))))
        activations[variant] = {"mean_gate_output_norm": norm,
                                "within_molecule_mean_cosine": float(np.mean(similarity))}
    predictions.to_csv(output / "validation_errors.csv", index=False)
    summary = {"checks": {"molecules": len(structures),
        "atom_mismatches": int((~structures.atom_features_equal).sum()),
        "missing_bonds": int((~structures.bonds_preserved).sum()),
        "bond_feature_mismatches": int((~structures.bond_features_equal).sum()),
        "cross_fragment_edges": int(structures.cross_fragment_edges.sum()),
        "nonfinite_coordinates": int((~structures.finite_coordinates).sum()),
        "specified_tetrahedral_mismatches": int(structures.specified_tetrahedral_mismatches.sum()),
        "median_edge_multiplier": float(structures.edge_ratio.median()),
        "max_edge_multiplier": float(structures.edge_ratio.max()),
        "fallback_counts": dict(Counter(structures.method))},
        "validation": grouped, "gate_diagnostics_first_validation_batch": activations,
        "limitations": ["activation statistics are descriptive, not proof of oversmoothing",
                         "unassigned stereochemistry is not recovered by this audit",
                         "double-bond stereochemistry not independently checked"]}
    (output / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    audit()

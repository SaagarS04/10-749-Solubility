import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from ensol.features import smiles_to_graph
from ensol.model import EnSolModel
from ensol.train import SolubilityPairs, collate, evaluate


def test_evaluation_nll_and_rmse_do_not_depend_on_batch_partition():
    torch.set_num_threads(2)
    frame = pd.DataFrame({"solute_smiles": ["CCO", "CCN", "CCO"], "solvent_smiles": ["O"]*3,
                          "temperature": [290., 300., 310.], "logS": [-1., -2., -3.], "raw_row_id": [0,1,2]})
    cache = {s: smiles_to_graph(s) for s in ("CCO", "CCN", "O")}
    data = SolubilityPairs(frame, np.arange(3), cache)
    model = EnSolModel(np.array([290.,300.,310.]), hidden_dim=32)
    first = evaluate(model, DataLoader(data, batch_size=1, collate_fn=collate), torch.device("cpu"))[0]
    second = evaluate(model, DataLoader(data, batch_size=2, collate_fn=collate), torch.device("cpu"))[0]
    assert np.isfinite(first["nll"])
    assert abs(first["nll"] - second["nll"]) < 1.e-5
    assert abs(first["rmse"] - second["rmse"]) < 1.e-5

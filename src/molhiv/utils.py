import argparse
import hashlib
import json
import random
from dataclasses import asdict, fields

import numpy as np
import torch
from ogb.graphproppred import PygGraphPropPredDataset
from torch_geometric.data.data import DataEdgeAttr, DataTensorAttr
from torch_geometric.data.storage import GlobalStorage

from molhiv.config import Config

torch.serialization.add_safe_globals([DataEdgeAttr, DataTensorAttr, GlobalStorage])

EXEC_FIELDS = {"seed", "num_threads", "num_workers"}  # excluded from the config ID


def parse_config() -> Config:
    parser = argparse.ArgumentParser()
    for f in fields(Config):
        if f.type in (int, float, str):  # h_dims (a list) is not overridable here
            parser.add_argument(f"--{f.name}", type=f.type)
    args = parser.parse_args()
    return Config(**{k: v for k, v in vars(args).items() if v is not None})


def config_id(cfg: Config) -> str:
    d = {k: v for k, v in asdict(cfg).items() if k not in EXEC_FIELDS}
    return hashlib.sha1(json.dumps(d, sort_keys=True).encode()).hexdigest()[:8]


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # CPU and all CUDA devices
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_molhiv_data(root: str = "../../data", train_size=12_000, seed=0):
    dataset = PygGraphPropPredDataset(name="ogbg-molhiv", root=root)
    idx_split = dataset.get_idx_split()

    gen = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(idx_split["train"]), generator=gen)
    train_idx = idx_split["train"][perm[:train_size]]
    return {
        "train": dataset[train_idx],
        "valid": dataset[idx_split["valid"]],
        "test": dataset[idx_split["test"]],
    }

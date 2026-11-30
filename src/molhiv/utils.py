import random
import numpy as np
import torch
from torch_geometric.data.data import DataEdgeAttr, DataTensorAttr
from torch_geometric.data.storage import GlobalStorage
from ogb.graphproppred import PygGraphPropPredDataset
torch.serialization.add_safe_globals([DataEdgeAttr, DataTensorAttr, GlobalStorage])

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)            # CPU and all CUDA devices
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def load_molhiv_data(root: str = "../../data", train_size=12_000, seed=0):
    dataset = PygGraphPropPredDataset(name="ogbg-molhiv", root=root)
    idx_split = dataset.get_idx_split()

    gen = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(idx_split['train']), generator=gen)
    train_idx = idx_split['train'][perm[:train_size]]
    return {
        'train': dataset[train_idx],
        'valid': dataset[idx_split['valid']],
        'test': dataset[idx_split['test']]
        }
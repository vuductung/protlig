import torch.nn as nn
from torch_geometric.nn import GCNConv, global_add_pool, global_mean_pool
from torch_geometric.loader import DataLoader
import torch.nn.functional as F
from ogb.utils.features import get_atom_feature_dims


class AtomEncoder(nn.Module):
    def __init__(self, emb_dim):
        super().__init__()
        self.embeddings = nn.ModuleList(
            nn.Embedding(n_cat, emb_dim) for n_cat in get_atom_feature_dims()
        )

        for emb in self.embeddings:
            nn.init.xavier_uniform_(emb.weight)

    def forward(self, x):
        h = 0.0
        for j, emb in enumerate(self.embeddings):
            h += emb(x[:, j])
        return h

class GCN(nn.Module):
    def __init__(self, in_dims, h_dims, out_dims, agg_fn):
        super().__init__()
        self.encoder = AtomEncoder(in_dims)
        dims = [in_dims, *h_dims]
        self.convs = nn.ModuleList(
            GCNConv(i_d, h_d) for i_d, h_d in zip(dims[:-1], dims[1:])
        )
        self.head = nn.Linear(h_dims[-1], out_dims)

        self.agg = global_add_pool if agg_fn == 'add' else global_mean_pool

    def forward(self, batch):
        h = self.encoder(batch.x)
        layer_size = len(self.convs)
        for layer, conv in enumerate(self.convs):
            h = conv(h, batch.edge_index)
            if layer < layer_size - 1:
                h = F.relu(h)
        z = self.agg(h, batch.batch)
        return self.head(z)
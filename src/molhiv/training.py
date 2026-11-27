import torch
from ogb.graphproppred import Evaluator
from sklearn.metrics import average_precision_score
import torch

from molhiv.model import GCN
from molhiv.utils import load_molhiv_data, set_seed
from torch_geometric.loader import DataLoader
import torch.nn as nn

eval = Evaluator(name='ogbg-molhiv')

@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    y_pred = []
    y_true = []
    for batch in loader:
        out = model(batch)
        y_pred.append(out); y_true.append(batch.y)

    y_pred = torch.cat(y_pred, dim=0)
    y_true = torch.cat(y_true, dim=0)
    input_dict = {'y_true': y_true, 'y_pred': y_pred}
    roc_auc = eval.eval(input_dict)['rocauc']
    avg_prec = average_precision_score(y_true, y_pred)
    return {
        'roc_auc': roc_auc,
        'avg_prec': avg_prec
    }

def train_one_epoch(model, loader, optimizer, loss_fn):
    model.train()
    total_loss = 0.0
    for batch in loader:
        optimizer.zero_grad()
        out = model(batch)
        is_labeled = batch.y == batch.y
        loss = loss_fn(out[is_labeled], batch.y[is_labeled].float())
        loss.backward()
        optimizer.step() 
        total_loss += loss.item() * batch.num_graphs
    return total_loss / len(loader.dataset)


def fit(model, train_loader, val_loader, epochs, optimizer, loss_fn, patience):
    best_val = float('-inf')
    best_state = None

    hist = {k: [] for k in ['train_loss', 'train_roc_auc', 'val_roc_auc',
                            'train_avg_prec', 'val_avg_prec']}

    for epoch in range(epochs):
        
        loss = train_one_epoch(model, train_loader, optimizer, loss_fn)

        train_metrics = evaluate(model, train_loader)
        val_metrics = evaluate(model, val_loader)

        hist['train_loss'].append(loss)

        hist['train_roc_auc'].append(train_metrics['roc_auc'])
        hist['val_roc_auc'].append(val_metrics['roc_auc'])

        hist['train_avg_prec'].append(train_metrics['avg_prec'])
        hist['val_avg_prec'].append(val_metrics['avg_prec'])
        
        if hist['val_roc_auc'][epoch] > best_val:
            best_val = hist['val_roc_auc'][epoch]
            best_epoch = epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            marker = '  <- new best'
            patience_tracker = 0
        else:
            marker = ''
            patience_tracker += 1
        print(f'epoch {epoch:3d} | loss {hist["train_loss"][epoch]:.4f} | '
              f'train ROC-AUC {hist["train_roc_auc"][epoch]:.4f} | '
              f'val ROC-AUC {hist["val_roc_auc"][epoch]:.4f} | '
              f'train avg precision {hist["train_avg_prec"][epoch]:.4f} | '
              f'val avg precision {hist["val_avg_prec"][epoch]:.4f} {marker}'
              )
        
        if patience_tracker > patience:
            break
        
    model.load_state_dict(best_state)

    return {
        **hist,
        'best_epoch': best_epoch,
        'best_val': best_val,
        'best_state': best_state,
        'model': model
        }


if __name__ == '__main__':

    def main():
        set_seed(42)

        # Model generation
        in_dims, h_dims, out_dims = 64, [64, 64, 64], 1
        agg_fn = 'add'
        model = GCN(in_dims, h_dims, out_dims, agg_fn)

        # create the batches
        data_split = load_molhiv_data()
        train_loader = DataLoader(data_split['train'], batch_size=128, shuffle=True)
        val_loader = DataLoader(data_split['valid'], batch_size=1024)

        # loss and optimiser
        loss_fn = nn.BCEWithLogitsLoss()
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        _ = fit(model, train_loader, val_loader, 1000, opt, loss_fn, patience=30)

    main()

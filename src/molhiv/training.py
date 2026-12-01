import mlflow
from ogb.graphproppred import Evaluator
from sklearn.metrics import average_precision_score
import torch

from molhiv.model import GCN
from molhiv.utils import load_molhiv_data, set_seed
from torch_geometric.loader import DataLoader
import torch.nn as nn

from molhiv.config import Config
from dataclasses import asdict
from dotenv import load_dotenv
from collections import defaultdict
from dataclasses import asdict, fields
from molhiv.utils import config_id

load_dotenv()

evaluator = Evaluator(name="ogbg-molhiv")


def layer_key(name):
    # 'convs.0.lin.weight' -> 'convs.0'; 'encoder.embeddings.3.weight' -> 'encoder'; 'head.bias' -> 'head'
    parts = name.split(".")
    return ".".join(parts[:2]) if parts[0] == "convs" else parts[0]


def compute_metrics(input_dict):
    roc_auc = evaluator.eval(input_dict)["rocauc"]
    avg_prec = average_precision_score(input_dict["y_true"], input_dict["y_pred"])
    return {"roc_auc": roc_auc, "avg_prec": avg_prec}


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    y_pred = []
    y_true = []
    for batch in loader:
        out = model(batch)
        y_pred.append(out)
        y_true.append(batch.y)

    y_pred = torch.cat(y_pred, dim=0)
    y_true = torch.cat(y_true, dim=0)
    input_dict = {"y_true": y_true, "y_pred": y_pred}
    roc_auc = evaluator.eval(input_dict)["rocauc"]
    avg_prec = average_precision_score(y_true, y_pred)
    return {"roc_auc": roc_auc, "avg_prec": avg_prec}


def train_one_epoch(model, loader, optimizer, loss_fn):
    model.train()

    groups = defaultdict(list)
    for name, p in model.named_parameters():
        groups[layer_key(name)].append(p)
    layer_names = list(groups)
    device = next(model.parameters()).device
    sq_sum = torch.zeros(
        len(layer_names), device=device
    )  # weighted sum of squared norms
    n_seen = 0

    total_loss = 0.0
    y_pred = []
    y_true = []

    for batch in loader:
        optimizer.zero_grad()
        out = model(batch)
        is_labeled = batch.y == batch.y
        loss = loss_fn(out[is_labeled], batch.y[is_labeled].float())
        loss.backward()

        with torch.no_grad():
            sq = torch.stack(
                [sum(p.grad.pow(2).sum() for p in groups[k]) for k in layer_names]
            )
            sq_sum += sq * batch.num_graphs
            n_seen += batch.num_graphs

        optimizer.step()
        total_loss += loss.item() * batch.num_graphs
        y_pred.append(out.detach())
        y_true.append(batch.y)

    with torch.no_grad():
        rms = (sq_sum / n_seen).sqrt()
        w_norm = torch.stack(
            [sum(p.pow(2).sum() for p in groups[k]).sqrt() for k in layer_names]
        )
    grad_stats = {"grad_norm/global": (sq_sum.sum() / n_seen).sqrt().item()}

    for i, k in enumerate(layer_names):
        grad_stats[f"grad_norm/{k}"] = rms[i].item()
        grad_stats[f"grad_to_weight/{k}"] = (rms[i] / w_norm[i]).item()

    input_dict = {"y_true": torch.cat(y_true), "y_pred": torch.cat(y_pred)}
    return total_loss / len(loader.dataset), input_dict, grad_stats


def fit(
    model,
    train_loader,
    val_loader,
    train_eval_loader,
    epochs,
    optimizer,
    loss_fn,
    patience,
    verbose=False,
):
    best_val = float("-inf")
    best_state = None

    hist = {
        k: []
        for k in [
            "train_loss",
            "train_roc_auc",
            "val_roc_auc",
            "train_avg_prec",
            "val_avg_prec",
        ]
    }

    for epoch in range(epochs):
        loss, _, grad_stats = train_one_epoch(model, train_loader, optimizer, loss_fn)

        val_metrics = evaluate(model, val_loader)
        train_metrics = evaluate(model, train_eval_loader)

        # collect the training and validation metrics
        metrics = {
            "train_loss": loss,
            **{f"train_{k}": v for k, v in train_metrics.items()},
            **{f"val_{k}": v for k, v in val_metrics.items()},
            **grad_stats,
        }
        mlflow.log_metrics(metrics, step=epoch)
        for k, v in metrics.items():
            hist.setdefault(k, []).append(v)

        # log the best models with best validation score
        if hist["val_roc_auc"][epoch] > best_val:
            best_val = hist["val_roc_auc"][epoch]
            best_epoch = epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            marker = "  <- new best"
            patience_tracker = 0
        else:
            marker = ""
            patience_tracker += 1

        if verbose:
            print(
                f"epoch {epoch:3d} | loss {hist['train_loss'][epoch]:.4f} | "
                f"train ROC-AUC {hist['train_roc_auc'][epoch]:.4f} | "
                f"val ROC-AUC {hist['val_roc_auc'][epoch]:.4f} | "
                f"train avg precision {hist['train_avg_prec'][epoch]:.4f} | "
                f"val avg precision {hist['val_avg_prec'][epoch]:.4f} {marker}"
            )

        if patience_tracker >= patience:
            break

    model.load_state_dict(best_state)
    mlflow.log_metrics({"best_val_roc_auc": best_val, "best_epoch": best_epoch})
    mlflow.pytorch.log_state_dict(best_state, artifact_path="best_model")

    return {
        **hist,
        "best_epoch": best_epoch,
        "best_val": best_val,
        "best_state": best_state,
        "model": model,
    }


if __name__ == "__main__":

    def main(cfg: Config):
        from pathlib import Path

        ROOT = Path(__file__).resolve().parents[2]
        if cfg.num_threads > 0:
            torch.set_num_threads(cfg.num_threads)

        cid = config_id(cfg)
        if mlflow.get_experiment_by_name("Molhiv") is None:
            mlflow.create_experiment(
                "Molhiv", artifact_location=(ROOT / "mlruns").as_uri()
            )
        mlflow.set_experiment("Molhiv")

        with mlflow.start_run(
            run_name=f"GCN {cid} - seed {cfg.seed}", log_system_metrics=True
        ):
            mlflow.log_params(asdict(cfg))
            mlflow.set_tags({"dataset": "molhiv", "model": "GCN", "config_id": cid})
            set_seed(cfg.seed)

            # Model generation
            model = GCN(cfg.emb_dim, cfg.h_dims, cfg.out_dims, cfg.agg_fn, cfg.p)

            # create the batches
            data_split = load_molhiv_data(
                root=str(ROOT / "data"),
                train_size=cfg.train_size,
                seed=cfg.train_subset_seed,
            )
            train_loader = DataLoader(
                data_split["train"],
                batch_size=cfg.batch_size,
                shuffle=True,
                num_workers=cfg.num_workers,
                persistent_workers=cfg.num_workers > 0,
            )
            val_loader = DataLoader(data_split["valid"], batch_size=1024)
            train_eval_loader = DataLoader(data_split["train"], batch_size=50_000)

            # loss and optimiser
            loss_fn = nn.BCEWithLogitsLoss()
            opt = getattr(torch.optim, cfg.optimizer)(
                model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
            )
            _ = fit(
                model,
                train_loader,
                val_loader,
                train_eval_loader,
                cfg.max_epochs,
                opt,
                loss_fn,
                patience=cfg.patience,
            )

    main(Config())

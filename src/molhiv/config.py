from dataclasses import dataclass, field


@dataclass
class Config:
    # reproducibility
    seed: int = 42  # global seed: weight init, shuffle order

    # data
    train_size: int = 50_000
    train_subset_seed: int = 0  # selects which 12k training graphs are used
    batch_size: int = 128

    # model
    emb_dim: int = 64  # AtomEncoder output size (was "in_dims")
    h_dims: list[int] = field(default_factory=lambda: [64, 64, 64, 64, 64])
    out_dims: int = 1
    agg_fn: str = "mean"  # "add" or "mean"
    p: float = 0.1

    # training
    optimizer: str = "AdamW"  # must match a class name in torch.optim
    lr: float = 1e-3
    max_epochs: int = 1000
    patience: int = 20
    weight_decay: float = 1e-1

    # execution (do not affect results)
    num_threads: int = 2  # 0 = PyTorch default
    num_workers: int = 1

    def __post_init__(self):
        if self.agg_fn not in {"add", "mean"}:
            raise ValueError(f"agg_fn must be 'add' or 'mean', got {self.agg_fn!r}")

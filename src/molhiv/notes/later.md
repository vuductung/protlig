# Later

Ideas parked so they do not compete with the current cycle. Review in the week 6 retrospective.

## 2026-12-01 — Pretrain-then-fine-tune rung for the binding-affinity GNN

**Idea.** Add a rung to the protlig capability ladder: pretrain the ligand GNN encoder (GIN with edge features) with self-supervision on unlabeled molecules, then fine-tune on PDBbind (CleanSplit). Optionally add ESM-2 embeddings as protein features at rung L4.

**Not a foundation model.** A GNN pretrained on 250k molecules and fine-tuned for one task is a pretrained encoder, not a foundation model.

**Trigger (choose it as the next cycle only if this holds).** The week 5 diagnostics and week 6 binding-affinity baselines show a documented failure that pretraining could plausibly fix, for example high error on ligand scaffolds that are rare in training.

**Prerequisites from the current plan.**
- GIN and GINE implemented and tested against PyG (week 2).
- Over-smoothing / embedding diagnostics (week 5).
- Binding-affinity baselines with seeds and bootstrap confidence intervals on CleanSplit (week 6).

**Main risk.** Negative transfer: Hu et al. (P6) report that naive pretraining strategies can make fine-tuned performance worse than no pretraining (for one strategy, 2 of 8 downstream tasks). Compare against a non-pretrained baseline with the same architecture, split and number of seeds.

**Resources.**
- P6: Hu et al. 2020, Strategies for Pre-training Graph Neural Networks (arXiv 1905.12265) — attribute masking and context prediction (§3.1); GIN with edge features (Appendix A). They pretrained on 2M ZINC15 molecules.
- Data on hand: `data/zink250k/zinc250k.csv` (250k molecules, 8x fewer than Hu et al.).
- Compute: MPCDF Raven, A100 GPUs. Training time at 250k molecules not yet measured.

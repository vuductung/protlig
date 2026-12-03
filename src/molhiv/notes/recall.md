# Recall queue

Each finished derivation is re-derived on a blank page without notes, 1, 7 and 30 days after it was learned.

How to fill in the table:

1. **Learned:** the date you first derived it.
2. **+1 d, +7 d, +30 d:** the date of the recall and the result, for example `2026-12-09 Y` (without notes) or `2026-12-09 N` (needed notes).
3. **If a recall fails (N):** write in the log what was missing, and restart the schedule from that date (+1, +7, +30 days again).
4. **Status:** `open` until the +30 d recall succeeds, then `done`.

The rows below are the recall items listed in the study plan. Add your own rows at the bottom.

| Week | Item | Learned | +1 d | +7 d | +30 d | Status |
| --- | --- | --- | --- | --- | --- | --- |
| W1 | xᵀLx = Σ over edges (xᵢ − xⱼ)² | | | | | |
| W1 | L is positive semidefinite; multiplicity of eigenvalue 0 = number of connected components | | | | | |
| W1 | Renormalization trick: first-order Chebyshev filter → Â = D̃^(−1/2)(A+I)D̃^(−1/2) | | | | | |
| W1 | Eigenvalues of Â lie in (−1, 1] | | | | | |
| W1 | MPNN equations (message, aggregation, update) | | | | | |
| W2 | Multisets that mean and max aggregation cannot distinguish | | | | | |
| W2 | Injectivity of sum aggregation (P4 Lemma 5, Corollary 6) | | | | | |
| W2 | 1-WL colour refinement algorithm | | | | | |
| W2 | GIN update rule | | | | | |
| W2 | SVD definition; Eckart–Young theorem | | | | | |
| W3 | Softmax Jacobian diag(s) − ssᵀ | | | | | |
| W3 | GCN backward pass: ∂L/∂W = (ÂH)ᵀG, ∂L/∂H = ÂᵀGWᵀ | | | | | |
| W3 | Backward of gather = scatter-add; backward of scatter-sum = gather | | | | | |
| W3 | Momentum and Adam update rules | | | | | |
| W3 | Lagrangian of a constrained optimization problem | | | | | |
| W4 | Softmax properties (shift invariance, probability vector, convex hull) | | | | | |
| W4 | GAT score decomposition LeakyReLU(a₁ᵀWhᵢ + a₂ᵀWhⱼ) | | | | | |
| W4 | Multi-head attention: concatenation and averaging | | | | | |
| W4 | Static vs dynamic attention (P10 Theorem 1) | | | | | |
| W4 | Bayes' theorem | | | | | |
| W4 | Gaussian conditioning | | | | | |
| W5 | Âᵏx → (uᵀx)u with uᵢ ∝ √(dᵢ + 1); rate |λ₂|ᵏ | | | | | |
| W5 | Dirichlet energy definition; E(XW) ≤ ‖W‖₂²·E(X) (P12 Lemma 3.2) | | | | | |
| W5 | Power iteration | | | | | |
| W5 | PCA: maximum-variance view and projection view | | | | | |
| W5 | PairNorm formula | | | | | |
| W6 | Binary cross-entropy = Bernoulli negative log-likelihood; MSE = Gaussian negative log-likelihood | | | | | |
| W6 | MAP with Gaussian prior = least squares + L2 penalty | | | | | |

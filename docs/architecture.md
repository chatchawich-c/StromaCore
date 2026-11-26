# 4-Stratum Decomposition Architecture

$$\hat{y}_t = g_{\text{global}}(\mathbf{z}_t;\, \boldsymbol{\beta}) + \sum_{m=1}^{M} \eta_m \, T_m^{\text{obl}}(\mathbf{z}_t;\, \mathbf{W}_m, \boldsymbol{\theta}_m)$$

1. **Stratum 1 (Sequence Front-End & Sparse Gating):** Multi-timescale diagonal SSM ($h_t^{(k)} = \lambda_k h_{t-1}^{(k)} + (1 - \lambda_k) x_t$, `#![no_std]`), 84 fixed ternary dilated kernels (`L=9`) with PPV pooling, and soft-threshold feature gating.
2. **Stratum 2 (Global Smooth & Monotonic Base):** Linear + quadratic Integrated Splines ($I_{j,r}$) enforcing directional monotonicity and linear extrapolation outside training knots.
3. **Stratum 3 (Sparse Oblique Oblivious Trees + RLS Leaves):** Symmetric hyperplane splits ($\|\mathbf{v}_d\|_0 \le 4$) with stack-allocated $\mathcal{O}(1)$ EW-RLS leaves.
4. **Stratum 4 (Distributional Natural Gradient & Online ACI):** Fisher natural gradients for Gaussian/Student-$t$ likelihoods calibrated via Online Adaptive Conformal Inference.

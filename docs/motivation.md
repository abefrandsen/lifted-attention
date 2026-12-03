# LAttenT: Mathematical Motivation

## 1. The Limitation of Static Values in Standard Attention

In standard scaled dot-product attention, a query $`q_j \in \mathbb{R}^d`$ attends over keys $`\{k_i\}_{i=1}^N`$ with weights $`\alpha_{ji} = \mathrm{softmax}_i(q_j^\top k_i / \sqrt{d})`$ and aggregates value vectors:

$$o_j = \sum_{i=1}^N \alpha_{ji} v_i$$

Here, the **routing weights** $`\alpha_{ji}`$ adapt to the $`(q_j, k_i)`$ pair, but the **payload** $`v_i`$ depends only on position $`i`$. Whenever a query attends broadly over multiple tokens, every attended token contributes the same fixed vector $`v_i`$ regardless of what $`q_j`$ is asking for.

---

## 2. Multilinear Pairwise Values Factor Out

A natural first attempt is to make the value vector a low-rank (CP-decomposed) trilinear function of $`(q_j, k_i)`$:

$$v_{j,i} = \sum_{r=1}^R \langle q_j, t_{1,r}\rangle \langle k_i, t_{2,r}\rangle\, t_{3,r}$$

Letting $`a_j = T_1 q_j \in \mathbb{R}^R`$ and $`b_i = T_2 k_i \in \mathbb{R}^R`$, substituting $`v_{j,i}`$ into the attention sum pulls $`a_j`$ straight out of the sum:

$$\sum_{i=1}^N \alpha_{ji} v_{j,i} = T_3\left(a_j \odot \sum_{i=1}^N \alpha_{ji} b_i\right)$$

Because $`\sum_i \alpha_{ji}`$ is linear, a purely multilinear value is **algebraically equivalent to post-aggregation query gating**—efficient ($`O(NdR)`$ projection overhead and FlashAttention-compatible), but limited to seeing only the first moment $`\bar{b}_j = \sum_i \alpha_{ji} b_i`$ of the attended keys.

---

## 3. True Pairwise Adaptivity via Pre-Aggregation Nonlinearity

To make the value genuinely adaptive to each $`(q_j, k_i)`$ pair, we place a nonlinearity $`\phi`$ **inside** the attention sum, using a unified bilinear-affine interaction

$$\mathrm{int}(a, b) = \gamma \odot (a \odot b) + (1 - \gamma) \odot (a + b) + c$$

with learned per-component mixing gate $`\gamma = \sigma(\tilde{\gamma}) \in (0, 1)^R`$ and bias $`c \in \mathbb{R}^R`$:

$$o_j = \sum_{i=1}^N \alpha_{ji} v_i + T_3 \sum_{i=1}^N \alpha_{ji}\,\phi\big(\mathrm{int}(a_j, b_i)\big)$$

Because $`\phi`$ does not commute with $`\sum_i \alpha_{ji}`$, this is strictly distinct from **Post-Aggregation Query-Gating**:

$$o_j^{\text{post}} = \sum_{i=1}^N \alpha_{ji} v_i + T_3\,\phi\big(\mathrm{int}(a_j, \bar{b}_j)\big)$$

despite having the **exact same parameters**. Whenever attention is diffuse (non-1-hot), each $`(q_j, k_i)`$ pair can selectively activate or transform different rank-$`r`$ value components before aggregation, at $`O(N^2 H R)`$ pairwise compute.

---

## 4. Recovering FlashAttention via Separable Feature-Map Lifting

For each query $`q_j`$, the attention sum computes the weighted expectation $`\mathbb{E}_{i \sim \alpha_j}[\phi(\mathrm{int}(a_j, b_i))]`$. Any square-integrable bivariate function admits a separable (Hilbert-Schmidt / SVD) feature-map expansion:

$$\phi\big(\mathrm{int}(a, b)\big) \approx \sum_{m=1}^M \xi_m(a)\,\psi_m(b) = \langle \xi(a),\, \psi(b) \rangle$$

Because $`\xi(a_j)`$ does not depend on $`i`$, it pulls out of the attention sum:

$$\sum_{i=1}^N \alpha_{ji}\,\phi\big(\mathrm{int}(a_j, b_i)\big) \approx \sum_{m=1}^M \xi_m(a_j) \left(\sum_{i=1}^N \alpha_{ji}\,\psi_m(b_i)\right)$$

Concatenating $`[v_i,\; \psi(b_i)]`$ along the head dimension of $`V`$ computes all $`M`$ lifted aggregations in a **single standard FlashAttention call** on Tensor Cores, then combines them with the query readout $`\xi(a_j)`$ afterward. (This is analogous to how kernelized linear attention factorizes the softmax kernel $`\exp(q^\top k)`$, except applied to the *value* nonlinearity while keeping exact softmax attention intact.)

- **Exact liftings:**
  - *Polynomial:* For a degree-$`p`$ polynomial $`\phi`$, $`\psi(b) = [b, b^2, \dots, b^p]`$ is algebraically exact, giving the query access to higher-order moments (e.g., variance $`\mathbb{E}[b^2] - \mathbb{E}[b]^2`$) of the attended keys.
  - *Fourier:* For shift-invariant $`\phi(a - b) = \sum_k w_k \cos(\omega_k(a - b) + \theta_k)`$, $`\psi(b) = [\cos(\omega_k b), \sin(\omega_k b)]`$ is algebraically exact.
- **General liftings:** Orthogonal Chebyshev polynomials on $`\tanh`$-bounded inputs (staying in $`[-1, 1]`$) or learned neural feature maps $`(\xi, \psi)`$ avoid specifying $`\phi`$ analytically.
- **The expressivity boundary:** Smooth $`\phi`$ has rapidly decaying singular values, so small $`M \in \{2, 3, 4\}`$ recovers nearly all of Pre-Agg's pairwise nonlinearity at FlashAttention speed. Sharp/thresholding interactions (e.g., $`\mathrm{ReLU}(a - b)`$) have high numerical rank, separating exact $`O(N^2 H R)`$ Pre-Agg from finite-rank lifting.

---

## 5. Summary of the Four-Way Comparison

| Variant | Value Pathway | What Attention Aggregates | Extra Cost (per layer) | FlashAttention? |
| :--- | :--- | :--- | :--- | :--- |
| **Vanilla MHA** | $`\sum_i \alpha_{ji} v_i`$ | Linear $`v_i`$ | $`0`$ | Native |
| **Post-Agg Query-Gated** | $`\sum_i \alpha_{ji} v_i + T_3\phi(\mathrm{int}(a_j, \bar{b}_j))`$ | 1st moment $`\mathbb{E}[b_i]`$ | $`O(N^2 H R)`$ Tensor Core + $`O(N H R)`$ elem. | Native (`[v, b]`) |
| **Lifted Value (LAttenT)** | $`\sum_i \alpha_{ji} v_i + T_3\langle \xi(a_j), \bar{\psi}_j\rangle`$ | Lifted features $`\mathbb{E}[\psi(b_i)]`$ | $`O(N^2 H R M)`$ Tensor Core | Native (`[v, psi(b)]`) |
| **Pre-Agg Nonlinear** | $`\sum_i \alpha_{ji} v_i + T_3\sum_i \alpha_{ji}\phi(\mathrm{int}(a_j, b_i))`$ | Arbitrary pairwise $`\phi(\mathrm{int}(a_j, b_i))`$ | $`O(N^2 H R)`$ elementwise | Needs custom fused kernel |

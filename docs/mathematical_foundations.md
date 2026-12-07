# Mathematical Foundations of Forecasting & Inventory Optimization

This reference connects the statistical and optimization mathematics directly to the Python implementations in `ml/models/`, `ml/evaluation/`, `ml/features/`, and `ml/inventory/`.

---

## 1. Leak-Free Time-Series Feature Engineering (`ml/features/engineering.py`)

Given daily SKU demand $y_{i,t}$ for product $i$ on day $t$:

- **Lag Features**:
  $$\text{lag}_k(i, t) = y_{i, t-k}, \quad k \in \{1, 7, 14, 28\}$$
- **Shifted Rolling Statistics** (computed strictly over $\{t-1, \dots, t-w\}$ so $y_{i,t}$ never leaks into its own features):
  $$\mu_w(i,t) = \frac{1}{w} \sum_{j=1}^{w} y_{i, t-j}, \qquad \sigma_w(i,t) = \sqrt{\frac{1}{w} \sum_{j=1}^{w} \left(y_{i, t-j} - \mu_w(i,t)\right)^2}$$
- **Cyclical Calendar Encoding**:
  $$\text{dow\_sin}(t) = \sin\!\left(\frac{2\pi \cdot \text{dow}(t)}{7}\right), \quad \text{dow\_cos}(t) = \cos\!\left(\frac{2\pi \cdot \text{dow}(t)}{7}\right)$$

---

## 2. Forecasting Models (`ml/models/`)

### Model 1: Linear Regression (Ridge-Regularized)
- **Hypothesis**: $\hat{y} = \beta_0 + \mathbf{w}^\top \mathbf{x}$
- **Residual**: $e_i = y_i - \hat{y}_i$
- **Regularized Least Squares Objective**:
  $$\min_{\mathbf{w}, \beta_0} \frac{1}{N} \sum_{i=1}^{N} (y_i - \beta_0 - \mathbf{w}^\top \mathbf{x}_i)^2 + \alpha \|\mathbf{w}\|_2^2$$
- **Closed-Form Solution**: $\hat{\mathbf{w}} = (\mathbf{X}^\top \mathbf{X} + \alpha \mathbf{I})^{-1}\mathbf{X}^\top \mathbf{y}$
- **Strengths/Weaknesses**: Fast, interpretable coefficients, extrapolates linear trends; cannot naturally model non-linear interactions like `is_promotion * price_drop` or threshold effects.

### Model 2: Random Forest Regressor
- **Bootstrap Bagging**: Trains $B$ independent decision trees $\{T_b\}_{b=1}^B$ on bootstrap samples $\mathcal{D}_b$ drawn with replacement.
- **Random Feature Subspacing**: At each node split, only $m < p$ candidate features are evaluated, decorrelating trees and reducing variance:
  $$\hat{y}(\mathbf{x}) = \frac{1}{B} \sum_{b=1}^{B} T_b(\mathbf{x}), \qquad \text{Var}(\bar{T}) = \rho \sigma^2 + \frac{1-\rho}{B}\sigma^2$$
- **Strengths/Weaknesses**: Resistant to outliers and overfitting without heavy tuning; memory-heavy for large ensembles and cannot extrapolate beyond training target bounds.

### Model 3: XGBoost (Extreme Gradient Boosting)
- **Additive Residual Learning**: $\hat{y}_i^{(t)} = \hat{y}_i^{(t-1)} + \eta f_t(\mathbf{x}_i)$ where $\eta$ is the learning rate.
- **Second-Order Taylor Objective**:
  $$\mathcal{L}^{(t)} \approx \sum_{i=1}^n \left[ g_i f_t(\mathbf{x}_i) + \frac{1}{2} h_i f_t^2(\mathbf{x}_i) \right] + \gamma T + \frac{1}{2}\lambda \sum_{j=1}^{T} w_j^2$$
  where for squared error loss $\ell(y_i, \hat{y}_i) = \frac{1}{2}(y_i - \hat{y}_i)^2$:
  $$g_i = \frac{\partial \ell}{\partial \hat{y}_i^{(t-1)}} = \hat{y}_i^{(t-1)} - y_i, \qquad h_i = \frac{\partial^2 \ell}{\partial (\hat{y}_i^{(t-1)})^2} = 1$$
- **Optimal Leaf Weight & Split Gain**:
  $$w_j^* = -\frac{\sum_{i \in I_j} g_i}{\sum_{i \in I_j} h_i + \lambda}, \qquad \text{Gain} = \frac{1}{2}\left[\frac{G_L^2}{H_L+\lambda} + \frac{G_R^2}{H_R+\lambda} - \frac{(G_L+G_R)^2}{H_L+H_R+\lambda}\right] - \gamma$$
- **Numerical Example**: Suppose 3 samples in a leaf have true demand $y = [10, 14, 12]$ and previous prediction $\hat{y}^{(0)} = 10$. Gradients are $g = [0, -4, -2]$ ($\sum g = -6$), Hessians $h = [1, 1, 1]$ ($\sum h = 3$). With $\lambda = 3$, optimal leaf weight is $w^* = -(-6)/(3+3) = +1.0$. With $\eta = 0.5$, updated prediction moves toward the mean: $10 + 0.5(1.0) = 10.5$.

### Model 4: LightGBM
- **Histogram Binning**: Discretizes continuous features into $k$ bins (e.g. 255), reducing split scan complexity from $O(\#\text{data})$ to $O(\#\text{bins})$.
- **Leaf-Wise Tree Growth**: Expands the leaf with maximum loss reduction rather than level-by-level, achieving lower loss with fewer splits (controlled via `num_leaves` and `min_child_samples`).
- **GOSS & EFB**: Gradient-based One-Side Sampling retains large-gradient instances while downsampling small-gradient ones; Exclusive Feature Bundling merges sparse mutually exclusive features (such as one-hot categories).

### Model 5: SARIMA $(p,d,q)(P,D,Q)_s$
$$\Phi_P(B^s)\phi_p(B)(1-B)^d(1-B^s)^D y_t = \Theta_Q(B^s)\theta_q(B)\varepsilon_t$$
- $p, P$: Autoregressive orders (identified via PACF).
- $d, D$: Differencing orders to achieve weak stationarity.
- $q, Q$: Moving average orders (identified via ACF).
- $s = 7$: Weekly retail seasonality cycle.

### Model 6: Validation-Weighted Ensemble
$$\hat{y}_{\text{ens}} = \sum_{m=1}^{M} w_m \hat{y}_m, \quad \text{s.t. } \sum_{m=1}^{M} w_m = 1,\; w_m \ge 0$$
Weights $w_m$ are solved by minimizing validation MSE via SLSQP **exclusively on the validation split**, never touching the held-out test set.

---

## 3. Evaluation Metrics (`ml/evaluation/metrics.py`)

- $\text{MAE} = \frac{1}{n}\sum |y_i - \hat{y}_i|$
- $\text{MSE} = \frac{1}{n}\sum (y_i - \hat{y}_i)^2$, $\quad \text{RMSE} = \sqrt{\text{MSE}}$
- $\text{WAPE} = 100 \times \frac{\sum |y_i - \hat{y}_i|}{\sum |y_i|}$ (robust to zero-sales days and volume-weighted across SKUs)
- $\text{MAPE}_{>0} = \frac{100}{|\{i: y_i > 0\}|}\sum_{y_i > 0} \frac{|y_i - \hat{y}_i|}{y_i}$
- $\text{sMAPE} = \frac{100}{n}\sum \frac{2|y_i - \hat{y}_i|}{|y_i| + |\hat{y}_i|}$

---

## 4. Inventory Optimization (`ml/inventory/optimizer.py`)

- **Safety Stock**: $SS = \lceil Z \cdot \sigma_d \cdot \sqrt{L} \rceil$
  *Assumptions*: i.i.d. normal daily demand deviations and deterministic lead time $L$.
- **Reorder Point**: $ROP = \lceil \bar{d} \cdot L + SS \rceil$
- **Recommended Order Quantity**: $ROQ = \max(0, \text{TargetStock} - I_{\text{current}} - I_{\text{incoming}})$
  where $\text{TargetStock} = \lceil \bar{d} \cdot (L + \text{CoverageDays}) + SS \rceil$.

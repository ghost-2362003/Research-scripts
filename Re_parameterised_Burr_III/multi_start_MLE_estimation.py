"""
Do MLE estimation for finding param estimates for real-world data
"""

from MLE_estimation import nll_sim, score_equations, evaluate_fit
import numpy as np
from scipy import optimize


def fit_mle_multistart(x: np.ndarray, starts: list[np.ndarray]) -> np.ndarray:
    bounds = [(1e-6, None), (1e-6, None), (1e-6, None)]
    best_nll = np.inf
    best_hat = starts[0].copy()

    for p0 in starts:
        opt_min = optimize.minimize(
            nll_sim, p0, args=(x,), method="L-BFGS-B", bounds=bounds
        )
        opt_root = optimize.root(score_equations, opt_min.x, args=(x,), method="hybr")
        cand = (
            opt_root.x if opt_root.success and np.all(opt_root.x > 1e-6) else opt_min.x
        )
        val = nll_sim(cand, x)
        if val < best_nll:
            best_nll = val
            best_hat = cand

    return best_hat


def main():
    x_raw = np.loadtxt("datasets/Water_Capacity_scaled.csv", skiprows=1)

    x = np.asarray(x_raw, dtype=np.float64)
    x = x[np.isfinite(x)]
    x = x[(x > 0.0) & (x < 1.0)]

    starts = [
        np.array([1.0, 1.0, 1.0]),
        np.array([2.0, 0.5, 1.0]),
        np.array([0.8, 2.0, 0.5]),
        np.array([4.0, 0.4, 1.2]),
    ]
    mle = fit_mle_multistart(x, starts)
    metrics = evaluate_fit(x, mle, nll_sim)

    print(f"Sample size n:       {len(x)}")
    print(f"MLE (alpha, beta, s): {np.round(mle, 4)}")
    print(f"Score norm:          {np.linalg.norm(score_equations(mle, x)):.4e}")
    print("Fit metrics:        ", metrics)


if __name__ == "__main__":
    main()

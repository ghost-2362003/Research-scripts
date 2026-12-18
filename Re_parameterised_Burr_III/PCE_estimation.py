"""PCE: Percentile Estimation method"""

import sys
from pathlib import Path

# Add the parent folder (the one containing 'Re_parameterised_Burr_III') to Python's path
root_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root_dir))

import numpy as np
from scipy import optimize, stats
from Re_parameterised_Burr_III.shape_sim.pdf_cdf_shape import ub_3_cdf
from MLE_estimation import (
    simulate_input_from_quant_func,
)  # For generating the data points


def ss_log(params: np.ndarray, ln_x_sorted: np.ndarray, p_pos: np.ndarray) -> float:
    alpha, beta, s = params

    if alpha <= 1e-6 or beta <= 1e-6 or s <= 1e-6:
        return np.inf

    w = np.maximum(np.expm1(-np.log1p(-p_pos) / beta), 1e-300)
    eta = np.exp(-np.log(w) / alpha)
    res = ln_x_sorted + s * eta
    return float(np.sum(res**2))


def score_equations(
    params: np.ndarray, ln_x_sorted: np.ndarray, p_pos: np.ndarray
) -> np.ndarray:
    alpha, beta, s = params

    if alpha <= 1e-6 or beta <= 1e-6 or s <= 1e-6:
        return np.array([1e6, 1e6, 1e6], dtype=float)

    ln_1mp = np.log1p(-p_pos)
    w = np.maximum(np.expm1(-ln_1mp / beta), 1e-300)
    eta = np.exp(-np.log(w) / alpha)
    res = ln_x_sorted + s * eta

    d_alpha = (2 * s / (alpha**2)) * np.sum(res * eta * np.log(w))

    d_beta = (-2 * s / (alpha * (beta**2))) * np.sum(
        res * eta * ((w + 1.0) / w) * ln_1mp
    )

    d_s = 2 * np.sum(res * eta)

    return np.array([d_alpha, d_beta, d_s], dtype=float)


def main():
    alpha_true, beta_true, s_true = 3.7, 0.37, 1.06
    data_sample = simulate_input_from_quant_func(20000, alpha_true, beta_true, s_true)

    x_sorted = np.sort(np.asarray(data_sample, dtype=np.float64))
    n = len(x_sorted)
    ln_x_sorted = np.log(x_sorted)
    p_pos = np.arange(1, n + 1, dtype=np.float64) / (n + 1.0)

    parameter_init = np.array([1.0, 1.0, 1.0])
    bounds = [(1e-6, None), (1e-6, None), (1e-6, None)]

    opt_min = optimize.minimize(
        ss_log,
        parameter_init,
        args=(ln_x_sorted, p_pos),
        method="L-BFGS-B",
        bounds=bounds,
    )
    opt_root = optimize.root(
        score_equations, opt_min.x, args=(ln_x_sorted, p_pos), method="hybr"
    )

    pce_hat = opt_root.x if opt_root.success else opt_min.x
    ks_res = stats.kstest(data_sample, lambda vals: ub_3_cdf(vals, *pce_hat))

    print(f"True (alpha, beta, s): ({alpha_true}, {beta_true}, {s_true})")
    print(f"PCE  (alpha, beta, s): {np.round(pce_hat, 4)}")
    print(
        "Normal eq norm:"
        f" {np.linalg.norm(score_equations(pce_hat, ln_x_sorted, p_pos)):.4e}"
    )
    print("SS_log:      " f" {round(ss_log(pce_hat, ln_x_sorted, p_pos), 4)}")
    print(
        f"KS D / p-value:  {round(float(ks_res.statistic), 4)} /"
        f" {round(float(ks_res.pvalue), 4)}"
    )


if __name__ == "__main__":
    main()

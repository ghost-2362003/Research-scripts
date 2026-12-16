"""
NETUB-3 is the one with 3 parameters (alpha, beta, s)
_mg_ub3 is the one from modi gill's paper with 2 parameters (alpha, beta)
"""

from MLE_estimation import nll_sim
from multi_start_MLE_estimation import fit_mle_multistart
from compare_kum_beta_netub3_perf import print_model_row
import numpy as np
from scipy import optimize, stats
from shape_simulation import ub_3_cdf


def _mg_ub3_nll(
    params: np.ndarray, ln_x: np.ndarray, ln_odds: np.ndarray, n: int
) -> float:
    alpha, beta = params
    if not (np.isfinite(alpha) and np.isfinite(beta) and alpha > 1e-6 and beta > 1e-6):
        return np.inf
    ln_t = beta * ln_odds
    log1p_t = np.logaddexp(0.0, ln_t)
    ll = (
        n * (np.log(alpha) + np.log(beta))
        - 2.0 * np.sum(ln_x)
        + (beta - 1.0) * np.sum(ln_odds)
        - (alpha + 1.0) * np.sum(log1p_t)
    )
    val = float(-ll)
    return val if np.isfinite(val) else np.inf


def _mg_ub3_score(params: np.ndarray, ln_odds: np.ndarray, n: int) -> np.ndarray:
    alpha, beta = params
    if not (np.isfinite(alpha) and np.isfinite(beta) and alpha > 1e-6 and beta > 1e-6):
        return np.array([1e6, 1e6], dtype=np.float64)
    ln_t = beta * ln_odds
    log1p_t = np.logaddexp(0.0, ln_t)
    frac = np.exp(np.clip(ln_t - log1p_t, -700.0, 0.0))

    d_alpha = (n / alpha) - np.sum(log1p_t)
    d_beta = (n / beta) + np.sum(ln_odds) - (alpha + 1.0) * np.sum(frac * ln_odds)
    out = np.array([d_alpha, d_beta], dtype=np.float64)
    return out if np.all(np.isfinite(out)) else np.array([1e6, 1e6], dtype=np.float64)


def _mg_ub3_cdf(vals: np.ndarray, lam: float, b: float) -> np.ndarray:
    v_arr = np.asarray(vals, dtype=np.float64)
    out = np.zeros_like(v_arr, dtype=np.float64)
    out[v_arr >= 1.0] = 1.0
    mask = (v_arr > 0.0) & (v_arr < 1.0)
    if np.any(mask):
        xm = v_arr[mask]
        ln_odds = np.log1p(-xm) - np.log(xm)  # ln((1 - x) / x) = ln(1/x - 1)
        log1p_t = np.logaddexp(0.0, b * ln_odds)
        out[mask] = np.exp(-lam * log1p_t)
    return out


def fit_mg_ub3_mle(x: np.ndarray) -> tuple[np.ndarray, float, float, callable]:
    """MLE for Modi & Gill (2020) 2-parameter Unit Burr-III."""
    n = len(x)
    ln_x = np.log(x)
    ln_odds = np.log1p(-x) - ln_x

    starts = [
        np.array([0.5, 3.5]),
        np.array([1.0, 1.0]),
        np.array([2.0, 2.0]),
        np.array([0.5, 0.8]),
    ]
    bounds = [(1e-6, None), (1e-6, None)]
    best_nll = np.inf
    best_hat = starts[0].copy()

    for p0 in starts:
        opt_min = optimize.minimize(
            _mg_ub3_nll, p0, args=(ln_x, ln_odds, n), method="L-BFGS-B", bounds=bounds
        )
        opt_root = optimize.root(
            _mg_ub3_score, opt_min.x, args=(ln_odds, n), method="hybr"
        )
        cand = (
            opt_root.x if opt_root.success and np.all(opt_root.x > 1e-6) else opt_min.x
        )
        val = _mg_ub3_nll(cand, ln_x, ln_odds, n)
        if val < best_nll:
            best_nll = val
            best_hat = cand

    alpha_hat, beta_hat = best_hat
    max_ll = -best_nll
    score_norm = float(np.linalg.norm(_mg_ub3_score(best_hat, ln_odds, n)))
    cdf_fn = lambda vals: _mg_ub3_cdf(vals, alpha_hat, beta_hat)
    return best_hat, max_ll, score_norm, cdf_fn


def main() -> None:
    # Water Capacity scaled dataset
    dataset = "datasets/Finance_data.csv"  # <----- MODIFY THE DATASET NAME HERE
    x_raw = np.loadtxt(dataset, skiprows=1)
    x = np.asarray(x_raw, dtype=np.float64)
    x = x[np.isfinite(x)]
    x = x[(x > 0.0) & (x < 1.0)]

    """x = np.array(  ## susquehanna river dataset (Modi Gill paper)
        [
            0.654,
            0.613,
            0.315,
            0.449,
            0.297,
            0.402,
            0.379,
            0.423,
            0.379,
            0.324,
            0.269,
            0.740,
            0.418,
            0.412,
            0.494,
            0.416,
            0.338,
            0.392,
            0.484,
            0.265,
        ],
        dtype=np.float64,
    )"""

    """x = np.array(  # bury[3] dataset (Modi Gill's paper)
        [
            0.461,
            0.432,
            0.237,
            0.113,
            0.526,
            0.278,
            0.275,
            0.309,
            0.670,
            0.428,
            0.556,
            0.402,
            0.472,
            0.226,
            0.632,
            0.533,
            0.309,
            0.417,
            0.495,
            0.241,
        ],
        dtype=np.float64,
    )"""

    starts_3p = [
        np.array([1.0, 1.0, 1.0]),
        np.array([2.0, 0.5, 1.0]),
        np.array([0.8, 2.0, 0.5]),
        np.array([4.0, 0.4, 1.2]),
    ]
    ub3_hat = fit_mle_multistart(x, starts_3p)
    ub3_ll = -nll_sim(ub3_hat, x)

    mg_hat, mg_ll, mg_snorm, mg_cdf = fit_mg_ub3_mle(x)

    print(f"Sample size n = {len(x)} (Modi-Gill score norm = {mg_snorm:.4e})")
    print_model_row(
        "UB-III (3p, exp)", ub3_hat, 3, ub3_ll, lambda vals: ub_3_cdf(vals, *ub3_hat), x
    )
    print_model_row("UB-III (Modi-Gill)", mg_hat, 2, mg_ll, mg_cdf, x)


if __name__ == "__main__":
    main()

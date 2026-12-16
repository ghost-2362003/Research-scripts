import numpy as np
from scipy import optimize, special, stats
from MLE_estimation import nll_sim, score_equations
from multi_start_MLE_estimation import fit_mle_multistart
from shape_simulation import ub_3_cdf


def _beta_nll(
    params: np.ndarray, ln_x: np.ndarray, ln_1mx: np.ndarray, n: int
) -> float:
    alpha, beta = params
    if not (np.isfinite(alpha) and np.isfinite(beta) and alpha > 1e-6 and beta > 1e-6):
        return np.inf
    ll = (
        (alpha - 1.0) * np.sum(ln_x)
        + (beta - 1.0) * np.sum(ln_1mx)
        - n * special.betaln(alpha, beta)
    )
    val = float(-ll)
    return val if np.isfinite(val) else np.inf


def fit_beta_mle(x: np.ndarray) -> tuple[np.ndarray, float, callable]:
    n = len(x)
    ln_x = np.log(x)
    ln_1mx = np.log1p(-x)

    mean_x = float(np.mean(x))
    var_x = max(float(np.var(x, ddof=1)), 1e-6)
    common = max(mean_x * (1.0 - mean_x) / var_x - 1.0, 0.2)
    init = np.array(
        [max(mean_x * common, 0.1), max((1.0 - mean_x) * common, 0.1)], dtype=np.float64
    )

    res = optimize.minimize(
        _beta_nll,
        init,
        args=(ln_x, ln_1mx, n),
        method="L-BFGS-B",
        bounds=[(1e-5, None), (1e-5, None)],
    )
    alpha_hat, beta_hat = res.x
    max_ll = -_beta_nll(res.x, ln_x, ln_1mx, n)
    cdf_fn = lambda vals: stats.beta.cdf(vals, alpha_hat, beta_hat)
    return res.x, max_ll, cdf_fn


def _kum_nll(params: np.ndarray, ln_x: np.ndarray, n: int) -> float:
    alpha, beta = params
    if not (np.isfinite(alpha) and np.isfinite(beta) and alpha > 1e-6 and beta > 1e-6):
        return np.inf
    log_xalpha = np.minimum(alpha * ln_x, 0.0)
    one_m_xalpha = np.maximum(-np.expm1(log_xalpha), 1e-300)
    ll = (
        n * (np.log(alpha) + np.log(beta))
        + (alpha - 1.0) * np.sum(ln_x)
        + (beta - 1.0) * np.sum(np.log(one_m_xalpha))
    )
    val = float(-ll)
    return val if np.isfinite(val) else np.inf


def _kum_cdf(vals: np.ndarray, alpha_hat: float, beta_hat: float) -> np.ndarray:
    v_arr = np.asarray(vals, dtype=np.float64)
    out = np.zeros_like(v_arr, dtype=np.float64)
    out[v_arr >= 1.0] = 1.0
    mask = (v_arr > 0.0) & (v_arr < 1.0)
    if np.any(mask):
        lx = np.log(v_arr[mask])
        log_xalpha = np.minimum(alpha_hat * lx, 0.0)
        one_m_xalpha = np.maximum(-np.expm1(log_xalpha), 1e-300)
        out[mask] = 1.0 - np.exp(beta_hat * np.log(one_m_xalpha))
    return out


def fit_kumaraswamy_mle(x: np.ndarray) -> tuple[np.ndarray, float, callable]:
    n = len(x)
    ln_x = np.log(x)
    starts = [
        np.array([1.0, 1.0]),
        np.array([2.0, 2.0]),
        np.array([0.5, 1.5]),
        np.array([3.0, 0.8]),
    ]
    bounds = [(1e-5, None), (1e-5, None)]
    best_res = None
    for p0 in starts:
        res = optimize.minimize(
            _kum_nll, p0, args=(ln_x, n), method="L-BFGS-B", bounds=bounds
        )
        if best_res is None or res.fun < best_res.fun:
            best_res = res

    alpha_hat, beta_hat = best_res.x
    max_ll = -_kum_nll(best_res.x, ln_x, n)
    cdf_fn = lambda vals: _kum_cdf(vals, alpha_hat, beta_hat)
    return best_res.x, max_ll, cdf_fn


def ad_statistic(u_vals: np.ndarray) -> float:
    u_sorted = np.sort(
        np.clip(np.asarray(u_vals, dtype=np.float64), 1e-15, 1.0 - 1e-15)
    )
    n = len(u_sorted)
    idx = np.arange(1, n + 1, dtype=np.float64)
    return float(
        -n
        - (1.0 / n)
        * np.sum((2.0 * idx - 1.0) * (np.log(u_sorted) + np.log(1.0 - u_sorted[::-1])))
    )


def print_model_row(
    name: str,
    params: np.ndarray,
    k: int,
    max_ll: float,
    cdf_fn: callable,
    x: np.ndarray,
) -> None:
    n = len(x)
    aic = -2.0 * max_ll + 2.0 * k
    bic = -2.0 * max_ll + k * np.log(n)
    ks_res = stats.kstest(x, cdf_fn)
    ad_val = ad_statistic(cdf_fn(x))
    print(
        f"{name:14s} | params={np.round(params, 4)} | LL={max_ll:.4f} | "
        f"AIC={aic:.4f} | BIC={float(bic):.4f} | "
        f"KS_D={float(ks_res.statistic):.4f} (p={float(ks_res.pvalue):.4f}) | AD={ad_val:.4f}"
    )


def main() -> None:
    dataset = "datasets/Finance_data.csv"  # <----- MODIFY THE DATASET NAME HERE
    x_raw = np.loadtxt(dataset, skiprows=1)
    x = np.asarray(x_raw, dtype=np.float64)
    x = x[np.isfinite(x)]
    x = x[(x > 0.0) & (x < 1.0)]
    """ x = np.array(               ## susquehanna river data (Modi Gill paper)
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
    if len(x) == 0:
        raise ValueError("No valid data points in (0, 1).")

    starts = [
        np.array([1.0, 1.0, 1.0]),
        np.array([2.0, 0.5, 1.0]),
        np.array([0.8, 2.0, 0.5]),
        np.array([4.0, 0.4, 1.2]),
    ]
    ub3_hat = fit_mle_multistart(x, starts)
    ub3_ll = -nll_sim(ub3_hat, x)

    beta_hat, beta_ll, beta_cdf = fit_beta_mle(x)
    kum_hat, kum_ll, kum_cdf = fit_kumaraswamy_mle(x)

    print(f"Sample size n = {len(x)}")
    print_model_row(
        "UB-III (3p)", ub3_hat, 3, ub3_ll, lambda vals: ub_3_cdf(vals, *ub3_hat), x
    )
    print_model_row("Beta", beta_hat, 2, beta_ll, beta_cdf, x)
    print_model_row("Kumaraswamy", kum_hat, 2, kum_ll, kum_cdf, x)


if __name__ == "__main__":
    main()

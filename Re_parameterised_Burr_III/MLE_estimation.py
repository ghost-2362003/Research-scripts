"""
alpha(>0): Shape parameter
beta(>0): Shape parameter
s(>0): location parameter
"""

import numpy as np
from scipy import optimize, stats
from shape_simulation import ub_3_cdf


def simulate_input_from_quant_func(
    n: int, alpha: float, beta: float, s: float
) -> np.ndarray:
    """Simulate n sample points from the qunatile function"""
    rng = np.random.default_rng(42)
    u = rng.uniform(1e-12, 1 - 1e-12, size=n)
    x = np.exp(-s * ((1 - u) ** (-1 / beta) - 1) ** (-1 / alpha))

    return x


def nll_sim(params: np.ndarray, x: np.ndarray) -> float:
    alpha, beta, s = params
    if alpha < 1e-6 or beta < 1e-6 or s < 1e-6:
        return np.inf

    n = len(x)
    ln = lambda t: np.log(t)
    t = (-ln(x) / s) ** (-alpha)
    ll = (
        n * (ln(alpha) + ln(beta) + alpha * ln(s))
        - np.sum(ln(x))
        - (beta + 1.0) * np.sum(np.log1p(t))
        - (alpha + 1.0) * np.sum(ln(-ln(x)))
    )
    return float(-ll)


def score_equations(params: np.ndarray, x: np.ndarray) -> np.ndarray:
    alpha, beta, s = params
    if alpha < 1e-6 or beta < 1e-6 or s < 1e-6:
        return np.array([np.inf, np.inf, np.inf])

    n = len(x)
    ln = lambda t: np.log(t)
    expo_term = (-ln(x) / s) ** (-alpha)
    frac = expo_term / (expo_term + 1)

    d_alpha = (
        n / alpha
        + n * ln(s)
        - np.sum(ln(-ln(x)))
        + (beta + 1) * np.sum(frac * ln(-ln(x) / s))
    )

    d_beta = n / beta - np.sum(ln(1 + expo_term))

    d_s = n * alpha / s - (alpha * (beta + 1) / s) * np.sum(frac)

    return np.array([d_alpha, d_beta, d_s], dtype=float)


def evaluate_fit(x: np.ndarray, mle: np.ndarray, nll_func) -> dict[str, float]:
    """Compute maximized log-likelihood, AIC, and KS goodness-of-fit metrics."""

    nll = float(nll_func(mle, x))
    max_ll = -nll
    k = len(mle)
    aic = -2 * max_ll + 2.0 * k

    alpha_hat, beta_hat, s_hat = mle
    ks_res = stats.kstest(x, lambda vals: ub_3_cdf(vals, alpha_hat, beta_hat, s_hat))

    return {
        "max_log_likelihood": round(max_ll, 4),
        "nll": round(nll, 4),
        "aic": round(aic, 4),
        "ks_stat_D": round(float(ks_res.statistic), 4),
        "ks_pvalue": round(float(ks_res.pvalue), 4),
    }


def main():
    # Obtain the data
    alpha_true, beta_true, s_true = 3.7, 0.37, 1.06  # True parameter values
    data_sample = simulate_input_from_quant_func(20000, alpha_true, beta_true, s_true)

    parameter_init = np.array([1.0, 1.0, 1.0])
    bounds = [(1e-6, None), (1e-6, None), (1e-6, None)]

    opt_min = optimize.minimize(
        nll_sim, parameter_init, args=(data_sample,), method="L-BFGS-B", bounds=bounds
    )
    opt_root = optimize.root(
        score_equations, opt_min.x, args=(data_sample,), method="hybr"
    )

    mle = opt_root.x if opt_root.success else opt_min.x
    print(f"True (alpha, beta, s): ({alpha_true}, {beta_true}, {s_true})")
    print(f"MLE  (alpha, beta, s): {np.round(mle, 5)}")
    print(
        f"Score norm at MLE:    {np.linalg.norm(score_equations(mle, data_sample)):.5e}"
    )

    # Approximate standard errors via numerical Hessian of NLL
    raw_hess = optimize.approx_fprime(
        mle,
        lambda p: optimize.approx_fprime(p, nll_sim, 1e-4, data_sample),
        1e-4,
    )
    hess = 0.5 * (raw_hess + raw_hess.T)
    cov_hat = np.linalg.pinv(hess)
    diag_cov = np.diag(cov_hat)
    se_hat = np.sqrt(np.clip(diag_cov, 0.0, None))
    print(f"Approx Std. Errors:   {se_hat}")

    # Evaluate the fit of the parameters to the data
    print(evaluate_fit(data_sample, mle, nll_sim))


if __name__ == "__main__":
    main()

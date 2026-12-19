"""
Estimate the Std error and Varience for each parameter estimate
"""

import sys
from pathlib import Path

# Add the parent folder (the one containing 'Re_parameterised_Burr_III') to Python's path
root_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root_dir))

import time
import numpy as np
from MLE_estimation import nll_sim, score_equations
from scipy import optimize


def ub3_exp_rvs(
    n: int, alpha: float, beta: float, s: float, rng: np.random.Generator
) -> np.ndarray:
    """Simulate n draws from UB-III(alpha, beta, s) via inverse CDF in log-space."""
    u = rng.uniform(1e-12, 1.0 - 1e-12, size=n)
    z = -np.log1p(-u) / beta
    ln_w = np.where(z > 50.0, z, np.log(np.expm1(np.minimum(z, 709.0))))
    ln_w_safe = np.maximum(ln_w, -745.0)
    ln_inner = -(1.0 / alpha) * ln_w_safe
    neg_arg = np.clip(-np.exp(np.log(s) + ln_inner), -745.0, 0.0)
    return np.exp(neg_arg)


def fit_ub3_mle(
    x: np.ndarray,
    initial_guesses: list[np.ndarray],
    bounds: list[tuple[float, float]],
) -> np.ndarray:
    """Multi-start L-BFGS-B + score root refinement for UB-III(alpha, beta, s)."""
    best_nll = np.inf
    best_hat = initial_guesses[0].copy()

    for p0 in initial_guesses:
        opt_min = optimize.minimize(
            nll_sim, p0, args=(x,), method="L-BFGS-B", bounds=bounds
        )
        cand = opt_min.x

        # Refine with analytical score equations if interior and finite
        if np.all(np.isfinite(cand)) and np.all(cand > 1e-4):
            opt_root = optimize.root(score_equations, cand, args=(x,), method="hybr")
            if (
                opt_root.success
                and np.all(np.isfinite(opt_root.x))
                and np.all(opt_root.x > 1e-6)
                and np.all(opt_root.x < bounds[0][1])
            ):
                root_nll = nll_sim(opt_root.x, x)
                if np.isfinite(root_nll) and root_nll <= nll_sim(cand, x):
                    cand = opt_root.x

        val = nll_sim(cand, x)
        if np.isfinite(val) and val < best_nll:
            best_nll = val
            best_hat = cand

    return best_hat


def run_mc_variance_se(n_reps: int = 1000, seed: int = 42) -> None:
    rng = np.random.default_rng(seed)
    sample_sizes = [12, 25, 50, 100, 200]
    param_sets = [
        (1.5, 1.2, 1.0),
        (2.5, 0.8, 1.5),
        (3.5, 0.4, 1.0),
    ]

    initial_guesses = [
        np.array([1.0, 1.0, 1.0], dtype=np.float64),
        np.array([2.5, 0.5, 1.2], dtype=np.float64),
        np.array([0.8, 2.0, 0.7], dtype=np.float64),
    ]
    bounds = [(1e-5, 100.0), (1e-5, 100.0), (1e-5, 100.0)]

    header = (
        f"{'n':<5} | "
        f"{'True (alpha, beta, s)':<22} | "
        f"{'alpha [SE]':<14} | "
        f"{'beta [SE]':<18} | "
        f"{'s [SE]':<15}"
    )
    print(header, flush=True)
    print("-" * len(header), flush=True)

    t0 = time.perf_counter()
    for n in sample_sizes:
        for true_params in param_sets:
            estimates = np.empty((n_reps, 3), dtype=np.float64)

            for i in range(n_reps):
                x = ub3_exp_rvs(n, *true_params, rng)
                estimates[i] = fit_ub3_mle(x, initial_guesses, bounds)

            # Sample Standard Error across Monte Carlo replications
            variance = np.var(estimates, axis=0, ddof=1)
            se = np.sqrt(variance)
            est_alpha, est_beta, est_s = estimates.mean(axis=0)

            print(
                f"{n:<5} | {str(true_params):<18} | "
                f"{est_alpha:>8.4f} [{se[0]:.4f}] | "
                f"{est_beta:>8.4f} [{se[1]:.4f}] | "
                f"{est_s:>8.4f} [{se[2]:.4f}]",
                flush=True,
            )

        print("\n")
    elapsed = time.perf_counter() - t0
    print("-" * len(header), flush=True)
    print(
        f"Completed {n_reps} replications per setting in {elapsed:.2f}s",
        flush=True,
    )


if __name__ == "__main__":
    run_mc_variance_se(n_reps=3000)

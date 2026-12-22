"""
Simulate the shape of Density and Distribution function
"""

import numpy as np
import matplotlib.pyplot as plt


def ub_3_pdf(x: np.ndarray, alpha: float, beta: float, s: float):
    x = np.asarray(x, dtype=np.float64)
    output = np.zeros_like(x, dtype=np.float64)

    mask = (x > 0.0) & (
        x < 1.0
    )  # To filter out any data equaling 0 or 1 to avoid unboundedness
    if np.any(mask) and alpha > 0.0 and beta > 0.0 and s > 0.0:
        x_mask = x[mask]
        ln_x = np.log(x_mask)
        ln_term = np.log(-ln_x) - np.log(s)  # ln((-ln x) / s)
        t = -alpha * ln_term  # ln(t) where t = ((-ln x) / s)^(-alpha)
        log1p_t = np.logaddexp(0.0, t)  # ln(1 + t)

    log_pdf = (
        np.log(alpha)
        + np.log(beta)
        - np.log(s)
        - ln_x
        - (alpha + 1.0) * ln_term
        - (beta + 1.0) * log1p_t
    )
    output[mask] = np.exp(np.clip(log_pdf, -745.0, 709.0))

    return output


def ub_3_cdf(x: np.ndarray, alpha: float, beta: float, s: float):
    x = np.asarray(x, dtype=np.float32)
    output = np.zeros_like(x, dtype=np.float64)

    mask = (x > 0.0) & (x < 1.0)
    output[x >= 1.0] = 1.0
    output[x <= 0.0] = 1e-4

    if np.any(mask) and alpha > 0.0 and beta > 0.0 and s > 0.0:
        x_mask = x[mask]
        neg_log = -np.log(x_mask)
        t = -alpha * (np.log(neg_log) - np.log(s))
        log1p_t = np.logaddexp(0.0, t)
        output[mask] = 1.0 - np.exp(-beta * log1p_t)

    return output


def ub3_exp_rvs(
    n: int, alpha: float, beta: float, s: float, rng: np.random.Generator
) -> np.ndarray:
    """Simulate n draws via inverse CDF in log-space."""

    if n <= 0:
        return np.empty(0, dtype=np.float64)
    if alpha <= 0.0 or beta <= 0.0 or s <= 0.0:
        raise ValueError("Parameters alpha, beta, and s must all be positive.")

    u = rng.uniform(1e-12, 1.0 - 1e-12, size=n)
    # z = -ln(1 - u) / beta > 0; w = exp(z) - 1
    z = -np.log1p(-u) / beta
    ln_w = np.where(z > 50.0, z, np.log(np.expm1(np.minimum(z, 709.0))))
    ln_w_safe = np.maximum(ln_w, -745.0)

    # inner = w^(-1/alpha) = exp(-ln_w / alpha)
    ln_inner = -(1.0 / alpha) * ln_w_safe
    # -s * inner = -exp(ln(s) + ln_inner) <= 0
    neg_arg = np.clip(-np.exp(np.log(s) + ln_inner), -745.0, 0.0)
    return np.exp(neg_arg)


def main():
    data = np.linspace(0.001, 0.999, 1000)
    param_sets = [
        (9.3051, 0.0868, 1.1564, r"$\alpha=9.3051$, $\beta=0.0868$, $s=1.1564$"),
        (3.7, 0.37, 1.06, r"$\alpha=3.7$, $\beta=0.37$, s=1.06"),
        (3.7, 1.3, 1.06, r"$\alpha=3.7$, $\beta=0.37$, s=1.06"),
        (0.3, 5.0, 1.4, r"$\alpha=0.3$, $\beta=5$, s=1.4"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(15, 5))

    for alpha, beta, s, label in param_sets:
        axes[0].plot(data, ub_3_pdf(data, alpha, beta, s), label=label)
        axes[1].plot(data, ub_3_cdf(data, alpha, beta, s), label=label)

    """sample = ub3_exp_rvs(20_000, *param_sets[0][:3], np.random.default_rng(42))
    axes[0].hist(
        sample, bins=50, density=True, alpha=0.25, color="gray", label="MC sample (1st)"
    )"""

    axes[0].set_title("PDF f(x)")
    axes[0].set_xlabel("x")
    axes[0].set_ylabel("Density")
    axes[0].set_ylim(0, 6)

    axes[1].set_title("CDF F(x)")
    axes[1].set_xlabel("x")
    axes[1].set_ylabel("F(x)")

    for ax in axes:
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()

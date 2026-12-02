import numpy as np
import matplotlib.pyplot as plt


def ub_3_pdf(x: np.ndarray, alpha: float, beta: float, s: float):
    x = np.asarray(x, dtype=np.float32)
    output = np.zeros_like(x)

    mask = (x > 0.0) & (
        x < 1.0
    )  # To filter out any data equaling 0 or 1 to avoid unboundedness
    x_mask = x[mask]

    const = alpha * beta / s  # Create the different terms of the density func
    neg_log = -np.log(x_mask)
    term = neg_log / s

    output = (
        (const / x_mask)
        * (1 + term ** (-alpha)) ** (-(beta + 1))
        * term ** (-(alpha + 1))
    )

    return output


def ub_3_cdf(x: np.ndarray, alpha: float, beta: float, s: float):
    x = np.asarray(x, dtype=np.float32)
    output = np.zeros_like(x)

    mask = (x > 0.0) & (x < 1.0)
    output[x >= 1.0] = 1.0
    output[x <= 0.0] = 1e-4
    x_mask = x[mask]

    neg_log = -np.log(x_mask)
    term = (neg_log / s) ** (-alpha)
    output = 1 - (1 + term) ** (-beta)

    return output


def ub3_exp_rvs(
    n: int, alpha: float, beta: float, s: float, rng: np.random.Generator
) -> np.ndarray:
    """Simulate n draws via inverse CDF."""
    u = rng.uniform(1e-12, 1.0 - 1e-12, size=n)
    inner = ((1.0 - u) ** (-1.0 / beta) - 1.0) ** (-1.0 / alpha)

    return np.exp(-s * inner)


def main():
    data = np.linspace(0.001, 0.999, 1000)
    param_sets = [
        (6.3, 0.37, 1.06, "alpha=6.3, beta=0.37, s=1.06"),
        (3.7, 0.37, 1.06, "alpha=3.7, beta=0.37, s=1.06"),
        (3.7, 1.3, 1.06, "alpha=3.7, beta=0.37, s=1.06"),
        (0.3, 5.0, 1.4, "alpha=1, beta=2, s=1"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(15, 5))

    for alpha, beta, s, label in param_sets:
        axes[0].plot(data, ub_3_pdf(data, alpha, beta, s), label=label)
        axes[1].plot(data, ub_3_cdf(data, alpha, beta, s), label=label)

    sample = ub3_exp_rvs(20_000, *param_sets[0][:3], np.random.default_rng(42))
    axes[0].hist(
        sample, bins=50, density=True, alpha=0.25, color="gray", label="MC sample (1st)"
    )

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

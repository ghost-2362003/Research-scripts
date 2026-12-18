"""
Simulate the shape of Survival function
"""

import numpy as np
import matplotlib.pyplot as plt


def ub3_survival(x: np.ndarray, alpha: float, beta: float, s: float) -> np.ndarray:
    """Evaluate S(x) = [1 + ((-ln x)/s)^(-alpha)]^(-beta) in log-space."""
    x_arr = np.asarray(x, dtype=np.float64)
    out = np.zeros_like(x_arr, dtype=np.float64)

    if not (alpha > 0.0 and beta > 0.0 and s > 0.0):
        return out

    out[x_arr <= 0.0] = 1.0
    mask = (x_arr > 0.0) & (x_arr < 1.0)
    if np.any(mask):
        xm = x_arr[mask]
        ln_t = np.log(-np.log(xm)) - np.log(s)
        log1p_t = np.logaddexp(0.0, -alpha * ln_t)
        log_s = np.clip(-beta * log1p_t, -745.0, 0.0)
        out[mask] = np.exp(log_s)

    return out


def main() -> None:
    x = np.linspace(1e-3, 1.0 - 1e-3, 1000)
    param_sets = [
        (9.3051, 0.0868, 1.1564, "alpha=9.3051, beta=0.0868, s=1.1564"),
        (3.7, 0.37, 1.06, "alpha=3.7, beta=0.37, s=1.06"),
        (3.7, 1.3, 1.06, "alpha=3.7, beta=0.37, s=1.06"),
        (0.3, 5.0, 1.4, "alpha=0.3, beta=5, s=1.4"),
    ]

    plt.figure(figsize=(8, 5))
    for alpha, beta, s, label in param_sets:
        plt.plot(x, ub3_survival(x, alpha, beta, s), linewidth=2, label=label)

    plt.title("3-Parameter UB-III Survival Function S(x)")
    plt.xlabel("x")
    plt.ylabel("S(x)")
    plt.xlim(0.0, 1.0)
    plt.ylim(0.0, 1.0)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig("ub3_survival_shapes.png", dpi=300)
    plt.show()


if __name__ == "__main__":
    main()

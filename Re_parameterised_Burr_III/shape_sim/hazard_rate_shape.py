"""
Simulate the shape of Hazard Rate function
"""

import numpy as np
import matplotlib.pyplot as plt


def ub3_hazard(x: np.ndarray, alpha: float, beta: float, s: float) -> np.ndarray:
    """Evaluate h(x) = (alpha*beta/(s*x)) * t^(-(alpha+1)) * (1 + t^(-alpha))^(-1)."""
    x_arr = np.asarray(x, dtype=np.float64)
    out = np.full_like(x_arr, np.nan, dtype=np.float64)

    if not (alpha > 0.0 and beta > 0.0 and s > 0.0):
        return out

    mask = (x_arr > 0.0) & (x_arr < 1.0)
    if np.any(mask):
        xm = x_arr[mask]
        ln_x = np.log(xm)
        ln_t = np.log(-ln_x) - np.log(s)
        log1p_t = np.logaddexp(0.0, -alpha * ln_t)

        log_h = (
            np.log(alpha)
            + np.log(beta)
            - np.log(s)
            - ln_x
            - (alpha + 1.0) * ln_t
            - log1p_t
        )
        out[mask] = np.exp(np.clip(log_h, -745.0, 709.0))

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
        plt.plot(x, ub3_hazard(x, alpha, beta, s), linewidth=2, label=label)

    plt.title("3-Parameter UB-III Hazard Rate Function h(x)")
    plt.xlabel("x")
    plt.ylabel("h(x)")
    plt.xlim(0.0, 1.0)
    # plt.yscale("log")
    plt.ylim(0.0, 3.5)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig("ub3_hazard_shapes.png", dpi=300)
    plt.show()


if __name__ == "__main__":
    main()

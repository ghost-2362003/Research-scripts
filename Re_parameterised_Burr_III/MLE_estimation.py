"""
alpha(>0): Shape parameter
beta(>0): Shape parameter
s(>0): location parameter
"""

import numpy as np
from scipy import optimize


def simulate_input_from_quant_func(
    n: int, alpha: float, beta: float, s: float
) -> np.ndarray:
    """Simulate n sample points from the"""

    u = np.random.Generator(1e-12, 1 - 1e-12, size=n)
    x = np.exp(-s((1 - u) ** (-1 / beta) - 1) ** (-1 / alpha))

    return x


def nll_sim(x: np.ndarray, alpha: float, beta: float, s: float) -> float:

    n = len(x)
    ln = lambda t: np.log(t)
    t = (-ln(x) / s) ** (-alpha)
    ll = (
        n * (ln(alpha) + ln(beta) + alpha * ln(s))
        - np.sum(ln(x))
        - (beta + 1.0) * np.sum(1 + t)
        - (alpha + 1.0) * np.sum(ln(-ln(x)))
    )
    return float(-ll)

import sys
from pathlib import Path

import numpy as np
from scipy.optimize import check_grad

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "distributions"))
from model import evaluate, simulate
from revised_forecasts import holm
from revised_model import RESTRICTIONS, fit, tying

SHORT = {
    "free": [-3, 0.5, 0.2, -0.3, 0.05, 0.9, 0.97, 0.06, -0.2, 2.5, 0.9, 0.2, 1.8],
    "mean": [-3, 0.5, 0.2, -0.3, 0.05, 0.9, 0.97, 0.06, 2.5, 0.9, 0.2, 1.8],
    "level": [-3, 0.5, 0.2, -0.3, 0.05, 0.9, 0.97, 0.06, 2.5, 1.8],
}


def data(n=400):
    x = np.column_stack([np.ones(n), np.random.default_rng(3).normal(size=n)])
    matrix, _ = tying(2, True, "level")
    y, _ = simulate(x, matrix @ np.array(SHORT["level"]), True, 5)
    return y, x


def test_restrictions_and_gradients():
    y, x = data()
    for restriction in RESTRICTIONS:
        matrix, _ = tying(2, True, restriction)
        short = np.array(SHORT[restriction], float)
        full = matrix @ short
        if restriction != "free":
            assert full[4] == full[8]
        if restriction == "level":
            assert full[6] == full[10] and full[7] == full[11]
        error = check_grad(
            lambda p: evaluate(y, x, matrix @ p, True)[0],
            lambda p: matrix.T @ evaluate(y, x, matrix @ p, True)[1],
            short,
        )
        assert error < 1e-3


def test_variance_gap_is_constant_in_the_revised_model():
    y, x = data()
    matrix, _ = tying(2, True, "level")
    path = evaluate(y, x, matrix @ np.array(SHORT["level"]), True, keep=True)[2]
    gap = path[:, 3] - path[:, 2]
    v, b = np.exp([0.9, 2.5]), 0.97 * (1 - 0.06)
    assert np.isclose(gap[-1], (v[1] - v[0]) * 0.03 / (1 - b), rtol=1e-6)


def test_single_state_matches_garch():
    from arch.univariate import ConstantMean, GARCH, StudentsT

    y, x = data(1500)
    best = fit(y, x[:, :1], True, "single", 1, 4)[0]
    model = ConstantMean(y, volatility=GARCH(p=1, q=1), distribution=StudentsT())
    reference = model.fit(disp="off").loglikelihood
    assert abs(best["llf"] - reference) < 0.5


def test_holm():
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])

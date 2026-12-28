"""Restricted MS-GARCH models, estimated from many random starts."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import logit

from fit_ms_garch import KKT_TOL, check_path, projected_gradient
from model import TERMS, canonical, evaluate, limits, names

OPTIONS = dict(maxiter=2000, ftol=1e-13, gtol=1e-7, maxls=40, maxcor=15)
RESTRICTIONS = ("free", "mean", "level")
SCREEN = {**OPTIONS, "ftol": 1e-9, "gtol": 1e-5, "maxiter": 300}
NEAR_BEST = 0.1
BOUND_MARGIN = 1e-4


def tying(k, student, restriction):
    """Matrix A with full = A @ short."""
    size = 2 * k + 8 + student
    low, high = 2 * k, 2 * k + 4
    offsets = {
        "free": (),
        "mean": (0,),
        "level": (0, 2, 3),
        "single": (0, 1, 2, 3),
    }[restriction]
    tied = {high + i: low + i for i in offsets}
    unused = range(low) if restriction == "single" else ()
    kept = [i for i in range(size) if i not in tied and i not in unused]
    matrix = np.zeros((size, len(kept)))
    for column, index in enumerate(kept):
        matrix[index, column] = 1
    for index, source in tied.items():
        matrix[index, kept.index(source)] = 1
    return matrix, kept


def random_start(rng, y, k, student):
    """Cover brief spikes as well as regimes that last for years."""
    v = np.var(y)
    transition = np.zeros((2, k))
    leave_low, leave_high = np.exp(rng.uniform(np.log(5e-4), np.log(0.6), 2))
    transition[:, 0] = logit([leave_low, 1 - leave_high])
    if k > 1:
        transition[:, 1:] = rng.normal(0, 0.5, (2, k - 1))
    states = [
        [
            np.mean(y) + rng.normal(0, 0.15),
            np.log(v * level),
            1 - np.exp(rng.uniform(np.log(0.003), np.log(0.6))),
            rng.uniform(0.02, 0.5),
        ]
        for level in (np.exp(rng.uniform(-3, 0)), np.exp(rng.uniform(0, 3)))
    ]
    tail = [np.log(np.exp(rng.uniform(np.log(1.5), np.log(25))))] if student else []
    return np.r_[transition.ravel(), np.ravel(states), tail]


def fit(y, x, student, restriction, seed, starts, warm=(), finalists=None):
    """Optimize from every start."""
    k = x.shape[1]
    matrix, kept = tying(k, student, restriction)
    bound = limits(k, student)[kept]
    rng = np.random.default_rng(seed)

    def objective(short):
        ll, grad, _ = evaluate(y, x, matrix @ short, student)
        return -ll / len(y), -(matrix.T @ grad) / len(y)

    firsts = [np.asarray(w) for w in warm]
    firsts += [random_start(rng, y, k, student) for _ in range(starts)]
    firsts = [
        np.clip(first[kept], bound[:, 0] + 1e-6, bound[:, 1] - 1e-6)
        for first in firsts
    ]

    def optimize(short, options):
        return minimize(
            objective,
            short,
            jac=True,
            method="L-BFGS-B",
            bounds=bound,
            options=options,
        )

    if finalists:
        quick = sorted((optimize(f, SCREEN) for f in firsts), key=lambda r: r.fun)
        firsts, level = [], -np.inf
        for result in quick:
            if len(y) * (result.fun - level) > 0.02 and len(firsts) < finalists:
                firsts.append(result.x)
                level = result.fun
    records = []
    for short in firsts:
        for _ in range(3):
            result = optimize(short, OPTIONS)
            gain = objective(short)[0] - result.fun
            short = result.x
            if gain < 1e-10:
                break
        full = canonical(matrix @ short, k)
        ll, grad, path = evaluate(y, x, full, student, keep=True)
        gradient = projected_gradient(full[kept], -(matrix.T @ grad) / len(y), bound)
        records.append(
            dict(
                llf=float(ll),
                gradient=float(gradient),
                valid=bool(
                    np.isfinite(ll) and check_path(path) and gradient <= KKT_TOL
                ),
                high_share=float(path[:, 1].mean()),
                theta=full.tolist(),
            )
        )
    return sorted(records, key=lambda r: -r["llf"])


def observed_information(y, x, theta, student):
    """Minus the derivative of the exact gradient, by central differences."""
    columns = []
    for i, step in enumerate(2e-5 * np.maximum(np.abs(theta), 1.0)):
        shift = np.zeros(len(theta))
        shift[i] = step
        up = evaluate(y, x, theta + shift, student)[1]
        down = evaluate(y, x, theta - shift, student)[1]
        columns.append((down - up) / (2 * step))
    matrix = np.array(columns)
    return (matrix + matrix.T) / 2


def assess(y, x, spec, student, restriction, records):
    """Describe the best optimum and how well the data pin it down."""
    k = x.shape[1]
    matrix, kept = tying(k, student, restriction)
    label = np.array(names(k, TERMS[spec], student))[kept]
    bound = limits(k, student)[kept]
    valid = [r for r in records if r["valid"]]
    if not valid:
        return dict(status="no valid optimum", starts=len(records)), [], None
    best = valid[0]
    theta = np.array(best["theta"])
    short = theta[kept]
    ll, _, path = evaluate(y, x, theta, student, keep=True)
    active = np.minimum(short - bound[:, 0], bound[:, 1] - short) <= BOUND_MARGIN
    near = [r for r in valid if r["llf"] >= best["llf"] - NEAR_BEST]
    row = dict(
        status="ok",
        n=len(y),
        parameters=len(kept),
        llf=ll,
        aic=2 * len(kept) - 2 * ll,
        bic=np.log(len(y)) * len(kept) - 2 * ll,
        starts=len(records),
        valid_starts=len(valid),
        starts_at_best=len(near),
        high_share_range_at_best=np.ptp([r["high_share"] for r in near]),
        at_bound=" ".join(label[active]),
        smallest_scaled_eigenvalue=np.nan,
    )
    errors = np.full(len(kept), np.nan)
    if not active.any():
        hessian = matrix.T @ observed_information(y, x, theta, student) @ matrix
        diagonal = np.diag(hessian)
        if (diagonal > 0).all():
            scale = 1 / np.sqrt(diagonal)
            eigen = np.linalg.eigvalsh(hessian * np.outer(scale, scale))
            row["smallest_scaled_eigenvalue"] = eigen[0]
            if eigen[0] > 1e-6:
                errors = np.sqrt(np.diag(np.linalg.inv(hessian)))
    low, high = theta[2 * k : 2 * k + 4], theta[2 * k + 4 : 2 * k + 8]
    enter, stay = path[1:, 5].mean(), path[1:, 6].mean()
    row.update(
        low_mean=low[0],
        high_mean=high[0],
        low_sd=np.exp(low[1] / 2),
        high_sd=np.exp(high[1] / 2),
        low_persistence=low[2],
        high_persistence=high[2],
        low_arch=low[2] * low[3],
        high_arch=high[2] * high[3],
        mean_entry=enter,
        mean_stay=stay,
        high_duration=1 / max(1 - stay, 1e-12),
        high_share=path[:, 1].mean(),
        paths_cross=(path[:, 2] > path[:, 3]).mean(),
        df=2 + np.exp(theta[-1]) if student else np.inf,
    )
    table = [
        dict(parameter=n, estimate=e, standard_error=s)
        for n, e, s in zip(label, short, errors)
    ]
    return row, table, theta

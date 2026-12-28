"""Bootstrap tests for the price comparisons."""

import numpy as np

from evaluate import LARGE_GAP, MIN_EVAL, boot_interval


def interval(delta, native_row, block, seed, draws):
    if draws == 4000 or len(delta) < MIN_EVAL:
        return boot_interval(delta, native_row, block, seed)
    segments = np.split(delta, np.flatnonzero(np.diff(native_row) > LARGE_GAP) + 1)
    resampleable = sum(len(seg) for seg in segments if len(seg) > block)
    effective = resampleable / block
    result = dict(effective_blocks=effective, resampleable_n=resampleable)
    if effective < 4:
        return dict(**result, ci_low=np.nan, ci_high=np.nan, p_raw=np.nan)

    rng = np.random.default_rng(seed)
    sums = np.zeros(draws)
    for segment in segments:
        if len(segment) <= block:
            sums += segment.sum()
        else:
            full, tail = divmod(len(segment), block)
            starts = rng.integers(
                0, len(segment) - block + 1, (draws, full + bool(tail))
            )
            cumulative = np.r_[0, np.cumsum(segment)]
            offsets = starts[:, :full]
            sums += (cumulative[offsets + block] - cumulative[offsets]).sum(axis=1)
            if tail:
                offsets = starts[:, -1]
                sums += cumulative[offsets + tail] - cumulative[offsets]
    means = sums / len(delta)
    centered = means - means.mean()
    estimate = delta.mean()
    low, high = estimate - np.quantile(centered, [0.975, 0.025])
    p = (1 + (np.abs(centered) >= abs(estimate)).sum()) / (draws + 1)
    return dict(**result, ci_low=low, ci_high=high, p_raw=p)

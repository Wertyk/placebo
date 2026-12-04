"""A participation-ratio estimate of the effective trial count."""

import numpy as np
from numpy.typing import ArrayLike

from placebo.domain.stats._arrays import centered_pnl, finite_pnl


def effective_trial_count(pnl: ArrayLike) -> float:
    """Estimate N_eff from finite PnL (rows are periods, columns are trials).

    Constant columns carry no correlation information. A nonempty set with
    at most one varying column has an effective count of one.
    """
    values = finite_pnl(pnl, ndim=2)
    if not values.size:
        raise ValueError("pnl must be a finite, nonempty periods-by-trials matrix")

    varying = values[:, np.any(values != values[0], axis=0)]
    n_varying = varying.shape[1]
    if n_varying <= 1 or np.all(varying == varying[:, :1]):
        return 1.0

    centered = np.column_stack([centered_pnl(column)[0] for column in varying.T])
    unit_columns = centered / np.linalg.norm(centered, axis=0)
    correlation = unit_columns.T @ unit_columns

    # Participation ratio (Wang et al., 2025, Eq. (5)), applied to the correlation spectrum.
    eigenvalues = np.linalg.eigvalsh(correlation).clip(min=0.0)
    participation_ratio = float(eigenvalues.sum() ** 2 / np.sum(eigenvalues**2))
    return min(max(participation_ratio, 1.0), float(n_varying))

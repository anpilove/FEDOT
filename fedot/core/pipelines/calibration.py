"""Post-hoc probability calibration for the OOF archive ensemble.

This module implements a cheap, fit-free-of-extra-CV temperature scaling
(Guo et al., 2017) that operates directly on the out-of-fold (OOF) probability
matrices already produced by :func:`fedot.core.composer.oof_ensemble.build_oof_greedy_ensemble`.

The calibration is a single scalar temperature ``T > 0`` applied in log-space::

    p_cal = softmax(log(p) / T)

which is exactly ``p ** (1 / T)`` renormalised row-wise.  ``T > 1`` softens
over-confident probabilities towards the uniform distribution while ``T < 1``
sharpens under-confident ones.  Because dividing logits by a positive constant
preserves their ordering, the arg-max (i.e. the predicted label) is unchanged --
only the probability quality (log-loss / calibration) is affected.

Design guarantees:
    * zero extra cross-validation fits -- reuses the OOF matrices already computed;
    * strict identity fallback (``T = 1.0``) whenever calibration does not strictly
      improve the OOF log-loss;
    * always returns valid ``[0, 1]`` row-sum-``1.0`` probabilities;
    * narrow typed exception handling (no silent broad swallowing).
"""

import warnings
from typing import Optional, Tuple

import numpy as np

try:  # scipy is a hard dependency of FEDOT, but keep the import defensive
    from scipy.optimize import minimize_scalar
except (ImportError, ModuleNotFoundError):  # pragma: no cover - defensive
    minimize_scalar = None

_PROB_EPS = 1e-12
_DEFAULT_BOUNDS = (0.05, 20.0)


def _normalise_rows(probs: np.ndarray) -> np.ndarray:
    """Clip to a safe range and renormalise every row to sum to one."""
    probs = np.clip(np.asarray(probs, dtype=float), _PROB_EPS, 1.0)
    row_sums = probs.sum(axis=1, keepdims=True)
    row_sums[row_sums <= 0.0] = 1.0
    return probs / row_sums


def apply_temperature(probs: np.ndarray, temperature: float) -> np.ndarray:
    """Apply scalar temperature scaling to a probability matrix.

    Args:
        probs: array of shape ``(n_samples, n_classes)`` with rows summing to one.
        temperature: positive scalar ``T``.  ``T == 1`` is the identity.

    Returns:
        Calibrated probabilities with the same shape, valid in ``[0, 1]`` and
        row-summing to ``1.0``.
    """
    probs = _normalise_rows(probs)
    if temperature is None:
        return probs
    try:
        temperature = float(temperature)
    except (TypeError, ValueError):
        return probs
    if not np.isfinite(temperature) or temperature <= 0.0 or abs(temperature - 1.0) < 1e-12:
        return probs

    logits = np.log(probs) / temperature
    logits -= logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits)
    denom = exp_logits.sum(axis=1, keepdims=True)
    denom[denom <= 0.0] = 1.0
    return exp_logits / denom


def fit_temperature_scaling(oof_probs: np.ndarray, y_int: np.ndarray,
                            bounds: Tuple[float, float] = _DEFAULT_BOUNDS
                            ) -> Tuple[float, float]:
    """Fit a single scalar temperature on OOF probabilities.

    Args:
        oof_probs: ``(n_samples, n_classes)`` OOF probability matrix.
        y_int: integer-encoded ground-truth labels, shape ``(n_samples,)``.
        bounds: search interval for the temperature.

    Returns:
        ``(temperature, oof_log_loss)``.  ``temperature`` is ``1.0`` (identity)
        whenever calibration does not strictly improve the OOF log-loss or when
        the optimiser fails.
    """
    from sklearn.metrics import log_loss

    probs = _normalise_rows(oof_probs)
    y_int = np.asarray(y_int).ravel()
    n_classes = probs.shape[1]
    labels = list(range(n_classes))
    base_loss = float(log_loss(y_int, probs, labels=labels))

    if minimize_scalar is None:
        warnings.warn('scipy.optimize unavailable; skipping OOF temperature scaling')
        return 1.0, base_loss

    def _objective(temperature: float) -> float:
        return float(log_loss(y_int, apply_temperature(probs, temperature), labels=labels))

    try:
        result = minimize_scalar(_objective, bounds=bounds, method='bounded',
                                 options={'xatol': 1e-3})
    except (ValueError, TypeError, RuntimeError) as ex:
        warnings.warn(f'OOF temperature optimisation failed ({ex}); using identity')
        return 1.0, base_loss

    if not getattr(result, 'success', False) or not np.isfinite(result.x):
        return 1.0, base_loss

    best_temperature = float(result.x)
    best_loss = float(result.fun)
    if not np.isfinite(best_loss) or best_loss >= base_loss - 1e-9:
        return 1.0, base_loss
    return best_temperature, best_loss


def calibrate_oof_probabilities(oof_probs: np.ndarray, y_int: np.ndarray,
                                bounds: Tuple[float, float] = _DEFAULT_BOUNDS
                                ) -> Tuple[np.ndarray, Optional[float]]:
    """Convenience wrapper returning calibrated OOF probs and the fitted temperature.

    Returns ``(calibrated_probs, temperature)`` where ``temperature`` is ``None``
    when the identity (no calibration) was retained.
    """
    temperature, _ = fit_temperature_scaling(oof_probs, y_int, bounds=bounds)
    if abs(temperature - 1.0) < 1e-12:
        return _normalise_rows(oof_probs), None
    return apply_temperature(oof_probs, temperature), temperature

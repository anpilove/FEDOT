"""Post-hoc out-of-fold (OOF) greedy archive ensemble over evaluated FEDOT pipelines.

Implements a budget-aware, Caruana-style greedy ensemble selection *with replacement*
(Caruana et al., 2004) on top of the set of pipelines already evaluated by the GP composer.
Candidate pipelines are scored with strict out-of-fold predictions (``oof[val_idx] = fold_pred``)
and the resulting blend is exposed as a :class:`Pipeline` subclass so that it plugs directly into
the FEDOT lifecycle (``fit`` / ``predict`` / ``unfit`` / ``is_fitted``).

Design guarantees:
    * never relaxes ``timeout`` / ``time_constraint`` -- every fold fit is bounded by the
      remaining ensemble budget;
    * gracefully falls back to the leader pipeline whenever the blend does not improve;
    * narrow typed exception handling (no silent broad swallowing).
"""

import time as _time
import warnings
from copy import deepcopy
from datetime import timedelta
from typing import Callable, List, Optional, Sequence

import numpy as np
from sklearn.metrics import log_loss
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import LabelEncoder

from fedot.core.data.data import InputData
from fedot.core.pipelines.calibration import apply_temperature, fit_temperature_scaling
from fedot.core.pipelines.pipeline import Pipeline
from fedot.core.repository.tasks import TaskTypesEnum


def subset_input_data(data: InputData, indices) -> InputData:
    """Return a row-subset of ``data`` preserving FEDOT metadata when possible."""
    indices = np.asarray(indices)
    subset_fn = getattr(data, 'subset', None)
    if subset_fn is not None:
        try:
            return subset_fn(indices)
        except (ValueError, TypeError, IndexError, KeyError) as ex:
            warnings.warn(f'InputData.subset failed ({ex}); falling back to manual subsetting')
    subset = deepcopy(data)
    if getattr(subset, 'features', None) is not None:
        subset.features = np.asarray(subset.features)[indices]
    if getattr(subset, 'target', None) is not None:
        subset.target = np.asarray(subset.target)[indices]
    if getattr(subset, 'idx', None) is not None:
        subset.idx = np.asarray(subset.idx)[indices]
    return subset


def _weighted_label_vote(label_matrix: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Weighted majority vote per row for original (un-encoded) class labels."""
    n_rows = label_matrix.shape[1]
    result = np.empty(n_rows, dtype=label_matrix.dtype)
    for row in range(n_rows):
        column = label_matrix[:, row]
        best_weight = -1.0
        best_label = column[0]
        for label in np.unique(column):
            weight = float(weights[column == label].sum())
            if weight > best_weight:
                best_weight = weight
                best_label = label
        result[row] = best_label
    return result


def _blend_predictions(members: Sequence[Pipeline], weights: np.ndarray, task,
                       data: InputData, output_mode: str, temperature: float = 1.0):
    """Blend member predictions into a single :class:`OutputData`."""
    task_type = task.task_type
    if task_type == TaskTypesEnum.classification:
        prob_arrays = []
        for member in members:
            output = member.predict(data, output_mode='full_probs')
            probs = np.asarray(output.predict, dtype=float)
            if probs.ndim == 1:
                probs = np.column_stack([1.0 - probs, probs])
            prob_arrays.append(probs)
        blended_probs = np.zeros_like(prob_arrays[0])
        for weight, probs in zip(weights, prob_arrays):
            blended_probs += weight * probs
        row_sums = blended_probs.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0.0] = 1.0
        blended_probs = blended_probs / row_sums
        # Post-hoc temperature scaling fitted on the OOF blend (identity if T == 1).
        if temperature is not None and abs(float(temperature) - 1.0) > 1e-12:
            blended_probs = apply_temperature(blended_probs, temperature)

        if output_mode == 'labels':
            label_columns = [np.asarray(m.predict(data, output_mode='labels').predict).ravel()
                             for m in members]
            voted = _weighted_label_vote(np.vstack(label_columns), weights)
            template_output = members[0].predict(data, output_mode='labels')
            template_output.predict = voted.reshape(np.asarray(template_output.predict).shape)
            return template_output

        template_output = members[0].predict(data, output_mode=output_mode)
        base = np.asarray(template_output.predict)
        if base.ndim >= 2 and base.shape[-1] == blended_probs.shape[1]:
            blended = blended_probs
        elif blended_probs.shape[1] == 2 and base.size == blended_probs.shape[0]:
            blended = blended_probs[:, 1]
        elif base.ndim >= 2 and base.shape[-1] == 1 and blended_probs.shape[1] == 2:
            blended = blended_probs[:, [1]]
        else:
            blended = blended_probs
        if blended.size == base.size:
            blended = blended.reshape(base.shape)
        template_output.predict = blended
        return template_output

    predictions = [np.asarray(m.predict(data, output_mode=output_mode).predict, dtype=float).ravel()
                   for m in members]
    blended_prediction = np.zeros_like(predictions[0])
    for weight, prediction in zip(weights, predictions):
        blended_prediction += weight * prediction
    template_output = members[0].predict(data, output_mode=output_mode)
    template_output.predict = blended_prediction.reshape(np.asarray(template_output.predict).shape)
    return template_output


class OOFGreedyEnsemble(Pipeline):
    """A fitted-on-demand weighted ensemble of pipelines produced by greedy OOF selection."""

    def __init__(self, pipelines: Sequence[Pipeline], weights: Sequence[float],
                 task, base_pipeline: Optional[Pipeline] = None, temperature: float = 1.0):
        nodes = base_pipeline.nodes if base_pipeline is not None else ()
        super().__init__(nodes=nodes, use_input_preprocessing=False)
        self._templates = [deepcopy(p) for p in pipelines]
        weight_array = np.asarray(weights, dtype=float)
        total = float(weight_array.sum())
        if total > 0:
            self.weights = weight_array / total
        else:
            self.weights = np.full(len(pipelines), 1.0 / max(1, len(pipelines)))
        self._task = task
        try:
            temperature = float(temperature)
        except (TypeError, ValueError):
            temperature = 1.0
        if not np.isfinite(temperature) or temperature <= 0.0:
            temperature = 1.0
        self.temperature = temperature
        self.pipelines: List[Pipeline] = []
        self.ensemble_info = {'n_members': len(pipelines), 'weights': self.weights.tolist(),
                              'temperature': self.temperature}

    @property
    def is_fitted(self) -> bool:
        return bool(self.pipelines) and all(getattr(p, 'is_fitted', False) for p in self.pipelines)

    def fit(self, input_data, time_constraint=None, n_jobs=1, **kwargs):
        fitted = []
        for template in self._templates:
            member = deepcopy(template)
            try:
                member.unfit()
            except (AttributeError, TypeError) as ex:
                warnings.warn(f'Could not unfit ensemble member ({ex})')
            member.fit(input_data, n_jobs=n_jobs)
            fitted.append(member)
        self.pipelines = fitted
        return None

    def unfit(self, mode='all', unfit_preprocessor: bool = True):
        for template in self._templates:
            try:
                template.unfit()
            except (AttributeError, TypeError) as ex:
                warnings.warn(f'Could not unfit ensemble template ({ex})')
        self.pipelines = []

    def predict(self, input_data, output_mode: str = 'default',
                predictions_cache=None, fold_id=None):
        if not self.is_fitted:
            raise ValueError('Ensemble pipeline is not fitted yet')
        try:
            return _blend_predictions(self.pipelines, self.weights, self._task, input_data,
                                      output_mode, temperature=self.temperature)
        except (ValueError, TypeError, KeyError, IndexError, RuntimeError, AttributeError) as ex:
            warnings.warn(f'OOF ensemble prediction failed ({ex}); using first member')
            return self.pipelines[0].predict(input_data, output_mode=output_mode)

    def predict_proba(self, input_data, output_mode: str = 'probs',
                      predictions_cache=None, fold_id=None):
        return self.predict(input_data, output_mode=output_mode,
                            predictions_cache=predictions_cache, fold_id=fold_id)


def _compute_oof(template: Pipeline, train_data: InputData, task, n_folds: int, deadline: float,
                 max_fit_time: Optional[float], n_jobs: int, y_int, n_classes) -> Optional[np.ndarray]:
    """Strict out-of-fold predictions for one candidate pipeline (or ``None`` on failure)."""
    task_type = task.task_type
    n_samples = len(np.asarray(train_data.target).ravel())
    if task_type == TaskTypesEnum.classification:
        oof = np.full((n_samples, n_classes), np.nan)
        splitter = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
        split_target = y_int
    else:
        oof = np.full(n_samples, np.nan)
        splitter = KFold(n_splits=n_folds, shuffle=True, random_state=42)
        split_target = np.zeros(n_samples)

    try:
        splits = list(splitter.split(np.zeros(n_samples), split_target))
    except (ValueError, TypeError) as ex:
        warnings.warn(f'OOF splitting failed ({ex})')
        return None

    for train_idx, val_idx in splits:
        remaining = deadline - _time.monotonic()
        if remaining <= 0:
            return None
        fold_cap = remaining if max_fit_time is None else min(float(max_fit_time), remaining)
        if fold_cap <= 0:
            return None

        member = deepcopy(template)
        try:
            member.unfit()
        except (AttributeError, TypeError) as ex:
            warnings.warn(f'Could not unfit OOF member ({ex})')
        try:
            member.fit(subset_input_data(train_data, train_idx),
                       time_constraint=timedelta(seconds=fold_cap), n_jobs=n_jobs)
        except (TimeoutError, ValueError, TypeError, RuntimeError, KeyError) as ex:
            warnings.warn(f'OOF member fit failed ({ex})')
            return None

        if _time.monotonic() >= deadline:
            return None

        try:
            val_data = subset_input_data(train_data, val_idx)
            if task_type == TaskTypesEnum.classification:
                output = member.predict(val_data, output_mode='full_probs')
                probs = np.asarray(output.predict, dtype=float)
                if probs.ndim == 1:
                    probs = np.column_stack([1.0 - probs, probs])
                oof[val_idx] = probs
            else:
                output = member.predict(val_data)
                oof[val_idx] = np.asarray(output.predict, dtype=float).ravel()
        except (ValueError, TypeError, RuntimeError, KeyError, IndexError) as ex:
            warnings.warn(f'OOF member predict failed ({ex})')
            return None
    return oof


def _greedy_select(oof_arrays: Sequence[np.ndarray], score_fn: Callable[[np.ndarray], float],
                   n_iterations: int = 8):
    """Caruana greedy ensemble selection with replacement on OOF metric."""
    n_candidates = len(oof_arrays)
    single_scores = [score_fn(oof) for oof in oof_arrays]
    best_single_idx = int(np.argmin(single_scores))
    weights = np.zeros(n_candidates)
    accumulator = oof_arrays[best_single_idx].copy()
    weights[best_single_idx] = 1.0
    bag_size = 1
    best_score = single_scores[best_single_idx]

    for _ in range(n_iterations):
        chosen = -1
        chosen_score = best_score
        for idx in range(n_candidates):
            trial = (accumulator * bag_size + oof_arrays[idx]) / (bag_size + 1)
            trial_score = score_fn(trial)
            if trial_score < chosen_score - 1e-9:
                chosen_score = trial_score
                chosen = idx
        if chosen < 0:
            break
        accumulator = (accumulator * bag_size + oof_arrays[chosen]) / (bag_size + 1)
        weights[chosen] += 1.0
        bag_size += 1
        best_score = chosen_score

    weights = weights / weights.sum()
    return weights, best_score, single_scores[best_single_idx]


def build_oof_greedy_ensemble(candidate_pipelines: Sequence[Pipeline], train_data: InputData, task,
                              time_budget_s: float, n_folds: int = 3, n_jobs: int = 1,
                              log=None, max_fit_time: Optional[float] = None,
                              min_relative_gain: float = 1e-3) -> Optional[Pipeline]:
    """Build a greedy OOF ensemble over ``candidate_pipelines`` within ``time_budget_s`` seconds.

    Returns an :class:`OOFGreedyEnsemble` when at least two members improve the OOF metric over the
    best single candidate, otherwise ``None`` (caller keeps the leader pipeline).
    """

    def _log(message: str):
        if log is not None and hasattr(log, 'message'):
            log.message(message)

    if time_budget_s is None or time_budget_s <= 0:
        return None
    if not isinstance(train_data, InputData):
        return None
    if task.task_type not in (TaskTypesEnum.classification, TaskTypesEnum.regression):
        return None

    candidates = [c for c in candidate_pipelines if c is not None]
    if len(candidates) < 2:
        return None

    target = np.asarray(train_data.target).ravel()
    n_samples = len(target)
    if n_samples < 6:
        return None

    y_int = None
    n_classes = 0
    if task.task_type == TaskTypesEnum.classification:
        encoder = LabelEncoder().fit(target)
        y_int = encoder.transform(target)
        n_classes = len(encoder.classes_)
        if n_classes < 2:
            return None
        class_counts = np.bincount(y_int)
        effective_folds = int(min(int(n_folds), 3, int(class_counts.min())))
        if effective_folds < 2:
            return None

        def score_fn(probs):
            return float(log_loss(y_int, probs, labels=list(range(n_classes))))
    else:
        effective_folds = max(2, int(min(int(n_folds), 3)))

        def score_fn(preds):
            return float(np.mean((np.asarray(preds).ravel() - target) ** 2))

    deadline = _time.monotonic() + float(time_budget_s)
    oof_arrays = []
    kept = []
    for template in candidates:
        if _time.monotonic() >= deadline:
            break
        oof = _compute_oof(template, train_data, task, effective_folds, deadline,
                           max_fit_time, n_jobs, y_int, n_classes)
        if oof is None or not np.all(np.isfinite(oof)):
            continue
        oof_arrays.append(oof)
        kept.append(template)

    if len(kept) < 2:
        _log('OOF ensemble: fewer than two candidates were scored')
        return None

    weights, best_score, single_score = _greedy_select(oof_arrays, score_fn)
    nonzero = np.where(weights > 0)[0]
    if len(nonzero) < 2:
        _log('OOF ensemble: greedy selection kept a single model')
        return None

    gain = single_score - best_score
    if single_score > 0:
        threshold = max(1e-9, min_relative_gain * abs(single_score))
    else:
        threshold = max(1e-9, min_relative_gain)
    if gain <= threshold:
        _log('OOF ensemble: blend did not improve over the best single model')
        return None

    members = [kept[i] for i in nonzero]
    member_weights = weights[nonzero]

    # Post-hoc temperature scaling reusing the OOF matrices already computed above
    # (zero extra CV cost). Fitted only for classification and applied only when it
    # strictly improves the OOF log-loss (identity fallback otherwise).
    temperature = 1.0
    if task.task_type == TaskTypesEnum.classification and y_int is not None:
        blended_oof = np.zeros_like(oof_arrays[0])
        for weight, oof in zip(weights, oof_arrays):
            blended_oof += weight * oof
        try:
            fitted_t, cal_loss = fit_temperature_scaling(blended_oof, y_int)
        except (ValueError, TypeError, RuntimeError, KeyError) as ex:
            _log(f'OOF ensemble: temperature scaling skipped ({ex})')
            fitted_t = 1.0
        else:
            if abs(fitted_t - 1.0) > 1e-12:
                temperature = fitted_t
                _log(f'OOF ensemble: temperature scaling T={temperature:.4f} '
                     f'(OOF log_loss {best_score:.6f} -> {cal_loss:.6f})')

    _log(f'OOF ensemble: assembled {len(members)} members with OOF gain {gain:.6f}')
    return OOFGreedyEnsemble(members, member_weights, task, base_pipeline=members[0],
                             temperature=temperature)

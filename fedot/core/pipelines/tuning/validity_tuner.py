from typing import Any, Dict, Optional

from golem.core.optimisers.graph import OptGraph
from golem.core.tuning.hyperopt_tuner import get_node_parameters_for_hyperopt
from golem.core.tuning.simultaneous import SimultaneousTuner


class ValidityAwareSimultaneousTuner(SimultaneousTuner):
    """Simultaneous hyperparameter tuner with a repaired warm-start and a
    validity-aware sampling layer.

    Two independent mechanisms are implemented on top of the stock
    :class:`~golem.core.tuning.simultaneous.SimultaneousTuner` (``golem/`` is
    treated as read-only, so this is a ``fedot``-side subclass):

    1. **Warm-start repair.** The stock
       ``SimultaneousTuner._get_parameters_for_tune`` contains a no-op
       ``initial_parameters.update(initial_parameters)`` bug which keeps
       ``initial_parameters`` permanently empty. As a consequence:

       * the hyperopt ``Trials`` object is never seeded with the parameters of
         the composed pipeline (no warm-start prior), and
       * the whole "search near initial parameters" phase
         (:meth:`HyperoptTuner._search_near_initial_parameters`) is silently
         skipped because ``try_initial_parameters`` is falsy.

       We accumulate the *actual* per-node initial parameters
       (``initial_parameters.update(initial_node_params)``) so that the tuner
       starts Bayesian optimization from a meaningful prior and evaluates the
       pipeline's current configuration first.

    2. **Validity-aware parameter repair.** A non-negligible fraction of sampled
       configurations is rejected by the underlying estimators before any
       metric can be computed (e.g. LightGBM raises
       ``LightGBMError: Cannot set both of force_col_wise and force_row_wise to
       true at the same time``). We repair the sampled point *before* it is
       fitted: labels are whitespace-normalised (fixes the ``force_row_wise `` /
       trailing-space alias that the search space uses) and the conflicting
       LightGBM flags are resolved deterministically. Every repair is counted so
       that the behaviour remains observable instead of being silently
       swallowed.

    Args:
        All arguments are forwarded to :class:`SimultaneousTuner`.
    """

    #: Pairs of mutually exclusive boolean flags that make a model fit fail.
    _CONFLICTING_FLAGS = (('force_col_wise', 'force_row_wise'),)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Observability counters (surfaced through the tuner logger).
        self.initial_parameters_recovered = 0
        self.conflicting_flags_repaired = 0
        self.trials_skipped_on_timeout = 0

    def _get_parameters_for_tune(self, graph: OptGraph):
        """Define the search space and the *actual* initial parameters.

        This fixes the no-op ``initial_parameters.update(initial_parameters)``
        bug present in the stock implementation.

        Returns:
            parameters_dict: dict with operation parameter labels and their
                hyperopt search space.
            initial_parameters: dict with the initial (already known) parameters
                of every node of ``graph``.
        """
        parameters_dict: Dict[str, Any] = {}
        initial_parameters: Dict[str, Any] = {}
        for node_id, node in enumerate(graph.nodes):
            tunable_node_params, initial_node_params = get_node_parameters_for_hyperopt(
                self.search_space, node_id=node_id, node=node)
            parameters_dict.update(tunable_node_params)
            # NOTE: stock code does ``initial_parameters.update(initial_parameters)``
            # (a no-op). Accumulating the real node parameters restores the
            # hyperopt warm-start prior.
            initial_parameters.update(initial_node_params)

        self.initial_parameters_recovered = len(initial_parameters)
        if self.initial_parameters_recovered:
            self.log.message(f'Warm-start prior seeded with '
                             f'{self.initial_parameters_recovered} initial parameter(s).')
        return parameters_dict, initial_parameters

    def _repair_parameters(self, parameters: Dict[str, Any]) -> Dict[str, Any]:
        """Repair a sampled parameter point so it is accepted by the estimators.

        The labels follow the ``'{node_id} || {operation} | {parameter}'``
        convention. We normalise whitespace and resolve mutually exclusive
        flags. All repairs are counted for observability.
        """
        repaired: Dict[str, Any] = {}
        for label, value in parameters.items():
            if ' | ' in label:
                prefix, parameter = label.split(' | ', 1)
                new_label = f'{prefix} | {parameter.strip()}'
            else:
                new_label = label.strip()
            repaired[new_label] = value

        prefixes = {label.split(' | ', 1)[0] for label in repaired if ' | ' in label}
        for prefix in prefixes:
            for flag_a, flag_b in self._CONFLICTING_FLAGS:
                key_a, key_b = f'{prefix} | {flag_a}', f'{prefix} | {flag_b}'
                if repaired.get(key_a) and repaired.get(key_b):
                    repaired[key_b] = False
                    self.conflicting_flags_repaired += 1
                    self.log.debug(f'Repaired conflicting flags {flag_a}/{flag_b} '
                                   f'for node prefix "{prefix}".')
        return repaired

    def _objective(self, parameters_dict: dict, graph: OptGraph,
                   unchangeable_parameters: Optional[dict] = None) -> float:
        """Validity-aware, wall-clock-safe objective for the minimization problem.

        Before fitting we (a) merge the fixed initial parameters, (b) repair the
        sampled point, and (c) skip the fit entirely if the tuning budget is
        already exhausted (returning the neutral metric instead of starting a
        potentially unbounded fit).
        """
        if unchangeable_parameters:
            parameters_dict = {**parameters_dict, **unchangeable_parameters}

        parameters_dict = self._repair_parameters(parameters_dict)

        remaining_time = self._get_remaining_time()
        if remaining_time is not None and remaining_time <= 0:
            self.trials_skipped_on_timeout += 1
            return self._default_metric_value

        graph = self.set_arg_graph(graph, parameters_dict)
        return self.get_metric_value(graph=graph)

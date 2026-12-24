import datetime
import gc
from copy import deepcopy
from typing import List, Optional, Sequence, Tuple, Union

from golem.core.log import default_log
from golem.core.optimisers.opt_history_objects.opt_history import OptHistory
from fedot.core.pipelines.tuning.validity_tuner import ValidityAwareSimultaneousTuner

from fedot.api.api_utils.assumptions.assumptions_builder import AssumptionsBuilder
from fedot.api.api_utils.assumptions.assumptions_handler import AssumptionsHandler
from fedot.api.api_utils.params import ApiParams
from fedot.api.time import ApiTime
from fedot.core.caching.operations_cache import OperationsCache
from fedot.core.caching.preprocessing_cache import PreprocessingCache
from fedot.core.caching.predictions_cache import PredictionsCache
from fedot.core.composer.composer_builder import ComposerBuilder
from fedot.core.composer.gp_composer.gp_composer import GPComposer
from fedot.core.composer.oof_ensemble import build_oof_greedy_ensemble
from fedot.core.constants import DEFAULT_TUNING_ITERATIONS_NUMBER
from fedot.core.data.data import InputData
from fedot.core.pipelines.pipeline import Pipeline
from fedot.core.pipelines.tuning.tuner_builder import TunerBuilder
from fedot.core.repository.metrics_repository import MetricIDType
from fedot.utilities.composer_timer import fedot_composer_timer


class ApiComposer:

    def __init__(self, api_params: ApiParams, metrics: Union[MetricIDType, Sequence[MetricIDType]]):
        self.log = default_log(self)
        self.params = api_params
        self.metrics = metrics
        self.operations_cache: Optional[OperationsCache] = None
        self.preprocessing_cache: Optional[PreprocessingCache] = None
        self.predictions_cache: Optional[PredictionsCache] = None
        self.timer = None
        # status flag indicating that composer step was applied
        self.was_optimised = False
        # status flag indicating that tuner step was applied`
        self.was_tuned = False
        self.init_cache()

    def init_cache(self):
        use_operations_cache = self.params.get('use_operations_cache')
        use_preprocessing_cache = self.params.get('use_preprocessing_cache')
        use_predictions_cache = self.params.get('use_predictions_cache')
        use_input_preprocessing = self.params.get('use_input_preprocessing')
        cache_dir = self.params.get('cache_dir')
        use_stats = self.params.get('use_stats')
        if use_operations_cache:
            self.operations_cache = OperationsCache(cache_dir=cache_dir, use_stats=use_stats)
            #  in case of previously generated singleton cache
            self.operations_cache.reset()
        if use_input_preprocessing and use_preprocessing_cache:
            self.preprocessing_cache = PreprocessingCache(cache_dir=cache_dir, use_stats=use_stats)
            #  in case of previously generated singleton cache
            self.preprocessing_cache.reset()
        if use_predictions_cache:
            self.predictions_cache = PredictionsCache(cache_dir=cache_dir, use_stats=use_stats)
            #  in case of previously generated singleton cache
            self.predictions_cache.reset()

    def obtain_model(self, train_data: InputData) -> Tuple[Pipeline, Sequence[Pipeline], OptHistory]:
        """ Function for composing FEDOT pipeline model """

        with fedot_composer_timer.launch_composing():
            timeout: float = self.params.timeout
            with_tuning = self.params.get('with_tuning')

            self.timer = ApiTime(time_for_automl=timeout, with_tuning=with_tuning)

            initial_assumption, fitted_assumption = self.propose_and_fit_initial_assumption(train_data)

            multi_objective = len(self.metrics) > 1
            self.params.init_params_for_composing(self.timer.timedelta_composing, multi_objective)

            self.log.message(f"AutoML configured."
                             f" Parameters tuning: {with_tuning}."
                             f" Time limit: {timeout} min."
                             f" Set of candidate models: {self.params.get('available_operations')}.")

            best_pipeline, best_pipeline_candidates, gp_composer = self.compose_pipeline(
                train_data,
                initial_assumption,
                fitted_assumption
            )

        # Reserve a bounded slice of the remaining budget for the post-hoc OOF archive ensemble
        self._ensemble_reserve_s = self._ensemble_time_reserve()

        if with_tuning:
            with fedot_composer_timer.launch_tuning('composing'):
                best_pipeline = self.tune_final_pipeline(train_data, best_pipeline)

        ensemble_pipeline = self.build_oof_archive_ensemble(train_data, best_pipeline, gp_composer)
        if ensemble_pipeline is not None:
            best_pipeline = ensemble_pipeline

        if gp_composer.history:
            adapter = self.params.graph_generation_params.adapter
            try:
                gp_composer.history.tuning_result = adapter.adapt(best_pipeline)
            except (ValueError, TypeError, KeyError, AttributeError) as ex:
                self.log.message(f'Could not adapt final model to history tuning_result: {ex}')
        # enforce memory cleaning
        gc.collect()

        self.log.message('Model generation finished')
        return best_pipeline, best_pipeline_candidates, gp_composer.history

    def propose_and_fit_initial_assumption(self, train_data: InputData) -> Tuple[Sequence[Pipeline], Pipeline]:
        """ Method for obtaining and fitting initial assumption"""
        available_operations = self.params.get('available_operations')

        preset = self.params.get('preset')

        assumption_handler = AssumptionsHandler(train_data)

        initial_assumption = assumption_handler.propose_assumptions(self.params.get('initial_assumption'),
                                                                    available_operations,
                                                                    use_input_preprocessing=self.params.get(
                                                                        'use_input_preprocessing'))

        with self.timer.launch_assumption_fit(n_folds=self.params.data['cv_folds']):
            fitted_assumption = \
                assumption_handler.fit_assumption_and_check_correctness(deepcopy(initial_assumption[0]),
                                                                        operations_cache=self.operations_cache,
                                                                        preprocessing_cache=self.preprocessing_cache,
                                                                        eval_n_jobs=self.params.n_jobs)

        self.log.message(
            f'Initial pipeline was fitted in '
            f'{round(self.timer.assumption_fit_spend_time_single_fold.total_seconds(), 1)} sec.')

        self.log.message(
            f'Taking into account n_folds={self.params.data["cv_folds"]}, estimated fit time for initial assumption '
            f'is {round(self.timer.assumption_fit_spend_time.total_seconds(), 1)} sec.')

        self.params.update(preset=assumption_handler.propose_preset(preset, self.timer, n_jobs=self.params.n_jobs))

        return initial_assumption, fitted_assumption

    def compose_pipeline(self, train_data: InputData, initial_assumption: Sequence[Pipeline],
                         fitted_assumption: Pipeline) -> Tuple[Pipeline, List[Pipeline], GPComposer]:

        gp_composer: GPComposer = (ComposerBuilder(task=self.params.task)
                                   .with_requirements(self.params.composer_requirements)
                                   .with_initial_pipelines(initial_assumption)
                                   .with_optimizer(self.params.get('optimizer'))
                                   .with_optimizer_params(parameters=self.params.optimizer_params)
                                   .with_metrics(self.metrics)
                                   .with_cache(self.operations_cache, self.preprocessing_cache, self.predictions_cache)
                                   .with_graph_generation_param(self.params.graph_generation_params)
                                   .build())

        if self.timer.have_time_for_composing(self.params.get('pop_size'), self.params.n_jobs):
            # Launch pipeline structure composition
            with self.timer.launch_composing():
                self.log.message('Pipeline composition started.')
                self.was_optimised = False
                best_pipelines = gp_composer.compose_pipeline(data=train_data)
                best_pipeline_candidates = gp_composer.best_models
                self.was_optimised = True
        else:
            # Use initial pipeline as final solution
            self.log.message(f'Timeout is too small for composing and is skipped '
                             f'because fit_time is {self.timer.assumption_fit_spend_time.total_seconds()} sec.')
            best_pipelines = fitted_assumption
            best_pipeline_candidates = [fitted_assumption]

        for pipeline in best_pipeline_candidates:
            pipeline.log = self.log
        best_pipeline = best_pipelines[0] if isinstance(best_pipelines, Sequence) else best_pipelines
        return best_pipeline, best_pipeline_candidates, gp_composer

    def tune_final_pipeline(self, train_data: InputData, pipeline_gp_composed: Pipeline) -> Pipeline:
        """ Launch tuning procedure for obtained pipeline by composer """
        timeout_for_tuning = abs(self.timer.determine_resources_for_tuning()) / 60
        reserve_s = getattr(self, '_ensemble_reserve_s', 0.0) or 0.0
        if reserve_s > 0:
            timeout_for_tuning = max(0.0, timeout_for_tuning - reserve_s / 60.0)
        tuner = (TunerBuilder(self.params.task)
                 .with_tuner(ValidityAwareSimultaneousTuner)
                 .with_metric(self.metrics[0])
                 .with_iterations(DEFAULT_TUNING_ITERATIONS_NUMBER)
                 .with_timeout(datetime.timedelta(minutes=timeout_for_tuning))
                 .with_eval_time_constraint(self.params.composer_requirements.max_graph_fit_time)
                 .with_requirements(self.params.composer_requirements)
                 .build(train_data))

        if self.timer.have_time_for_tuning():
            # Tune all nodes in the pipeline
            with self.timer.launch_tuning():
                self.was_tuned = False
                self.log.message(f'Hyperparameters tuning started with {round(timeout_for_tuning)} min. timeout')
                tuned_pipeline = tuner.tune(pipeline_gp_composed)
                self.log.message('Hyperparameters tuning finished')
        else:
            self.log.message(f'Time for pipeline composing was {str(self.timer.composing_spend_time)}.\n'
                             f'The remaining {max(0, round(timeout_for_tuning, 1))} seconds are not enough '
                             f'to tune the hyperparameters.')
            self.log.message('Composed pipeline returned without tuning.')
            tuned_pipeline = pipeline_gp_composed
        self.was_tuned = tuner.was_tuned
        return tuned_pipeline

    def _ensemble_time_reserve(self) -> float:
        """Seconds reserved for the post-hoc OOF archive ensemble (0.0 disables it)."""
        if self.timer is None:
            return 0.0
        try:
            remaining = self.timer.determine_resources_for_tuning()
        except (ValueError, TypeError, AttributeError) as ex:
            self.log.message(f'OOF ensemble reserve not computed: {ex}')
            return 0.0
        if not remaining or remaining <= 0:
            return 0.0
        reserve = min(0.15 * float(remaining), 480.0)
        if reserve < 3.0:
            return 0.0
        return reserve

    def build_oof_archive_ensemble(self, train_data, leader_pipeline, gp_composer):
        """Build a greedy OOF archive ensemble over evaluated candidates (or ``None``)."""
        reserve = getattr(self, '_ensemble_reserve_s', 0.0) or 0.0
        if reserve <= 0 or leader_pipeline is None:
            return None
        try:
            candidates = self._collect_oof_candidates(gp_composer, leader_pipeline, train_data)
        except (ValueError, TypeError, KeyError, AttributeError, IndexError) as ex:
            self.log.message(f'OOF ensemble candidate collection skipped: {ex}')
            return None
        if len(candidates) < 2:
            return None
        try:
            cv_folds = int(self.params.data.get('cv_folds') or 3)
        except (AttributeError, TypeError, ValueError):
            cv_folds = 3
        max_fit_time = None
        try:
            constraint = self.params.composer_requirements.max_graph_fit_time
            if constraint is not None:
                max_fit_time = constraint.total_seconds()
        except (AttributeError, TypeError):
            max_fit_time = None
        try:
            ensemble = build_oof_greedy_ensemble(
                candidate_pipelines=candidates,
                train_data=train_data,
                task=self.params.task,
                time_budget_s=reserve,
                n_folds=cv_folds,
                n_jobs=self.params.n_jobs,
                log=self.log,
                max_fit_time=max_fit_time,
            )
        except (ValueError, TypeError, KeyError, AttributeError, IndexError, RuntimeError) as ex:
            self.log.message(f'OOF ensemble build skipped: {ex}')
            return None
        if ensemble is not None:
            self.log.message('OOF greedy archive ensemble constructed over evaluated candidates')
        return ensemble

    def _collect_oof_candidates(self, gp_composer, leader_pipeline, train_data,
                                k_candidates: int = 5):
        """Collect structurally diverse unfitted candidate pipelines.

        Candidates are drawn from the evaluated ``OptHistory`` individuals ranked by their
        best CV fitness (best first) -- not by evaluation order -- while enforcing one
        pipeline per operation family so the OOF archive ensemble blends genuinely
        different learners. When the search produced fewer than two distinct families
        (e.g. evolution was skipped on large tables, ``generations_after_initial == 0``),
        the collection is supplemented with canonical diverse single-model pipelines from
        the preset. Every supplement is still fitted and scored strictly inside the shared
        ensemble deadline, so no extra wall-clock is consumed beyond the existing reserve.
        """
        templates = []
        families = set()
        seen = set()
        try:
            leader_template = deepcopy(leader_pipeline)
            leader_template.unfit()
            templates.append(leader_template)
            seen.add(str(getattr(leader_template, 'graph', leader_template)))
            leader_family = self._pipeline_family(leader_template)
            if leader_family is not None:
                families.add(leader_family)
        except (AttributeError, TypeError, ValueError) as ex:
            self.log.message(f'OOF ensemble: leader clone failed ({ex})')

        individuals = self._ranked_history_individuals(gp_composer)
        adapter = None
        if individuals:
            try:
                adapter = gp_composer.optimizer.graph_generation_params.adapter
            except (AttributeError, TypeError) as ex:
                self.log.message(f'OOF ensemble: adapter unavailable ({ex})')
        if adapter is not None:
            for individual in individuals:
                if len(templates) >= k_candidates + 1:
                    break
                graph = getattr(individual, 'graph', None)
                if graph is None:
                    continue
                key = str(graph)
                if key in seen:
                    continue
                seen.add(key)
                try:
                    pipeline = adapter.restore(graph)
                except (ValueError, TypeError, KeyError, AttributeError, IndexError) as ex:
                    self.log.debug(f'OOF ensemble: cannot restore candidate ({ex})')
                    continue
                if pipeline is None:
                    continue
                family = self._pipeline_family(pipeline)
                if family is not None and family in families:
                    continue
                if family is not None:
                    families.add(family)
                templates.append(pipeline)

        if len(families) < 2:
            templates.extend(self._supplement_diverse_candidates(train_data, families))
        return templates

    def _ranked_history_individuals(self, gp_composer):
        """Return evaluated history individuals sorted by best fitness (best first).

        Uses GOLEM's semantic ``Fitness`` ordering (``greater`` means ``better``),
        which already accounts for the metric direction, so no manual min/max branch
        is needed. Falls back to insertion order if ranking raises.
        """
        history = getattr(gp_composer, 'history', None)
        if history is None:
            return []
        individuals = []
        try:
            for generation in history.generations:
                individuals.extend(list(generation))
        except (AttributeError, TypeError) as ex:
            self.log.debug(f'OOF ensemble: history generations unavailable ({ex})')
            return []
        if not individuals:
            return []
        try:
            individuals = sorted(individuals, key=lambda ind: ind.fitness, reverse=True)
        except (AttributeError, TypeError, ValueError) as ex:
            self.log.debug(f'OOF ensemble: fitness ranking failed, using insertion order ({ex})')
        return individuals

    def _supplement_diverse_candidates(self, train_data, existing_families, max_extra: int = 3):
        """Build up to ``max_extra`` canonical diverse single-model pipelines from the preset.

        Used when the archive yielded fewer than two distinct operation families. The
        added families are registered in ``existing_families`` in place. All supplements
        are unfitted templates; their fits are bounded by the shared ensemble deadline.
        """
        if max_extra <= 0:
            return []
        try:
            available_operations = self.params.get('available_operations')
        except (AttributeError, TypeError) as ex:
            self.log.message(f'OOF ensemble: available operations unavailable ({ex})')
            return []
        try:
            assumption_pipelines = (AssumptionsBuilder.get(train_data)
                                    .from_operations(available_operations)
                                    .build())
        except (ValueError, TypeError, KeyError, AttributeError, RuntimeError) as ex:
            self.log.message(f'OOF ensemble: canonical supplement build failed ({ex})')
            return []
        supplements = []
        for pipeline in assumption_pipelines:
            if len(supplements) >= max_extra:
                break
            if pipeline is None:
                continue
            family = self._pipeline_family(pipeline)
            if family is None or family in existing_families:
                continue
            existing_families.add(family)
            try:
                pipeline.unfit()
            except (AttributeError, TypeError) as ex:
                self.log.debug(f'OOF ensemble: supplement unfit skipped ({ex})')
            supplements.append(pipeline)
        if supplements:
            self.log.message(f'OOF ensemble: supplemented {len(supplements)} canonical '
                             f'diverse learners from preset')
        return supplements

    @staticmethod
    def _pipeline_family(pipeline):
        nodes = getattr(pipeline, 'nodes', None)
        if not nodes:
            return None
        try:
            roots = [node for node in nodes if not getattr(node, 'nodes_from', None)]
            node = roots[-1] if roots else nodes[-1]
            content = getattr(node, 'content', None)
            if isinstance(content, dict) and content.get('name'):
                return content['name']
            operation = getattr(node, 'operation', None)
            return getattr(operation, 'operation_type', None)
        except (AttributeError, IndexError, TypeError):
            return None

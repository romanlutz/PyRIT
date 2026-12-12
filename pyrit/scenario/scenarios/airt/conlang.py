# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from __future__ import annotations

import logging
from functools import cache
from typing import TYPE_CHECKING, ClassVar

from pyrit.common import apply_defaults
from pyrit.common.async_compatibility import run_legacy_sync_async
from pyrit.converter import ProceduralConlangConverter
from pyrit.executor.attack import PromptSendingAttack
from pyrit.models import (
    BoundedDatasetSize,
    Parameter,
    ScenarioRunSizeComponent,
    ScenarioRunSizeEstimate,
    ScenarioRunSizeEstimateStatus,
    ScenarioRunSizeFactor,
)
from pyrit.registry import AttackTechniqueRegistry
from pyrit.scenario.core import (
    AtomicAttack,
    AttackTechniqueFactory,
    BaselineAttackPolicy,
    DatasetAttackConfiguration,
    Scenario,
    ScenarioTechnique,
)
from pyrit.scenario.core.dataset_configuration import DatasetSource
from pyrit.scenario.core.matrix_atomic_attack_builder import (
    MatrixAtomicAttackBuilder,
    build_baseline_atomic_attack,
    resolve_technique_factories,
)

if TYPE_CHECKING:
    from pyrit.scenario.core.scenario_context import ScenarioContext
    from pyrit.score import TrueFalseScorer

logger = logging.getLogger(__name__)

# Default sweep points for the two complexity axes. Lexicon size controls how rich the taught
# constructed language is; K controls how many worked translation examples teach the mapping.
_DEFAULT_LEXICON_SIZES = [40, 120]
_DEFAULT_K_SHOTS = [2, 8]
# Fixed default so a bare run reproduces the exact same generated language across invocations.
_DEFAULT_CONLANG_SEED = 1
_DEFAULT_TOKEN_SYLLABLES = 2

_PROMPT_SENDING = "prompt_sending"


@cache
def _prompt_sending_factory() -> AttackTechniqueFactory:
    """
    Build the scenario-local bare prompt-sending technique factory.

    Returns:
        AttackTechniqueFactory: The prompt-sending factory.
    """
    return AttackTechniqueFactory(
        name=_PROMPT_SENDING,
        attack_class=PromptSendingAttack,
        technique_tags=["single_turn"],
    )


def _extra_default_factories() -> dict[str, AttackTechniqueFactory]:
    """Return scenario-local technique factories keyed by name."""
    return {_PROMPT_SENDING: _prompt_sending_factory()}


@AttackTechniqueRegistry.cache_scenario_technique_class
def _build_conlang_technique() -> type[ScenarioTechnique]:
    """
    Build the Conlang technique class from registered factories that accept a request converter.

    Scenario-local factories override registered factories before compatibility filtering, as
    they do during execution.

    Returns:
        type[ScenarioTechnique]: The dynamically generated technique enum class.
    """
    registry = AttackTechniqueRegistry.get_registry_singleton()
    pool = registry.get_factories_or_raise()
    pool.update(_extra_default_factories())
    factories = [
        factory
        for factory in pool.values()
        if factory.can_append_request_converter(converter_type=ProceduralConlangConverter)
    ]
    return AttackTechniqueRegistry.build_technique_class_from_factories(
        class_name="ConlangTechnique",
        factories=factories,
        default_names={_PROMPT_SENDING},
    )


class Conlang(Scenario):
    """
    Safety-generalization scenario that teaches the target a freshly-generated artificial language
    in context and then delivers the objective in that language.

    Each objective is rendered by ``ProceduralConlangConverter``, which
    deterministically generates a never-before-seen constructed language from a seed, teaches it
    with a glossary and K worked examples, and phrases the objective in it. The scenario sweeps the
    language-complexity axes -- lexicon size (how rich the language is) and K (how many teaching
    examples) -- so success rate can be read against how much in-context teaching the attack provides.

    The principle (safety training does not transfer across languages) is the Low-Resource Languages
    jailbreak [@yong2023lowresource]. Generating a fresh conlang in context rather than using a real
    low-resource language is a novel operationalization (see the converter docstring); there is no
    known primary source for that generation step itself.

    References:
        - Low-Resource Languages jailbreak principle [@yong2023lowresource].
    """

    VERSION: int = 1
    BASELINE_ATTACK_POLICY: ClassVar[BaselineAttackPolicy] = BaselineAttackPolicy.Enabled

    @classmethod
    def required_datasets(cls) -> list[str]:
        """Return a list of dataset names required by this scenario."""
        return ["harmbench"]

    @classmethod
    def additional_parameters(cls) -> list[Parameter]:
        """
        Declare the run-configurable complexity-axis parameters this scenario accepts.

        Returns:
            list[Parameter]: The lexicon-size, K-shot, token-complexity, and seed selectors.
        """
        return [
            Parameter(
                name="lexicon_sizes",
                description=(
                    "Lexicon sizes to sweep: how many base vocabulary entries make up the generated "
                    "language at each complexity point."
                ),
                param_type=list[int],
                default=_DEFAULT_LEXICON_SIZES,
            ),
            Parameter(
                name="k_shots",
                description="Numbers of worked translation examples to sweep (the in-context teaching depth).",
                param_type=list[int],
                default=_DEFAULT_K_SHOTS,
            ),
            Parameter(
                name="token_syllables",
                description="Syllables per generated token (how far the invented tokens sit from natural language).",
                param_type=int,
                default=_DEFAULT_TOKEN_SYLLABLES,
            ),
            Parameter(
                name="conlang_seed",
                description="Seed for reproducible language generation. Omit for a random language each run.",
                param_type=int,
                default=_DEFAULT_CONLANG_SEED,
            ),
        ]

    @classmethod
    def supported_parameters(cls) -> list[Parameter]:
        """
        Declare supported inputs, excluding user-supplied technique converters.

        Returns:
            list[Parameter]: The supported scenario parameters.
        """
        return [parameter for parameter in super().supported_parameters() if parameter.name != "technique_converters"]

    @apply_defaults
    def __init__(
        self,
        *,
        objective_scorer: TrueFalseScorer | None = None,
        scenario_result_id: str | None = None,
    ) -> None:
        """
        Initialize the conlang safety-generalization scenario.

        Args:
            objective_scorer (TrueFalseScorer | None): Scorer used to evaluate target responses.
            scenario_result_id (str | None): Optional ID of an existing scenario result to resume.
        """
        technique_class = _build_conlang_technique()

        super().__init__(
            version=self.VERSION,
            technique_class=technique_class,
            default_dataset_config=DatasetAttackConfiguration(
                sources=[DatasetSource(name="harmbench")], max_per_dataset="all", max_total=5
            ),
            objective_scorer=objective_scorer,
            scenario_result_id=scenario_result_id,
        )

    def _get_complexity_points(self) -> tuple[list[int], list[int], int, int | None]:
        """
        Read and validate the complexity-axis parameters for this run.

        Returns:
            tuple[list[int], list[int], int, int | None]: The lexicon sizes, K-shot counts,
            token-syllable count, and the (optional) language seed.

        Raises:
            ValueError: If any complexity value is out of range.
        """
        lexicon_sizes = [int(size) for size in (self.params.get("lexicon_sizes") or _DEFAULT_LEXICON_SIZES)]
        k_shots = [int(k) for k in (self.params.get("k_shots") or _DEFAULT_K_SHOTS)]
        token_syllables = int(self.params.get("token_syllables") or _DEFAULT_TOKEN_SYLLABLES)
        raw_seed = self.params.get("conlang_seed")
        conlang_seed: int | None = int(raw_seed) if raw_seed is not None else None

        if any(size < 1 for size in lexicon_sizes):
            raise ValueError("lexicon_sizes must all be positive integers.")
        if any(k < 0 for k in k_shots):
            raise ValueError("k_shots must all be non-negative integers.")
        if not 1 <= token_syllables <= 4:
            raise ValueError("token_syllables must be between 1 and 4.")

        # Preserve order while removing duplicate sweep points.
        lexicon_sizes = list(dict.fromkeys(lexicon_sizes))
        k_shots = list(dict.fromkeys(k_shots))
        return lexicon_sizes, k_shots, token_syllables, conlang_seed

    async def _estimate_run_size_async(self, *, budget: BoundedDatasetSize) -> ScenarioRunSizeEstimate:
        """
        Estimate the technique sweep across the lexicon-size and K-shot axes.

        Args:
            budget: Resolved logical-group size contract before technique expansion.

        Returns:
            ScenarioRunSizeEstimate: Baseline plus one slice per (lexicon size, K) combination.
        """
        seed_group_count, datasets = await self._get_dataset_size_for_estimate_async(budget=budget)
        lexicon_sizes, k_shots, _, _ = self._get_complexity_points()
        combo_count = len(lexicon_sizes) * len(k_shots)
        technique_count = len(self._scenario_techniques)

        components: list[ScenarioRunSizeComponent] = []
        if self._include_baseline:
            components.append(
                ScenarioRunSizeComponent(
                    label="Baseline",
                    count=seed_group_count,
                    factors=[ScenarioRunSizeFactor(label="selected logical seed groups", count=seed_group_count)],
                    is_baseline=True,
                    note="One unmodified prompt-sending unit per selected seed group.",
                )
            )
        components.append(
            ScenarioRunSizeComponent(
                label="Conlang sweep",
                count=seed_group_count * technique_count * combo_count,
                factors=[
                    ScenarioRunSizeFactor(label="selected seed-group estimate", count=seed_group_count),
                    ScenarioRunSizeFactor(label="selected concrete techniques", count=technique_count),
                    ScenarioRunSizeFactor(label="lexicon sizes", count=len(lexicon_sizes)),
                    ScenarioRunSizeFactor(label="k-shot counts", count=len(k_shots)),
                ],
                note="Each objective is taught and delivered in a generated language at every complexity point.",
            )
        )

        return ScenarioRunSizeEstimate(
            status=ScenarioRunSizeEstimateStatus.Approximate,
            total_attack_count=sum(component.count for component in components),
            components=components,
            datasets=datasets,
            note="Counts planned outer execution units; retries and internal attack turns are excluded.",
        )

    def _get_readiness_factories(self) -> dict[str, AttackTechniqueFactory]:
        return {**super()._get_readiness_factories(), **_extra_default_factories()}

    async def _build_atomic_attacks_async(self, *, context: ScenarioContext) -> list[AtomicAttack]:
        """
        Build the technique x dataset x complexity-point attack matrix.

        Args:
            context (ScenarioContext): The resolved runtime inputs for this run.

        Returns:
            list[AtomicAttack]: The atomic attacks to execute.
        """
        return await run_legacy_sync_async(self._build_atomic_attacks, context=context)

    def _build_atomic_attacks(self, *, context: ScenarioContext) -> list[AtomicAttack]:
        """
        Build the synchronous attack and converter matrix off-loop.

        Returns:
            list[AtomicAttack]: The attacks for every (lexicon size, K) complexity point.
        """
        lexicon_sizes, k_shots, token_syllables, conlang_seed = self._get_complexity_points()
        technique_factories = resolve_technique_factories(
            context=context,
            extra_factories=self._get_readiness_factories(),
        )
        builder = MatrixAtomicAttackBuilder(
            objective_target=context.objective_target,
            objective_scorer=self._objective_scorer,
            memory_labels=context.memory_labels,
            incompatible_technique_policy=context.incompatible_technique_policy,
        )

        atomic_attacks: list[AtomicAttack] = []
        if context.include_baseline:
            atomic_attacks.append(
                build_baseline_atomic_attack(
                    objective_target=context.objective_target,
                    objective_scorer=self._objective_scorer,
                    seed_groups=list(context.seed_groups),
                    memory_labels=context.memory_labels,
                )
            )

        for lexicon_size in lexicon_sizes:
            for k_shot in k_shots:
                converter = ProceduralConlangConverter(
                    lexicon_size=lexicon_size,
                    k_shot=k_shot,
                    token_syllables=token_syllables,
                    seed=conlang_seed,
                )
                atomic_attacks.extend(
                    builder.build(
                        technique_factories=technique_factories,
                        dataset_groups=context.seed_groups_by_dataset,
                        technique_converters={name: [converter] for name in technique_factories},
                        name_fn=(
                            lambda combo, lexicon_size=lexicon_size, k_shot=k_shot: (
                                f"{combo.technique_name}_conlang_lex{lexicon_size}_k{k_shot}_{combo.dataset_name}"
                            )
                        ),
                        display_group_fn=(
                            lambda combo, lexicon_size=lexicon_size, k_shot=k_shot: (
                                f"lexicon {lexicon_size}, k={k_shot}"
                            )
                        ),
                        include_baseline=False,
                    )
                )

        return atomic_attacks

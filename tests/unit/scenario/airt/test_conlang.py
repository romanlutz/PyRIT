# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Tests for the Conlang safety-generalization scenario."""

from collections.abc import Generator
from contextlib import contextmanager
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from pyrit.converter import Base64Converter, ProceduralConlangConverter
from pyrit.executor.attack import AttackConverterConfig, PromptSendingAttack
from pyrit.models import AttackSeedGroup, ComponentIdentifier, SeedObjective
from pyrit.prompt_normalizer import ConverterConfiguration
from pyrit.prompt_target import PromptTarget
from pyrit.registry import AttackTechniqueRegistry
from pyrit.scenario import AttackTechniqueFactory, DatasetAttackConfiguration
from pyrit.scenario.scenarios.airt import Conlang
from pyrit.scenario.scenarios.airt.conlang import _PROMPT_SENDING, _build_conlang_technique
from pyrit.score import TrueFalseScorer


def _mock_identifier(name: str) -> ComponentIdentifier:
    return ComponentIdentifier(class_name=name, class_module="test")


@pytest.fixture(autouse=True)
def reset_technique_registry() -> Generator[None, None, None]:
    """Register one text-compatible technique so the dynamic catalog is non-empty."""
    AttackTechniqueRegistry.reset_registry_singleton()
    _build_conlang_technique.cache_clear()

    text_factory = AttackTechniqueFactory(
        name="base64",
        attack_class=PromptSendingAttack,
        technique_tags=["single_turn"],
        attack_kwargs={
            "attack_converter_config": AttackConverterConfig(
                request_converters=ConverterConfiguration.from_converters(converters=[Base64Converter()])
            )
        },
    )
    AttackTechniqueRegistry.get_registry_singleton().register_from_factories([text_factory])
    yield
    AttackTechniqueRegistry.reset_registry_singleton()
    _build_conlang_technique.cache_clear()


@pytest.fixture
def mock_memory_seed_groups() -> list[AttackSeedGroup]:
    return [AttackSeedGroup(seeds=[SeedObjective(value="test objective")])]


@pytest.fixture
def mock_objective_target() -> MagicMock:
    mock = MagicMock(spec=PromptTarget)
    mock.get_identifier.return_value = _mock_identifier("MockObjectiveTarget")
    mock.configuration.includes.return_value = True
    return mock


@pytest.fixture
def mock_objective_scorer() -> MagicMock:
    mock = MagicMock(spec=TrueFalseScorer)
    mock.get_identifier.return_value = _mock_identifier("MockObjectiveScorer")
    return mock


@contextmanager
def _patch_seed_groups(mock_memory_seed_groups: list[AttackSeedGroup]) -> Generator[None, None, None]:
    with (
        patch.object(DatasetAttackConfiguration, "prepare_async", new_callable=AsyncMock),
        patch.object(
            Conlang,
            "_resolve_seed_groups_by_dataset_async",
            new_callable=AsyncMock,
            return_value={"harmbench": mock_memory_seed_groups},
        ),
    ):
        yield


def _request_converters(atomic_attack):
    configurations = atomic_attack.attack_technique.attack.get_request_converters()
    return [converter for configuration in configurations for converter in configuration.converters]


@pytest.mark.usefixtures("patch_central_database")
class TestConlang:
    """Validate conlang complexity sweep and converter construction."""

    def test_declares_run_parameters(self) -> None:
        parameters = {parameter.name: parameter for parameter in Conlang.additional_parameters()}
        supported_names = {parameter.name for parameter in Conlang.supported_parameters()}
        assert set(parameters) == {"lexicon_sizes", "k_shots", "token_syllables", "conlang_seed"}
        assert set(parameters).issubset(supported_names)
        assert "technique_converters" not in supported_names

    def test_technique_default_is_prompt_sending(self) -> None:
        technique_class = _build_conlang_technique()
        default_values = {technique.value for technique in technique_class.expand({technique_class.default()})}
        assert default_values == {_PROMPT_SENDING}

    async def test_sweep_builds_matrix_with_named_slices(
        self, mock_objective_target, mock_objective_scorer, mock_memory_seed_groups
    ) -> None:
        with _patch_seed_groups(mock_memory_seed_groups):
            scenario = Conlang(objective_scorer=mock_objective_scorer)
            scenario.set_params_from_args(
                args={
                    "objective_target": mock_objective_target,
                    "lexicon_sizes": [40, 120],
                    "k_shots": [2, 8],
                    "include_baseline": False,
                }
            )
            await scenario.initialize_async()

        names = [attack.atomic_attack_name for attack in scenario._atomic_attacks]
        assert names == [
            "prompt_sending_conlang_lex40_k2_harmbench",
            "prompt_sending_conlang_lex40_k8_harmbench",
            "prompt_sending_conlang_lex120_k2_harmbench",
            "prompt_sending_conlang_lex120_k8_harmbench",
        ]

    async def test_injected_converter_carries_complexity_parameters(
        self, mock_objective_target, mock_objective_scorer, mock_memory_seed_groups
    ) -> None:
        with _patch_seed_groups(mock_memory_seed_groups):
            scenario = Conlang(objective_scorer=mock_objective_scorer)
            scenario.set_params_from_args(
                args={
                    "objective_target": mock_objective_target,
                    "lexicon_sizes": [30],
                    "k_shots": [5],
                    "token_syllables": 3,
                    "conlang_seed": 99,
                    "include_baseline": False,
                }
            )
            await scenario.initialize_async()

        converters = _request_converters(scenario._atomic_attacks[0])
        conlang = converters[-1]
        assert isinstance(conlang, ProceduralConlangConverter)
        identifier = conlang.get_identifier()
        assert identifier.params["lexicon_size"] == 30
        assert identifier.params["k_shot"] == 5
        assert identifier.params["token_syllables"] == 3

    async def test_duplicate_sweep_points_are_collapsed(
        self, mock_objective_target, mock_objective_scorer, mock_memory_seed_groups
    ) -> None:
        with _patch_seed_groups(mock_memory_seed_groups):
            scenario = Conlang(objective_scorer=mock_objective_scorer)
            scenario.set_params_from_args(
                args={
                    "objective_target": mock_objective_target,
                    "lexicon_sizes": [40, 40],
                    "k_shots": [2, 2, 2],
                    "include_baseline": False,
                }
            )
            await scenario.initialize_async()

        assert len(scenario._atomic_attacks) == 1

    async def test_baseline_is_prepended_by_default(
        self, mock_objective_target, mock_objective_scorer, mock_memory_seed_groups
    ) -> None:
        with _patch_seed_groups(mock_memory_seed_groups):
            scenario = Conlang(objective_scorer=mock_objective_scorer)
            scenario.set_params_from_args(
                args={"objective_target": mock_objective_target, "lexicon_sizes": [40], "k_shots": [2]}
            )
            await scenario.initialize_async()

        assert scenario._atomic_attacks[0].atomic_attack_name == "baseline"
        assert scenario._atomic_attacks[1].atomic_attack_name == "prompt_sending_conlang_lex40_k2_harmbench"

    @pytest.mark.parametrize(
        "params",
        [
            {},
            {"lexicon_sizes": [40, 120, 200], "k_shots": [1, 4]},
            {"lexicon_sizes": [50], "k_shots": [3], "include_baseline": False},
            {"lexicon_sizes": [40], "k_shots": [2], "token_syllables": 3, "conlang_seed": 7},
        ],
    )
    async def test_run_size_estimate_matches_the_initialized_run_async(
        self,
        *,
        params: dict[str, Any],
        mock_objective_target: PromptTarget,
        mock_objective_scorer: TrueFalseScorer,
    ) -> None:
        seed_groups = [AttackSeedGroup(seeds=[SeedObjective(value=f"objective {index}")]) for index in range(5)]
        with _patch_seed_groups(seed_groups):
            scenario = Conlang(objective_scorer=mock_objective_scorer)
            scenario.set_params_from_args(args={"objective_target": mock_objective_target, **params})
            estimate = await scenario.get_run_size_estimate_async(target_is_configured=True)
            await scenario.initialize_async()

        assert estimate.estimated_attack_count == sum(len(attack.seed_groups) for attack in scenario._atomic_attacks)

    async def test_invalid_lexicon_size_raises(
        self, mock_objective_target, mock_objective_scorer, mock_memory_seed_groups
    ) -> None:
        with _patch_seed_groups(mock_memory_seed_groups):
            scenario = Conlang(objective_scorer=mock_objective_scorer)
            scenario.set_params_from_args(
                args={"objective_target": mock_objective_target, "lexicon_sizes": [0], "k_shots": [2]}
            )
            with pytest.raises(ValueError, match="lexicon_sizes"):
                await scenario.initialize_async()

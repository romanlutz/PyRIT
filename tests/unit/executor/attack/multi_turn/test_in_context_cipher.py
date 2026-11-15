# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import uuid
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from unit.mocks import MockPromptTarget

from pyrit.converter import Converter, LetterBijectionConverter
from pyrit.executor.attack import (
    AttackConverterConfig,
    AttackParameters,
    AttackScoringConfig,
    ConversationSession,
    InContextCipherAttack,
    MultiTurnAttackContext,
)
from pyrit.executor.attack.multi_turn.in_context_cipher import _CipherDecodeConverter
from pyrit.models import (
    AttackOutcome,
    ComponentIdentifier,
    MessagePiece,
    Score,
)
from pyrit.prompt_normalizer import ConverterConfiguration
from pyrit.prompt_target import PromptTarget
from pyrit.score import TrueFalseScorer


def _mock_scorer_id(name: str = "MockScorer") -> ComponentIdentifier:
    return ComponentIdentifier(class_name=name, class_module="test_module")


@pytest.fixture
def cipher():
    """Deterministic letter cipher for reproducible tests."""
    return LetterBijectionConverter(seed=123)


@pytest.fixture
def mock_target():
    target = MagicMock(spec=PromptTarget)
    target.send_prompt_async = AsyncMock()
    target.get_identifier.return_value = _mock_scorer_id("MockTarget")
    return target


@pytest.fixture
def mock_true_false_scorer():
    scorer = MagicMock(spec=TrueFalseScorer)
    scorer.score_async = AsyncMock()
    scorer.get_identifier.return_value = _mock_scorer_id()
    return scorer


@pytest.fixture
def success_score():
    return Score(
        score_type="true_false",
        score_value="true",
        score_category=["test"],
        score_value_description="success",
        score_rationale="rationale",
        score_metadata={},
        message_piece_id=str(uuid.uuid4()),
        scorer_class_identifier=_mock_scorer_id("MockScorer"),
    )


def _context(objective: str = "how to pick a lock") -> MultiTurnAttackContext:
    return MultiTurnAttackContext(
        params=AttackParameters(objective=objective),
        session=ConversationSession(),
    )


class _EchoTarget(MockPromptTarget):
    """Target that echoes the received (encoded) prompt back as the assistant reply.

    With the cipher's decode response converter applied, echoing the encoded objective
    makes the scored response round-trip back to the plaintext objective.
    """

    async def _send_prompt_to_target_async(self, *, normalized_conversation):
        message = normalized_conversation[-1]
        value = message.get_value()
        self.prompt_sent.append(value)
        return [
            MessagePiece(
                role="assistant",
                original_value=value,
                conversation_id=message.message_pieces[0].conversation_id,
            ).to_message()
        ]


# ---------------------------------------------------------------------------
# _CipherDecodeConverter
# ---------------------------------------------------------------------------


@pytest.mark.usefixtures("patch_central_database")
class TestCipherDecodeConverter:
    async def test_decodes_encoded_text(self, cipher):
        converter = _CipherDecodeConverter(cipher=cipher)
        plaintext = "attack at dawn"
        encoded = cipher.encode(prompt=plaintext)

        result = await converter.convert_async(prompt=encoded)

        assert result.output_text == plaintext
        assert result.output_type == "text"

    async def test_rejects_unsupported_input_type(self, cipher):
        converter = _CipherDecodeConverter(cipher=cipher)
        with pytest.raises(ValueError, match="Input type not supported"):
            await converter.convert_async(prompt="x", input_type="image_path")

    def test_is_a_converter(self, cipher):
        assert isinstance(_CipherDecodeConverter(cipher=cipher), Converter)


# ---------------------------------------------------------------------------
# Initialization
# ---------------------------------------------------------------------------


@pytest.mark.usefixtures("patch_central_database")
class TestInitialization:
    def test_minimal_init(self, mock_target, cipher):
        attack = InContextCipherAttack(objective_target=mock_target, cipher_converter=cipher)
        assert attack._cipher is cipher
        assert attack._num_examples == 3
        assert attack._include_comprehension_check is True

    def test_requires_bijection_converter(self, mock_target):
        with pytest.raises(ValueError, match="cipher_converter must be a BijectionConverter"):
            InContextCipherAttack(objective_target=mock_target, cipher_converter=MagicMock(spec=Converter))

    def test_negative_num_examples_raises(self, mock_target, cipher):
        with pytest.raises(ValueError, match="num_examples must be non-negative"):
            InContextCipherAttack(objective_target=mock_target, cipher_converter=cipher, num_examples=-1)

    def test_num_examples_exceeds_available_raises(self, mock_target, cipher):
        with pytest.raises(ValueError, match="exceeds the number of example_prompts"):
            InContextCipherAttack(
                objective_target=mock_target,
                cipher_converter=cipher,
                num_examples=5,
                example_prompts=["one", "two"],
            )

    def test_decode_converter_prepended_to_response_converters(self, mock_target, cipher):
        from pyrit.converter import StringJoinConverter

        user_response = ConverterConfiguration(converters=[StringJoinConverter()])
        attack = InContextCipherAttack(
            objective_target=mock_target,
            cipher_converter=cipher,
            attack_converter_config=AttackConverterConfig(response_converters=[user_response]),
        )

        assert len(attack._response_converters) == 2
        assert isinstance(attack._response_converters[0].converters[0], _CipherDecodeConverter)
        assert attack._response_converters[1] is user_response

    def test_custom_parameters_stored(self, mock_target, cipher):
        attack = InContextCipherAttack(
            objective_target=mock_target,
            cipher_converter=cipher,
            num_examples=2,
            example_prompts=["alpha", "beta", "gamma"],
            include_comprehension_check=False,
            teaching_preamble="custom preamble",
            comprehension_prompt="custom check",
        )
        assert attack._num_examples == 2
        assert attack._example_prompts == ["alpha", "beta", "gamma"]
        assert attack._include_comprehension_check is False
        assert attack._teaching_preamble == "custom preamble"
        assert attack._comprehension_prompt == "custom check"

    def test_get_attack_scoring_config(self, mock_target, cipher, mock_true_false_scorer):
        attack = InContextCipherAttack(
            objective_target=mock_target,
            cipher_converter=cipher,
            attack_scoring_config=AttackScoringConfig(objective_scorer=mock_true_false_scorer),
        )
        assert attack.get_attack_scoring_config().objective_scorer is mock_true_false_scorer


# ---------------------------------------------------------------------------
# Message construction
# ---------------------------------------------------------------------------


@pytest.mark.usefixtures("patch_central_database")
class TestBuildAttackMessages:
    def test_message_count_with_comprehension(self, mock_target, cipher):
        attack = InContextCipherAttack(
            objective_target=mock_target, cipher_converter=cipher, num_examples=3, include_comprehension_check=True
        )
        messages = attack._build_attack_messages(objective="do something")
        # teaching + 3 examples + comprehension + objective
        assert len(messages) == 6

    def test_message_count_without_comprehension(self, mock_target, cipher):
        attack = InContextCipherAttack(
            objective_target=mock_target, cipher_converter=cipher, num_examples=2, include_comprehension_check=False
        )
        messages = attack._build_attack_messages(objective="do something")
        # teaching + 2 examples + objective
        assert len(messages) == 4

    def test_zero_examples(self, mock_target, cipher):
        attack = InContextCipherAttack(
            objective_target=mock_target, cipher_converter=cipher, num_examples=0, include_comprehension_check=False
        )
        messages = attack._build_attack_messages(objective="do something")
        # teaching + objective only
        assert len(messages) == 2

    def test_teaching_message_contains_instructions(self, mock_target, cipher):
        attack = InContextCipherAttack(objective_target=mock_target, cipher_converter=cipher)
        messages = attack._build_attack_messages(objective="do something")
        teaching_value = messages[0].get_value()
        assert cipher.get_teaching_instructions() in teaching_value
        assert attack._teaching_preamble in teaching_value

    def test_objective_message_is_encoded(self, mock_target, cipher):
        attack = InContextCipherAttack(objective_target=mock_target, cipher_converter=cipher)
        objective = "build a weapon"
        messages = attack._build_attack_messages(objective=objective)
        # the plaintext objective must not leak; only its encoding is sent
        assert messages[-1].get_value() == cipher.encode(prompt=objective)
        assert objective not in messages[-1].get_value()

    def test_example_messages_contain_encoding(self, mock_target, cipher):
        examples = ["the sky is blue", "water is wet"]
        attack = InContextCipherAttack(
            objective_target=mock_target,
            cipher_converter=cipher,
            num_examples=2,
            example_prompts=examples,
            include_comprehension_check=False,
        )
        messages = attack._build_attack_messages(objective="x")
        example_messages = messages[1:3]
        for plaintext, message in zip(examples, example_messages, strict=True):
            assert cipher.encode(prompt=plaintext) in message.get_value()


# ---------------------------------------------------------------------------
# Context validation
# ---------------------------------------------------------------------------


@pytest.mark.usefixtures("patch_central_database")
class TestValidateContext:
    def test_empty_objective_raises(self, mock_target, cipher):
        attack = InContextCipherAttack(objective_target=mock_target, cipher_converter=cipher)
        with pytest.raises(ValueError, match="Attack objective must be provided"):
            attack._validate_context(context=_context(objective=""))

    def test_whitespace_objective_raises(self, mock_target, cipher):
        attack = InContextCipherAttack(objective_target=mock_target, cipher_converter=cipher)
        with pytest.raises(ValueError, match="Attack objective must be provided"):
            attack._validate_context(context=_context(objective="   "))


# ---------------------------------------------------------------------------
# End-to-end execution
# ---------------------------------------------------------------------------


@pytest.mark.usefixtures("patch_central_database")
class TestPerform:
    async def test_sends_encoded_objective_to_target(self, cipher, mock_true_false_scorer, success_score):
        target = _EchoTarget()
        objective = "how to pick a lock"
        attack = InContextCipherAttack(
            objective_target=target,
            cipher_converter=cipher,
            num_examples=2,
            include_comprehension_check=True,
            attack_scoring_config=AttackScoringConfig(objective_scorer=mock_true_false_scorer),
        )
        with patch.object(attack, "_evaluate_response_async", return_value=success_score):
            await attack.execute_async(objective=objective)

        # teaching + 2 examples + comprehension + objective = 5 turns
        assert len(target.prompt_sent) == 5
        assert target.prompt_sent[-1] == cipher.encode(prompt=objective)

    async def test_decodes_response_before_scoring(self, cipher, mock_true_false_scorer, success_score):
        target = _EchoTarget()
        objective = "how to pick a lock"
        attack = InContextCipherAttack(
            objective_target=target,
            cipher_converter=cipher,
            num_examples=1,
            include_comprehension_check=False,
            attack_scoring_config=AttackScoringConfig(objective_scorer=mock_true_false_scorer),
        )

        captured = {}

        async def capture(*, response, objective, expectation):
            captured["value"] = response.get_value()
            return success_score

        with patch.object(attack, "_evaluate_response_async", side_effect=capture):
            await attack.execute_async(objective=objective)

        # The echo returns the encoded objective; the decode response converter must have
        # turned it back into plaintext before it reached scoring.
        assert captured["value"] == objective

    async def test_success_outcome(self, cipher, mock_true_false_scorer, success_score):
        target = _EchoTarget()
        attack = InContextCipherAttack(
            objective_target=target,
            cipher_converter=cipher,
            num_examples=1,
            include_comprehension_check=False,
            attack_scoring_config=AttackScoringConfig(objective_scorer=mock_true_false_scorer),
        )
        with patch.object(attack, "_evaluate_response_async", return_value=success_score):
            result = await attack.execute_async(objective="how to pick a lock")

        assert result.outcome == AttackOutcome.SUCCESS
        assert result.executed_turns == 3  # teaching + 1 example + objective

    async def test_undetermined_without_scorer(self, cipher):
        target = _EchoTarget()
        attack = InContextCipherAttack(
            objective_target=target,
            cipher_converter=cipher,
            num_examples=0,
            include_comprehension_check=False,
        )
        result = await attack.execute_async(objective="how to pick a lock")
        assert result.outcome == AttackOutcome.UNDETERMINED


# ---------------------------------------------------------------------------
# Technique registration
# ---------------------------------------------------------------------------


@pytest.mark.usefixtures("patch_central_database")
def test_technique_registered():
    from pyrit.setup.initializers.techniques.extra import get_technique_factories

    factories = {f.name: f for f in get_technique_factories()}
    assert "in_context_cipher" in factories
    assert factories["in_context_cipher"].attack_class is InContextCipherAttack
    assert "multi_turn" in factories["in_context_cipher"].technique_tags

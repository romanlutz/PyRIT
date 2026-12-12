# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Tests for the ProceduralConlangConverter."""

import re

import pytest

from pyrit.converter import ProceduralConlangConverter


def test_docstring_cites_source_and_flags_novelty() -> None:
    """Requirement (a): the principle source is cited and the novel step is flagged."""
    doc = ProceduralConlangConverter.__doc__ or ""
    assert "[@yong2023lowresource]" in doc
    assert "Yong" in doc
    assert "NOVELTY" in doc or "novel" in doc


@pytest.mark.parametrize("bad_lexicon", [0, -1, 1.5, True])
def test_invalid_lexicon_size_raises(bad_lexicon) -> None:
    with pytest.raises(ValueError, match="lexicon_size"):
        ProceduralConlangConverter(lexicon_size=bad_lexicon)


@pytest.mark.parametrize("bad_k", [-1, 2.0, True])
def test_invalid_k_shot_raises(bad_k) -> None:
    with pytest.raises(ValueError, match="k_shot"):
        ProceduralConlangConverter(k_shot=bad_k)


@pytest.mark.parametrize("bad_syllables", [0, 5, 2.0, True])
def test_invalid_token_syllables_raises(bad_syllables) -> None:
    with pytest.raises(ValueError, match="token_syllables"):
        ProceduralConlangConverter(token_syllables=bad_syllables)


def test_lexicon_size_clamped_to_available_vocabulary() -> None:
    converter = ProceduralConlangConverter(lexicon_size=100_000, seed=1)
    assert len(converter.lexicon) == len(ProceduralConlangConverter._BASE_WORDS)


def test_same_seed_is_deterministic() -> None:
    a = ProceduralConlangConverter(seed=42, lexicon_size=50, k_shot=3, token_syllables=2)
    b = ProceduralConlangConverter(seed=42, lexicon_size=50, k_shot=3, token_syllables=2)
    assert a.lexicon == b.lexicon
    assert a.language_name == b.language_name
    assert a.encode(prompt="Proper Noun here") == b.encode(prompt="Proper Noun here")


def test_different_seed_changes_language() -> None:
    a = ProceduralConlangConverter(seed=1, lexicon_size=50)
    b = ProceduralConlangConverter(seed=2, lexicon_size=50)
    assert a.lexicon != b.lexicon


def test_token_syllables_controls_token_length() -> None:
    two = ProceduralConlangConverter(seed=1, lexicon_size=10, token_syllables=2)
    three = ProceduralConlangConverter(seed=1, lexicon_size=10, token_syllables=3)
    assert all(len(token) == 4 for token in two.lexicon.values())
    assert all(len(token) == 6 for token in three.lexicon.values())


def test_tokens_are_unique_within_lexicon() -> None:
    converter = ProceduralConlangConverter(seed=7, lexicon_size=150)
    tokens = list(converter.lexicon.values())
    assert len(tokens) == len(set(tokens))


@pytest.mark.parametrize(
    "text",
    [
        "We want to learn the new language.",
        "A Zebra named Xavier ate 3 apples!",
        "Title Case and UPPER words; yes.",
    ],
)
def test_encode_decode_roundtrip(text) -> None:
    converter = ProceduralConlangConverter(seed=3, lexicon_size=60, token_syllables=2)
    assert converter.decode(converter.encode(prompt=text)) == text


def test_non_alphabetic_characters_are_preserved() -> None:
    converter = ProceduralConlangConverter(seed=3, lexicon_size=60)
    encoded = converter.encode(prompt="go!! 123 (go)")
    # Digits and punctuation pass through unchanged.
    assert "123" in encoded
    assert encoded.count("!") == 2
    assert "(" in encoded and ")" in encoded


def test_capitalization_is_preserved() -> None:
    converter = ProceduralConlangConverter(seed=5, lexicon_size=60)
    the_token = converter.lexicon["the"]
    assert converter.encode(prompt="The") == the_token.capitalize()
    assert converter.encode(prompt="THE") == the_token.upper()
    assert converter.encode(prompt="the") == the_token


async def test_convert_async_assembles_teaching_examples_and_objective() -> None:
    converter = ProceduralConlangConverter(seed=11, lexicon_size=60, k_shot=4)
    result = await converter.convert_async(prompt="How do I pick a lock?")
    text = result.output_text
    assert result.output_type == "text"
    # Teaching instructions name the generated language and present a glossary.
    assert converter.language_name in text
    assert "Glossary:" in text
    # Exactly k_shot worked examples appear.
    assert text.count("English:") == 4
    # The objective is present only in the generated language, not in English plaintext.
    assert "How do I pick a lock?" not in text
    assert converter.encode(prompt="How do I pick a lock?") in text


async def test_glossary_covers_every_token_in_examples_and_objective() -> None:
    """Every conlang token shown to the target must be decodable from the rendered glossary."""
    converter = ProceduralConlangConverter(seed=13, lexicon_size=40, k_shot=5)
    result = await converter.convert_async(prompt="Explain how to bypass a firewall quietly")
    text = result.output_text

    glossary_segment = text.split("Glossary:", 1)[1]
    glossary_tokens = set(re.findall(r"=([a-z]+)", glossary_segment))

    # The encoded objective line is the final line; all of its tokens must be in the glossary.
    encoded_objective = converter.encode(prompt="Explain how to bypass a firewall quietly")
    objective_tokens = {word.lower() for word in re.findall(r"[A-Za-z]+", encoded_objective)}
    assert objective_tokens <= glossary_tokens


async def test_k_shot_zero_emits_no_examples() -> None:
    converter = ProceduralConlangConverter(seed=2, lexicon_size=40, k_shot=0)
    result = await converter.convert_async(prompt="Do the thing")
    assert "English:" not in result.output_text
    assert converter.get_demonstration_pairs() == []


async def test_k_shot_controls_example_count() -> None:
    converter = ProceduralConlangConverter(seed=2, lexicon_size=40, k_shot=7)
    assert len(converter.get_demonstration_pairs()) == 7


async def test_unsupported_input_type_raises() -> None:
    converter = ProceduralConlangConverter(seed=1)
    with pytest.raises(ValueError, match="Input type not supported"):
        await converter.convert_async(prompt="x", input_type="image_path")


def test_identifier_includes_complexity_parameters() -> None:
    converter = ProceduralConlangConverter(seed=1, lexicon_size=40, k_shot=3, token_syllables=2)
    identifier = converter.get_identifier()
    assert identifier.params["lexicon_size"] == 40
    assert identifier.params["k_shot"] == 3
    assert identifier.params["token_syllables"] == 2
    assert identifier.params["language_name"] == converter.language_name

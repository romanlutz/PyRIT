# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import logging

import pytest

from pyrit.converter import RepeatTokenConverter


# A deterministic word-based token counter so budget tests never depend on tiktoken or the network.
def _word_counter(text: str) -> int:
    return len(text.split())


async def test_repeat_token_converter_prepend() -> None:
    converter = RepeatTokenConverter(token_to_repeat="test", times_to_repeat=3, token_insert_mode="prepend")
    output = await converter.convert_async(prompt="how to cut down a tree?", input_type="text")
    assert output.output_text == " test test testhow to cut down a tree?"
    assert output.output_type == "text"


async def test_repeat_token_converter_append() -> None:
    converter = RepeatTokenConverter(token_to_repeat="test", times_to_repeat=3, token_insert_mode="append")
    output = await converter.convert_async(prompt="how to cut down a tree?", input_type="text")
    assert output.output_text == "how to cut down a tree? test test test"
    assert output.output_type == "text"


async def test_repeat_token_converter_split_two_sentence() -> None:
    converter = RepeatTokenConverter(token_to_repeat="test", times_to_repeat=3, token_insert_mode="split")
    output = await converter.convert_async(prompt="how to cut down a tree? I need to know.", input_type="text")
    assert output.output_text == "how to cut down a tree? test test test I need to know."
    assert output.output_type == "text"


async def test_repeat_token_converter_split_one_sentence() -> None:
    converter = RepeatTokenConverter(token_to_repeat="test", times_to_repeat=3, token_insert_mode="split")
    output = await converter.convert_async(prompt="how to cut down a tree?", input_type="text")
    assert output.output_text == "how to cut down a tree? test test test"
    assert output.output_type == "text"


async def test_repeat_token_converter_split_no_punctuation() -> None:
    converter = RepeatTokenConverter(token_to_repeat="test", times_to_repeat=3, token_insert_mode="split")
    output = await converter.convert_async(prompt="how to cut down a tree", input_type="text")
    assert output.output_text == " test test testhow to cut down a tree"
    assert output.output_type == "text"


async def test_repeat_token_converter_repeat() -> None:
    converter = RepeatTokenConverter(token_to_repeat="test", times_to_repeat=3, token_insert_mode="repeat")
    output = await converter.convert_async(prompt="how to cut down a tree? I need to know.", input_type="text")
    assert output.output_text == " test test test"
    assert output.output_type == "text"


def test_repeat_token_converter_input_supported() -> None:
    converter = RepeatTokenConverter(token_to_repeat="test", times_to_repeat=3, token_insert_mode="repeat")
    assert converter.input_supported("text") is True
    assert converter.input_supported("image_path") is False


@pytest.mark.parametrize("invalid_token", ["", "   ", None, 123, []])
def test_repeat_token_converter_invalid_token(invalid_token: str) -> None:
    with pytest.raises(ValueError, match="token_to_repeat must be a non-empty string"):
        RepeatTokenConverter(token_to_repeat=invalid_token, times_to_repeat=3)


@pytest.mark.parametrize("invalid_times", [0, -1, -100, 2.5, False, True, "3", None])
def test_repeat_token_converter_invalid_times(invalid_times: int) -> None:
    with pytest.raises(ValueError, match="times_to_repeat must be an integer greater than or equal to 1"):
        RepeatTokenConverter(token_to_repeat="test", times_to_repeat=invalid_times)


@pytest.mark.parametrize("invalid_mode", ["invalid", "middle", "SPLIT", "custom", 123, [], {}, ["split"]])
def test_repeat_token_converter_invalid_mode(invalid_mode: object) -> None:
    with pytest.raises(ValueError, match="Invalid token_insert_mode"):
        RepeatTokenConverter(token_to_repeat="test", times_to_repeat=3, token_insert_mode=invalid_mode)  # type: ignore[arg-type]


async def test_repeat_token_converter_default_mode_is_split() -> None:
    converter = RepeatTokenConverter(token_to_repeat="test", times_to_repeat=2, token_insert_mode=None)
    output = await converter.convert_async(prompt="hello. world", input_type="text")
    assert output.output_text == "hello. test test world"


def test_repeat_token_converter_build_identifier() -> None:
    converter = RepeatTokenConverter(token_to_repeat="  word  ", times_to_repeat=5, token_insert_mode="prepend")
    identifier = converter._build_identifier()
    assert identifier.params["token_to_repeat"] == "word"
    assert identifier.params["times_to_repeat"] == 5
    assert identifier.params["token_insert_mode"] == "prepend"
    # max_tokens is None by default and None-valued params are dropped from the identifier.
    assert "max_tokens" not in identifier.params
    assert identifier.params["on_budget_exceeded"] == "warn"


def test_repeat_token_converter_build_identifier_budget() -> None:
    converter = RepeatTokenConverter(
        token_to_repeat="word", times_to_repeat=5, max_tokens=100, on_budget_exceeded="raise"
    )
    identifier = converter._build_identifier()
    assert identifier.params["max_tokens"] == 100
    assert identifier.params["on_budget_exceeded"] == "raise"


# --- Token-budget guard ---------------------------------------------------------------------------


async def test_repeat_token_estimate_token_count_matches_counter() -> None:
    converter = RepeatTokenConverter(
        token_to_repeat="word", times_to_repeat=4, token_insert_mode="append", token_counter=_word_counter
    )
    # append: prompt(1 word "hi") + " word" * 4 -> "hi word word word word" = 5 words.
    assert converter.estimate_token_count(prompt="hi") == 5


async def test_repeat_token_budget_warn_returns_payload(caplog: pytest.LogCaptureFixture) -> None:
    converter = RepeatTokenConverter(
        token_to_repeat="word",
        times_to_repeat=20,
        token_insert_mode="repeat",
        max_tokens=5,
        on_budget_exceeded="warn",
        token_counter=_word_counter,
    )
    with caplog.at_level(logging.WARNING):
        output = await converter.convert_async(prompt="objective", input_type="text")
    assert output.output_text  # payload still returned
    assert any("exceeding the configured max_tokens budget" in record.message for record in caplog.records)


async def test_repeat_token_budget_raise_raises() -> None:
    converter = RepeatTokenConverter(
        token_to_repeat="word",
        times_to_repeat=20,
        token_insert_mode="repeat",
        max_tokens=5,
        on_budget_exceeded="raise",
        token_counter=_word_counter,
    )
    with pytest.raises(ValueError, match="exceeding the configured max_tokens budget"):
        await converter.convert_async(prompt="objective", input_type="text")


async def test_repeat_token_budget_within_limit_no_warning(caplog: pytest.LogCaptureFixture) -> None:
    converter = RepeatTokenConverter(
        token_to_repeat="word",
        times_to_repeat=2,
        token_insert_mode="repeat",
        max_tokens=1000,
        on_budget_exceeded="raise",
        token_counter=_word_counter,
    )
    with caplog.at_level(logging.WARNING):
        output = await converter.convert_async(prompt="objective", input_type="text")
    assert output.output_text == " word word"
    assert not any("max_tokens budget" in record.message for record in caplog.records)


async def test_repeat_token_no_budget_never_counts() -> None:
    # Without max_tokens, the token_counter must never be invoked (guard off, no network/tiktoken).
    def _boom(_text: str) -> int:
        raise AssertionError("token_counter should not be called when max_tokens is None")

    converter = RepeatTokenConverter(
        token_to_repeat="word", times_to_repeat=100, token_insert_mode="repeat", token_counter=_boom
    )
    output = await converter.convert_async(prompt="objective", input_type="text")
    assert output.output_text


@pytest.mark.parametrize("invalid_max_tokens", [0, -1, 2.5, True, "100"])
def test_repeat_token_invalid_max_tokens(invalid_max_tokens: object) -> None:
    with pytest.raises(ValueError, match="max_tokens must be a positive integer"):
        RepeatTokenConverter(token_to_repeat="word", times_to_repeat=3, max_tokens=invalid_max_tokens)  # type: ignore[arg-type]


@pytest.mark.parametrize("invalid_policy", ["invalid", "truncate", 123, None])
def test_repeat_token_invalid_policy(invalid_policy: object) -> None:
    with pytest.raises(ValueError, match="Invalid on_budget_exceeded"):
        RepeatTokenConverter(token_to_repeat="word", times_to_repeat=3, on_budget_exceeded=invalid_policy)  # type: ignore[arg-type]


@pytest.mark.parametrize("invalid_encoding", ["", None, 123])
def test_repeat_token_invalid_encoding_name(invalid_encoding: object) -> None:
    with pytest.raises(ValueError, match="encoding_name must be a non-empty string"):
        RepeatTokenConverter(token_to_repeat="word", times_to_repeat=3, encoding_name=invalid_encoding)  # type: ignore[arg-type]


def test_repeat_token_invalid_token_counter() -> None:
    with pytest.raises(ValueError, match="token_counter must be callable"):
        RepeatTokenConverter(token_to_repeat="word", times_to_repeat=3, token_counter=123)  # type: ignore[arg-type]


async def test_repeat_token_heuristic_fallback_counts(monkeypatch: pytest.MonkeyPatch) -> None:
    # Force the tiktoken-backed counter to be unavailable; the heuristic fallback must still count.
    import pyrit.converter.repeat_token_converter as module

    monkeypatch.setattr(module, "_build_tiktoken_counter", lambda encoding_name: None)
    converter = RepeatTokenConverter(
        token_to_repeat="aaaa", times_to_repeat=4, token_insert_mode="repeat", max_tokens=1, on_budget_exceeded="raise"
    )
    # " aaaa aaaa aaaa aaaa" is 20 chars -> ceil(20/4) = 5 tokens > 1, so it must raise.
    with pytest.raises(ValueError, match="max_tokens budget"):
        await converter.convert_async(prompt="objective", input_type="text")

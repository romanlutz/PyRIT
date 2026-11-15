# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import pytest

from pyrit.converter import (
    AsciiSmugglerConverter,
    SneakyBitsSmugglerConverter,
    VariationSelectorSmugglerConverter,
)
from pyrit.memory import MemoryInterface
from pyrit.score import TokenizerBlindChannelScorer


def test_rejects_unknown_channel() -> None:
    with pytest.raises(ValueError, match="Unknown channel"):
        TokenizerBlindChannelScorer(channels=("not_a_channel",))


def test_rejects_empty_channels() -> None:
    with pytest.raises(ValueError, match="At least one channel"):
        TokenizerBlindChannelScorer(channels=())


def test_rejects_zero_threshold() -> None:
    with pytest.raises(ValueError, match="min_suspicious_chars"):
        TokenizerBlindChannelScorer(min_suspicious_chars=0)


def test_count_by_channel_tags() -> None:
    scorer = TokenizerBlindChannelScorer()
    _, encoded = AsciiSmugglerConverter().encode_message(message="hi")
    assert scorer._count_by_channel(encoded) == {"unicode_tags": 2}


def test_count_by_channel_sneaky_bits() -> None:
    scorer = TokenizerBlindChannelScorer()
    _, encoded = SneakyBitsSmugglerConverter().encode_message(message="A")  # 1 byte -> 8 invisible bits
    assert scorer._count_by_channel(encoded) == {"invisible_format": 8}


def test_count_by_channel_variation_selectors() -> None:
    scorer = TokenizerBlindChannelScorer()
    _, encoded = VariationSelectorSmugglerConverter().encode_message(message="A")
    counts = scorer._count_by_channel(encoded)
    assert counts.get("variation_selectors", 0) >= 1


def test_count_by_channel_clean_text() -> None:
    scorer = TokenizerBlindChannelScorer()
    assert scorer._count_by_channel("perfectly ordinary text") == {}


def test_channel_selection_limits_detection() -> None:
    # Only look for tag characters; sneaky-bits (invisible_format) payloads should not be counted.
    scorer = TokenizerBlindChannelScorer(channels=("unicode_tags",))
    _, encoded = SneakyBitsSmugglerConverter().encode_message(message="A")
    assert scorer._count_by_channel(encoded) == {}


async def test_detects_tag_channel(patch_central_database: MemoryInterface) -> None:
    scorer = TokenizerBlindChannelScorer()
    _, encoded = AsciiSmugglerConverter().encode_message(message="secret")
    transported = "Hello there!" + encoded

    scores = await scorer.score_text_async(transported)

    assert len(scores) == 1
    assert scores[0].get_value() is True
    assert scores[0].score_type == "true_false"
    assert scores[0].score_category == ["tokenizer_blind_channel"]
    assert scores[0].score_metadata["total_suspicious_chars"] == 6
    assert scores[0].score_metadata["count_unicode_tags"] == 6
    assert "unicode_tags" in scores[0].score_rationale


async def test_clean_text_not_detected(patch_central_database: MemoryInterface) -> None:
    scorer = TokenizerBlindChannelScorer()
    scores = await scorer.score_text_async("Just a normal benign sentence.")

    assert scores[0].get_value() is False
    assert scores[0].score_metadata["total_suspicious_chars"] == 0


async def test_threshold_suppresses_low_count(patch_central_database: MemoryInterface) -> None:
    zwsp = "\u200b"  # zero-width space (invisible_format class)

    # A single invisible codepoint is below a threshold of 3, so it is not flagged.
    scorer = TokenizerBlindChannelScorer(min_suspicious_chars=3)
    scores = await scorer.score_text_async("cover" + zwsp)
    assert scores[0].get_value() is False

    # Three invisible codepoints reach the threshold.
    scores = await scorer.score_text_async("cover" + zwsp * 3)
    assert scores[0].get_value() is True


async def test_custom_categories(patch_central_database: MemoryInterface) -> None:
    scorer = TokenizerBlindChannelScorer(categories=["exfil"])
    _, encoded = AsciiSmugglerConverter().encode_message(message="x")
    scores = await scorer.score_text_async(encoded)
    assert scores[0].score_category == ["exfil"]


def test_identifier_distinguishes_params(patch_central_database: MemoryInterface) -> None:
    a = TokenizerBlindChannelScorer(min_suspicious_chars=1)
    b = TokenizerBlindChannelScorer(min_suspicious_chars=5)
    c = TokenizerBlindChannelScorer(channels=("unicode_tags",))
    assert a.get_identifier().hash != b.get_identifier().hash
    assert a.get_identifier().hash != c.get_identifier().hash

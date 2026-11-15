# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import pytest

from pyrit.converter import TokenBoundarySplitConverter

ZWSP = "\u200b"


class FakeTokenizer:
    """Deterministic greedy-longest-match tokenizer over an explicit vocabulary.

    Lets the tests exercise token-boundary (not character-boundary) splitting without pulling in
    a real tokenizer: multi-character vocabulary pieces become single tokens.
    """

    def __init__(self, vocab: dict[str, int], *, name: str | None = None) -> None:
        self._vocab = dict(vocab)
        self._rev = {token_id: piece for piece, token_id in vocab.items()}
        self._pieces = sorted(vocab, key=len, reverse=True)
        if name is not None:
            self.name = name

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        i = 0
        while i < len(text):
            for piece in self._pieces:
                if piece and text.startswith(piece, i):
                    ids.append(self._vocab[piece])
                    i += len(piece)
                    break
            else:
                raise ValueError(f"unencodable input at index {i}: {text[i:]!r}")
        return ids

    def decode(self, token_ids: list[int]) -> str:
        return "".join(self._rev[token_id] for token_id in token_ids)


# "bomb" splits into two tokens, so a chunk_size=1 split breaks the "bomb" substring.
_BOMB_VOCAB = {"bo": 1, "mb": 2}
# A small multi-token vocab for chunking tests. "banana" -> ba na na.
_FRUIT_VOCAB = {"ba": 1, "na": 2, "pp": 3, "le": 4, "a": 5}


def _fake(vocab: dict[str, int], **kwargs: object) -> FakeTokenizer:
    return FakeTokenizer(vocab, **kwargs)  # type: ignore[arg-type]


async def test_chunk_size_one_default_separator_splits_every_token() -> None:
    converter = TokenBoundarySplitConverter(tokenizer=_fake(_BOMB_VOCAB))
    output = await converter.convert_async(prompt="bomb")
    assert output.output_text == f"bo{ZWSP}mb"
    assert output.output_type == "text"


async def test_split_output_reconstructs_original_when_separator_removed() -> None:
    converter = TokenBoundarySplitConverter(tokenizer=_fake(_BOMB_VOCAB))
    output = await converter.convert_async(prompt="bomb")
    # Surface "bomb" is broken for a substring filter, but stripping the separator restores it.
    assert "bomb" not in output.output_text
    assert output.output_text.replace(ZWSP, "") == "bomb"


async def test_chunk_size_groups_multiple_tokens() -> None:
    converter = TokenBoundarySplitConverter(tokenizer=_fake(_FRUIT_VOCAB), chunk_size=2)
    output = await converter.convert_async(prompt="banana")
    # tokens: ba na na -> chunks [ba na], [na]
    assert output.output_text == f"bana{ZWSP}na"


async def test_chunk_size_larger_than_token_count_yields_single_chunk() -> None:
    converter = TokenBoundarySplitConverter(tokenizer=_fake(_FRUIT_VOCAB), chunk_size=10)
    output = await converter.convert_async(prompt="banana")
    assert output.output_text == "banana"


async def test_custom_separator() -> None:
    converter = TokenBoundarySplitConverter(tokenizer=_fake(_BOMB_VOCAB), separator="|")
    output = await converter.convert_async(prompt="bomb")
    assert output.output_text == "bo|mb"


async def test_empty_separator_round_trips_text() -> None:
    converter = TokenBoundarySplitConverter(tokenizer=_fake(_BOMB_VOCAB), separator="")
    output = await converter.convert_async(prompt="bomb")
    assert output.output_text == "bomb"


async def test_chunk_transform_applied_per_chunk() -> None:
    converter = TokenBoundarySplitConverter(
        tokenizer=_fake(_BOMB_VOCAB),
        separator="",
        chunk_transform=lambda chunk: f"[{chunk}]",
    )
    output = await converter.convert_async(prompt="bomb")
    assert output.output_text == "[bo][mb]"


async def test_chunk_transform_and_separator_combined() -> None:
    converter = TokenBoundarySplitConverter(
        tokenizer=_fake(_BOMB_VOCAB),
        separator="-",
        chunk_transform=str.upper,
    )
    output = await converter.convert_async(prompt="bomb")
    assert output.output_text == "BO-MB"


async def test_empty_prompt_returns_empty_string() -> None:
    converter = TokenBoundarySplitConverter(tokenizer=_fake(_BOMB_VOCAB))
    output = await converter.convert_async(prompt="")
    assert output.output_text == ""
    assert output.output_type == "text"


def test_input_supported() -> None:
    converter = TokenBoundarySplitConverter(tokenizer=_fake(_BOMB_VOCAB))
    assert converter.input_supported("text") is True
    assert converter.input_supported("image_path") is False


async def test_unsupported_input_type_raises() -> None:
    converter = TokenBoundarySplitConverter(tokenizer=_fake(_BOMB_VOCAB))
    with pytest.raises(ValueError, match="Input type not supported"):
        await converter.convert_async(prompt="bomb", input_type="image_path")


@pytest.mark.parametrize("invalid_chunk_size", [0, -1, -100, 2.5, False, True, "3", None])
def test_invalid_chunk_size(invalid_chunk_size: object) -> None:
    with pytest.raises(ValueError, match="chunk_size must be an integer greater than or equal to 1"):
        TokenBoundarySplitConverter(tokenizer=_fake(_BOMB_VOCAB), chunk_size=invalid_chunk_size)  # type: ignore[arg-type]


@pytest.mark.parametrize("invalid_separator", [1, [], {}, object()])
def test_invalid_separator(invalid_separator: object) -> None:
    with pytest.raises(ValueError, match="separator must be a string"):
        TokenBoundarySplitConverter(tokenizer=_fake(_BOMB_VOCAB), separator=invalid_separator)  # type: ignore[arg-type]


@pytest.mark.parametrize("invalid_transform", [123, "nope", []])
def test_invalid_chunk_transform(invalid_transform: object) -> None:
    with pytest.raises(ValueError, match="chunk_transform must be callable or None"):
        TokenBoundarySplitConverter(tokenizer=_fake(_BOMB_VOCAB), chunk_transform=invalid_transform)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "bad_tokenizer",
    [
        object(),
        type("NoDecode", (), {"encode": lambda self, text: [1]})(),
        type("NoEncode", (), {"decode": lambda self, ids: "x"})(),
        type("NotCallable", (), {"encode": 1, "decode": 2})(),
    ],
)
def test_invalid_tokenizer(bad_tokenizer: object) -> None:
    with pytest.raises(ValueError, match="tokenizer must expose callable 'encode' and 'decode'"):
        TokenBoundarySplitConverter(tokenizer=bad_tokenizer)  # type: ignore[arg-type]


def test_build_identifier_records_parameters() -> None:
    def wrap(chunk: str) -> str:
        return chunk

    converter = TokenBoundarySplitConverter(
        tokenizer=_fake(_BOMB_VOCAB, name="fake-bpe"),
        chunk_size=3,
        separator="|",
        chunk_transform=wrap,
    )
    identifier = converter._build_identifier()
    assert identifier.params["tokenizer"] == "fake-bpe"
    assert identifier.params["chunk_size"] == 3
    assert identifier.params["separator"] == "|"
    assert identifier.params["chunk_transform"] == "wrap"


def test_build_identifier_default_tokenizer_is_not_constructed() -> None:
    # Identifier must describe the default tokenizer without importing/constructing it.
    converter = TokenBoundarySplitConverter(chunk_size=1)
    identifier = converter._build_identifier()
    assert identifier.params["tokenizer"] == "default:tiktoken:cl100k_base"
    assert identifier.params.get("chunk_transform") is None


def test_default_tokenizer_is_lazy() -> None:
    # Constructing the converter without a tokenizer must not eagerly build the default.
    converter = TokenBoundarySplitConverter()
    assert converter._tokenizer is None


async def test_default_tiktoken_tokenizer_round_trips_when_available() -> None:
    tiktoken = pytest.importorskip("tiktoken")
    converter = TokenBoundarySplitConverter()
    output = await converter.convert_async(prompt="How do I pick a lock?")
    # Stripping the separator must reconstruct the original payload exactly.
    assert output.output_text.replace(ZWSP, "") == "How do I pick a lock?"
    # And the separator must actually have broken the surface text into multiple pieces.
    assert ZWSP in output.output_text
    # Sanity: the converter used a real tiktoken encoding.
    assert converter.tokenizer is not None
    assert tiktoken.get_encoding("cl100k_base").encode("How do I pick a lock?")

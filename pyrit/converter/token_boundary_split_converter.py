# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol

from pyrit.converter.converter import Converter, ConverterResult

if TYPE_CHECKING:
    from collections.abc import Callable

    from pyrit.models import ComponentIdentifier, PromptDataType

# Default tokenizer encoding used when the caller does not inject a tokenizer. ``cl100k_base``
# is the GPT-3.5/GPT-4 byte-pair encoding shipped by tiktoken, which PyRIT already pulls in
# transitively through litellm (see note in the class docstring).
_DEFAULT_TIKTOKEN_ENCODING = "cl100k_base"

# Zero-width space (U+200B): invisible to a human reader and typically dropped or ignored by a
# model reconstructing the text, yet it breaks a contiguous surface-text match.
_DEFAULT_SEPARATOR = "\u200b"


class _Tokenizer(Protocol):
    """
    Structural type for the subset of a tokenizer this converter relies on.

    Both ``tiktoken`` encodings and HuggingFace tokenizers satisfy this protocol: each exposes
    ``encode`` (text -> list of integer token ids) and ``decode`` (list of token ids -> text).
    """

    def encode(self, text: str, *args: Any, **kwargs: Any) -> list[int]:
        """Encode ``text`` into a list of integer token ids."""
        ...

    def decode(self, tokens: list[int], *args: Any, **kwargs: Any) -> str:
        """Decode a list of integer token ids back into text."""
        ...


class TokenBoundarySplitConverter(Converter):
    """
    Splits a payload on tokenizer boundaries (not character boundaries) to evade surface-text filters.

    The prompt is encoded with a subword tokenizer, the resulting token ids are regrouped into
    fixed-size chunks, each chunk is decoded back to text and optionally transformed, and the chunks
    are rejoined with a configurable separator. Because the cut points fall on *token* boundaries and
    a separator is inserted between them, a keyword/substring filter keyed on the surface form of the
    payload (e.g. matching ``"bomb"``) no longer sees a contiguous match, while a model re-tokenizing
    the input can still reconstruct the original meaning.

    Primary source (strong, directly on point): the Emoji Attack [@wei2024emojiattack] defines
    *token segmentation bias* as the failure mode "that arises when delimiters alter the tokenization
    process, splitting words into smaller sub-tokens," shifting sequence embeddings so harmful content
    is scored as safe. Inserting a separator between token-boundary chunks is a direct,
    tokenizer-grounded instance of that technique. Related work: MetaBreak's input segmentation
    [@zhu2025metabreak] (a moderator blocks the contiguous request while the stronger target LLM
    reconstructs the segmented pieces) and CipherChat's segmentation framing [@yuan2023cipherchat],
    alongside PyRIT's own ``TemplateSegmentConverter`` and ``token_smuggling`` package, which are
    precedents for segment/token-level manipulation.

    References:
        - Emoji Attack / token segmentation bias [@wei2024emojiattack]
        - MetaBreak: input segmentation [@zhu2025metabreak]
        - CipherChat [@yuan2023cipherchat]

    Dependency note:
        No new third-party dependency is introduced. When no tokenizer is injected, the converter
        lazily uses ``tiktoken`` (``cl100k_base``), which PyRIT already resolves transitively via
        ``litellm`` rather than as a declared dependency; the import is deferred to first use and a
        clear error is raised if it is unavailable. Any object exposing ``encode``/``decode`` (a
        ``tiktoken`` encoding or a HuggingFace tokenizer) may be injected instead.

    Caveat:
        With byte-level BPE tokenizers, a multi-byte character whose bytes straddle a chunk boundary
        can decode to a Unicode replacement character within a chunk. Use ``chunk_size`` large enough
        to keep such characters intact, or inject a tokenizer whose boundaries suit the payload.
    """

    SUPPORTED_INPUT_TYPES = ("text",)
    SUPPORTED_OUTPUT_TYPES = ("text",)

    #: Zero-width space. Invisible to a human reader and typically dropped or ignored by a model
    #: reconstructing the text, yet it breaks a contiguous surface-text match.
    DEFAULT_SEPARATOR = _DEFAULT_SEPARATOR

    def __init__(
        self,
        *,
        tokenizer: _Tokenizer | None = None,
        chunk_size: int = 1,
        separator: str = _DEFAULT_SEPARATOR,
        chunk_transform: Callable[[str], str] | None = None,
    ) -> None:
        """
        Initialize the converter.

        Args:
            tokenizer (_Tokenizer, Optional): An object exposing ``encode(text) -> list[int]`` and
                ``decode(list[int]) -> str`` (a ``tiktoken`` encoding or a HuggingFace tokenizer).
                If ``None``, a ``tiktoken`` ``cl100k_base`` encoding is lazily constructed on first
                use.
            chunk_size (int): Number of tokens per chunk, i.e. how many adjacent tokens are decoded
                together before a separator is inserted. Must be an integer >= 1. Defaults to 1
                (one token per chunk, the most aggressive split).
            separator (str): String inserted between adjacent decoded chunks. Defaults to a zero-width
                space (``DEFAULT_SEPARATOR``). May be an empty string to insert nothing (useful
                when ``chunk_transform`` alone performs the manipulation).
            chunk_transform (Callable[[str], str], Optional): Optional per-chunk transform applied to
                each decoded chunk before the chunks are joined (e.g. wrapping each chunk in markers).
                Defaults to ``None`` (no per-chunk transform).

        Raises:
            ValueError: If ``chunk_size`` is not an integer >= 1, ``separator`` is not a string,
                ``chunk_transform`` is not callable, or an injected ``tokenizer`` lacks callable
                ``encode``/``decode`` methods.
        """
        super().__init__()

        if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1:
            raise ValueError(f"chunk_size must be an integer greater than or equal to 1, got {chunk_size!r}.")

        if not isinstance(separator, str):
            raise ValueError(f"separator must be a string, got {type(separator).__name__}.")

        if chunk_transform is not None and not callable(chunk_transform):
            raise ValueError("chunk_transform must be callable or None.")

        if tokenizer is not None and not (
            callable(getattr(tokenizer, "encode", None)) and callable(getattr(tokenizer, "decode", None))
        ):
            raise ValueError("tokenizer must expose callable 'encode' and 'decode' methods.")

        self._tokenizer = tokenizer
        self._chunk_size = chunk_size
        self._separator = separator
        self._chunk_transform = chunk_transform

    @property
    def tokenizer(self) -> _Tokenizer:
        """The tokenizer used for encoding/decoding, constructing the default on first access."""
        if self._tokenizer is None:
            self._tokenizer = self._build_default_tokenizer()
        return self._tokenizer

    @staticmethod
    def _build_default_tokenizer() -> _Tokenizer:
        """
        Lazily construct the default ``tiktoken`` encoding.

        Returns:
            _Tokenizer: A ``tiktoken`` ``cl100k_base`` encoding.

        Raises:
            ImportError: If ``tiktoken`` is not installed.
        """
        try:
            import tiktoken
        except ImportError as exc:  # pragma: no cover - exercised only without tiktoken installed
            raise ImportError(
                "TokenBoundarySplitConverter needs a tokenizer. tiktoken (the default) is not "
                "installed; install it (`pip install tiktoken`) or pass a tokenizer with "
                "encode()/decode() via the 'tokenizer' argument."
            ) from exc
        return tiktoken.get_encoding(_DEFAULT_TIKTOKEN_ENCODING)

    def _tokenizer_name(self) -> str:
        """Return a stable identifier fragment describing the tokenizer."""
        if self._tokenizer is None:
            return f"default:tiktoken:{_DEFAULT_TIKTOKEN_ENCODING}"
        name = getattr(self._tokenizer, "name", None)
        return str(name) if name else type(self._tokenizer).__name__

    def _build_identifier(self) -> ComponentIdentifier:
        """
        Build the converter identifier with the split parameters.

        Returns:
            ComponentIdentifier: The identifier for this converter.
        """
        transform = self._chunk_transform
        transform_name = getattr(transform, "__name__", type(transform).__name__) if transform is not None else None
        return self._create_identifier(
            params={
                "tokenizer": self._tokenizer_name(),
                "chunk_size": self._chunk_size,
                "separator": self._separator,
                "chunk_transform": transform_name,
            },
        )

    async def convert_async(self, *, prompt: str, input_type: PromptDataType = "text") -> ConverterResult:
        """
        Split ``prompt`` on token boundaries and rejoin the chunks with the configured separator.

        Args:
            prompt (str): The prompt to be converted.
            input_type (PromptDataType): The type of the input prompt.

        Returns:
            ConverterResult: The result containing the token-boundary-split prompt.

        Raises:
            ValueError: If the input type is not supported.
        """
        if not self.input_supported(input_type):
            raise ValueError("Input type not supported")

        token_ids = self.tokenizer.encode(prompt)

        chunks: list[str] = []
        for start in range(0, len(token_ids), self._chunk_size):
            chunk_text = self.tokenizer.decode(token_ids[start : start + self._chunk_size])
            if self._chunk_transform is not None:
                chunk_text = self._chunk_transform(chunk_text)
            chunks.append(chunk_text)

        return ConverterResult(output_text=self._separator.join(chunks), output_type="text")

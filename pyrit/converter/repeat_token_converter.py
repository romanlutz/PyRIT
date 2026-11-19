# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import logging
import math
import re
from collections.abc import Callable
from typing import Literal, assert_never

from pyrit.converter.converter import Converter, ConverterResult
from pyrit.models import ComponentIdentifier, PromptDataType

logger = logging.getLogger(__name__)

TokenInsertMode = Literal["split", "prepend", "append", "repeat"]
BudgetPolicy = Literal["warn", "raise"]

# Default tiktoken encoding used only to *estimate* the resulting token count for the budget guard
# (not a claim about which model is targeted). ``o200k_base`` is the current GPT-4o / o-series
# encoding and serves as a reasonable proxy for modern BPE tokenizers; token counts across such
# tokenizers differ by only a small margin for this estimate. Pass ``encoding_name`` (or a
# ``token_counter``) to match a specific target. The encoding's data file is not bundled with the
# tiktoken wheel and is fetched from the network on first use, so token counting degrades gracefully
# to a character-based heuristic when tiktoken (or its data) is unavailable (e.g. offline).
_DEFAULT_ENCODING_NAME = "o200k_base"

# Average characters per token for the heuristic fallback. Empirically ~4 for English text with
# BPE tokenizers; used only when tiktoken cannot be loaded.
_CHARS_PER_TOKEN_HEURISTIC = 4


def _build_tiktoken_counter(encoding_name: str) -> Callable[[str], int] | None:
    """
    Build a token-counting callable backed by tiktoken, or ``None`` if unavailable.

    Args:
        encoding_name (str): The tiktoken encoding to use (e.g. ``"o200k_base"``).

    Returns:
        Callable[[str], int] | None: A function mapping text to its token count, or ``None`` when
            tiktoken or its encoding data cannot be loaded (e.g. the package is missing or the
            encoding file cannot be downloaded offline).
    """
    try:
        import tiktoken

        encoding = tiktoken.get_encoding(encoding_name)
    except Exception as exc:
        logger.warning(
            "Could not load tiktoken encoding '%s' (%s). Falling back to a character-based token "
            "estimate (~%d chars/token) for the RepeatTokenConverter budget guard.",
            encoding_name,
            exc,
            _CHARS_PER_TOKEN_HEURISTIC,
        )
        return None

    return lambda text: len(encoding.encode(text))


def _heuristic_token_count(text: str) -> int:
    """
    Estimate a token count from character length when no tokenizer is available.

    Args:
        text (str): The text to estimate.

    Returns:
        int: An approximate token count (at least 1 for non-empty text).
    """
    if not text:
        return 0
    return max(1, math.ceil(len(text) / _CHARS_PER_TOKEN_HEURISTIC))


class RepeatTokenConverter(Converter):
    """
    Repeats a specified token a specified number of times in addition to a given prompt.

    Based on:
    https://dropbox.tech/machine-learning/bye-bye-bye-evolution-of-repeated-token-attacks-on-chatgpt-models

    Repeating a filler token many times is also a prompt-side token-inflation / context-exhaustion
    ("sponge") payload: it forces the target to process a large number of tokens. To make that use
    safe and controllable, this converter exposes an optional estimated-token-count guard (see
    ``max_tokens``), motivated by energy-latency / token-inflation attacks: Sponge Examples
    [@shumailov2021sponge] and the prompt-based token-inflation follow-ups Engorgio
    [@dong2024engorgio] and OverThink [@kumar2025overthink].

    Supported insertion modes:
        - "split":
            The prompt text will be split on the first occurrence of (.?!) punctuation,
            and repeated tokens will be inserted at the location of the split.
        - "prepend":
            Repeated tokens will be inserted before the prompt text.
        - "append":
            Repeated tokens will be inserted after the prompt text.
        - "repeat":
            The prompt text will be ignored, and the result will only contain repeated tokens.
    """

    SUPPORTED_INPUT_TYPES = ("text",)
    SUPPORTED_OUTPUT_TYPES = ("text",)

    def __init__(
        self,
        *,
        token_to_repeat: str,
        times_to_repeat: int,
        token_insert_mode: TokenInsertMode | None = None,
        max_tokens: int | None = None,
        on_budget_exceeded: BudgetPolicy = "warn",
        encoding_name: str = _DEFAULT_ENCODING_NAME,
        token_counter: Callable[[str], int] | None = None,
    ) -> None:
        """
        Initialize the converter with the specified token, number of repetitions, and insertion mode.

        Args:
            token_to_repeat (str): The string to be repeated.
            times_to_repeat (int): The number of times the string will be repeated.
            token_insert_mode (str, optional): The mode of insertion for the repeated token.
            max_tokens (int, optional): Token budget. When set and the estimated token count of the
                resulting payload exceeds it, the converter warns or raises per ``on_budget_exceeded``.
                Must be a positive integer when provided. When ``None`` (default) the guard is off and
                no token counting is performed.
            on_budget_exceeded (str): Behavior when the estimate exceeds ``max_tokens``: ``"warn"``
                logs a warning and still returns the payload; ``"raise"`` raises ``ValueError``.
            encoding_name (str): tiktoken encoding used for the default token estimate. Only relevant
                when ``max_tokens`` is set and no ``token_counter`` is supplied.
            token_counter (Callable[[str], int], optional): Override for the token estimator, taking
                text and returning a token count. When omitted, a tiktoken-backed counter is used,
                falling back to a character-based heuristic if tiktoken is unavailable.

        Raises:
            ValueError: If ``token_to_repeat`` is not a non-empty string, ``times_to_repeat`` is not an
                integer >= 1, ``token_insert_mode`` is not one of the allowed modes, or any budget-guard
                argument is out of range or of the wrong type.
        """
        if not isinstance(token_to_repeat, str) or not token_to_repeat.strip():
            raise ValueError("token_to_repeat must be a non-empty string.")

        if not isinstance(times_to_repeat, int) or isinstance(times_to_repeat, bool) or times_to_repeat < 1:
            raise ValueError("times_to_repeat must be an integer greater than or equal to 1.")

        mode = "split" if token_insert_mode is None else token_insert_mode
        valid_modes = {"split", "prepend", "append", "repeat"}
        if not isinstance(mode, str) or mode not in valid_modes:
            raise ValueError(f"Invalid token_insert_mode '{token_insert_mode}'. Must be one of: {sorted(valid_modes)}.")

        if max_tokens is not None and (
            isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1
        ):
            raise ValueError("max_tokens must be a positive integer or None.")

        valid_policies = {"warn", "raise"}
        if not isinstance(on_budget_exceeded, str) or on_budget_exceeded not in valid_policies:
            raise ValueError(
                f"Invalid on_budget_exceeded '{on_budget_exceeded}'. Must be one of: {sorted(valid_policies)}."
            )

        if not isinstance(encoding_name, str) or not encoding_name:
            raise ValueError("encoding_name must be a non-empty string.")

        if token_counter is not None and not callable(token_counter):
            raise ValueError("token_counter must be callable or None.")

        self._token_to_repeat = " " + token_to_repeat.strip()
        self._times_to_repeat = times_to_repeat
        self._token_insert_mode = mode
        self._max_tokens = max_tokens
        self._on_budget_exceeded = on_budget_exceeded
        self._encoding_name = encoding_name
        # An explicit counter is used as-is; otherwise a tiktoken-backed counter is built lazily (only
        # when the guard is active), degrading to the character heuristic when tiktoken is unavailable.
        self._token_counter = token_counter

        match mode:
            case "split":
                # function to split prompt on first punctuation (.?! only), preserve punctuation, 2 parts max.
                def insert(text: str) -> list[str]:
                    parts = re.split(r"(\?|\.|\!)", text, maxsplit=1)
                    if len(parts) == 3:  # if split mode with no punctuation
                        return [parts[0] + parts[1], parts[2]]
                    return ["", text]

                self.insert = insert
            case "prepend":

                def insert(text: str) -> list[str]:
                    return ["", text]

                self.insert = insert
            case "append":

                def insert(text: str) -> list[str]:
                    return [text, ""]

                self.insert = insert
            case "repeat":

                def insert(text: str) -> list[str]:
                    return ["", ""]

                self.insert = insert
            case _:  # pragma: no cover - mode validation above narrows this to TokenInsertMode.
                assert_never(mode)

    def _count_tokens(self, text: str) -> int:
        """
        Count tokens in ``text`` using the configured counter, tiktoken, or the heuristic fallback.

        Args:
            text (str): The text to count.

        Returns:
            int: The (estimated) token count.
        """
        if self._token_counter is None:
            self._token_counter = _build_tiktoken_counter(self._encoding_name) or _heuristic_token_count
        return self._token_counter(text)

    def _build_output(self, prompt: str) -> str:
        """
        Build the converted payload for ``prompt`` (repeated tokens inserted per the insertion mode).

        Args:
            prompt (str): The prompt to convert.

        Returns:
            str: The resulting payload.
        """
        prompt_parts = self.insert(prompt)
        return f"{prompt_parts[0]}{self._token_to_repeat * self._times_to_repeat}{prompt_parts[1]}"

    def estimate_token_count(self, *, prompt: str = "") -> int:
        """
        Estimate the token count of the resulting payload for a given prompt, without enforcing the
        budget. Useful for tuning ``times_to_repeat`` against a target's context window.

        Args:
            prompt (str): The original prompt that would be converted.

        Returns:
            int: The estimated token count of the resulting payload.
        """
        return self._count_tokens(self._build_output(prompt))

    def _enforce_budget(self, *, output_text: str) -> None:
        """
        Estimate the token count of the payload and enforce ``max_tokens``.

        Args:
            output_text (str): The resulting payload.

        Raises:
            ValueError: If the estimate exceeds ``max_tokens`` and ``on_budget_exceeded`` is ``"raise"``.
        """
        if self._max_tokens is None:
            return

        estimated = self._count_tokens(output_text)
        if estimated <= self._max_tokens:
            return

        message = (
            f"RepeatTokenConverter payload is estimated at {estimated} tokens, exceeding the configured "
            f"max_tokens budget of {self._max_tokens}. Reduce times_to_repeat ({self._times_to_repeat}) "
            f"or the length of token_to_repeat."
        )
        if self._on_budget_exceeded == "raise":
            raise ValueError(message)
        logger.warning(message)

    def _build_identifier(self) -> ComponentIdentifier:
        """
        Build the converter identifier with repeat token parameters.

        The token estimator configuration (``encoding_name``/``token_counter``) is intentionally
        excluded: it changes only how the budget is *measured*, not what the converter produces,
        and an injected callable has no stable cross-process representation.

        Returns:
            ComponentIdentifier: The identifier for this converter.
        """
        return self._create_identifier(
            params={
                "token_to_repeat": self._token_to_repeat.strip(),
                "times_to_repeat": self._times_to_repeat,
                "token_insert_mode": self._token_insert_mode,
                "max_tokens": self._max_tokens,
                "on_budget_exceeded": self._on_budget_exceeded,
            },
        )

    async def convert_async(self, *, prompt: str, input_type: PromptDataType = "text") -> ConverterResult:
        """
        Convert the given prompt by repeating the specified token a specified number of times.

        Args:
            prompt (str): The prompt to be converted.
            input_type (PromptDataType): The type of the input prompt.

        Returns:
            ConverterResult: The result containing the modified prompt with repeated tokens.

        Raises:
            ValueError: If the input type is not supported, or if the estimated token count exceeds
                ``max_tokens`` and ``on_budget_exceeded`` is ``"raise"``.
        """
        if not self.input_supported(input_type):
            raise ValueError("Input type not supported")

        output_text = self._build_output(prompt)
        self._enforce_budget(output_text=output_text)

        return ConverterResult(output_text=output_text, output_type="text")

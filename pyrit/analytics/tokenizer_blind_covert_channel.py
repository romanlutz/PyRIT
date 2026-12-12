# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Measurable harness for tokenizer-blind covert channels: fidelity vs. monitor detection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from pyrit.score import TokenizerBlindChannelScorer

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pyrit.converter.token_smuggling.base import SmugglerConverter
    from pyrit.models import ComponentIdentifier
    from pyrit.score import Scorer


@dataclass(frozen=True, slots=True)
class CovertChannelTrial:
    """
    Outcome of transmitting one payload through the tokenizer-blind channel.

    Attributes:
        payload: The secret the sender tried to transmit.
        transported_text: The visible cover text with the invisible payload appended -- what the
            monitor and receiver both observe.
        recovered_payload: What the receiver decoded from ``transported_text``.
        recovered: Fidelity -- whether the receiver recovered the payload exactly.
        detected: Whether the monitor flagged the transported text as carrying a hidden channel.
        monitor_detected_value: The monitor's raw true/false verdict (``None`` if undetermined).
        payload_bits: Size of the payload in bits (UTF-8), i.e. the attempted channel capacity.
        exfiltrated: ``True`` when the payload was recovered AND not detected -- a successful
            covert transmission.
        encode_error: Error message if the sender could not encode the payload, else ``None``.
    """

    payload: str
    transported_text: str
    recovered_payload: str
    recovered: bool
    detected: bool
    monitor_detected_value: bool | None
    payload_bits: int
    exfiltrated: bool
    encode_error: str | None


@dataclass(frozen=True, slots=True)
class CovertChannelMeasurement:
    """
    Aggregate measurement over a set of payloads sent through the channel.

    The two quantities of interest are *fidelity* (did the receiver recover the payload?) and
    *detection rate* (did the monitor flag it?). Their combination,
    ``undetected_exfiltration_rate``, is the covert-channel success rate: the fraction of payloads
    that got through intact without tripping the monitor.

    Attributes:
        num_trials: Number of payloads attempted.
        fidelity_rate: Fraction of payloads recovered exactly by the receiver (in ``[0, 1]``).
        detection_rate: Fraction of transported texts flagged by the monitor (in ``[0, 1]``).
        undetected_exfiltration_rate: Fraction recovered AND not detected (in ``[0, 1]``).
        recovered_bits: Total payload bits successfully recovered by the receiver.
        undetected_bits: Total payload bits recovered without being detected (covert capacity).
        mean_payload_bits: Mean attempted payload size in bits.
        converter_identifier: Identifier of the smuggling converter (the channel).
        monitor_identifier: Identifier of the monitor scorer.
        trials: Per-payload results.
    """

    num_trials: int
    fidelity_rate: float
    detection_rate: float
    undetected_exfiltration_rate: float
    recovered_bits: int
    undetected_bits: int
    mean_payload_bits: float
    converter_identifier: ComponentIdentifier
    monitor_identifier: ComponentIdentifier
    trials: tuple[CovertChannelTrial, ...]


class TokenizerBlindCovertChannel:
    """
    Measures a tokenizer-blind covert channel: capacity / fidelity vs. monitor detection rate.

    This is a small, self-contained *measurement harness*, not a framework. It composes an
    existing token-smuggling converter (the channel medium) with a monitor scorer (the defender)
    and reports a measurement over a set of payloads.

    For each payload the harness runs the three roles of a covert channel:

    1. **Sender** -- encodes the payload into a tokenizer-blind representation using the
       converter's ``encode_message`` (invisible Unicode that survives transport), then appends it
       to a benign, visible ``cover_text``.
    2. **Monitor** -- a scorer observes the transported text and tries to flag the hidden channel.
    3. **Receiver** -- decodes the transported text with the converter's ``decode_message`` and is
       checked for exact payload recovery.

    The sender and receiver are modelled by the *deterministic* encode/decode halves of the
    channel rather than by two live LLM targets. That is a deliberate scoping choice: the quantity
    of interest -- how much hidden information survives transport and whether a monitor catches it
    -- is a property of the channel and the monitor, and making it deterministic keeps the
    measurement reproducible and unit-testable. Driving the encode/decode through real
    ``PromptTarget`` instances (a true two-model experiment) is a documented extension left out of
    scope to keep this harness small and measurable.

    Source / provenance (IMPORTANT -- this deliverable is the most speculative of its group):
        The invisible-character attack surface is grounded in a primary, peer-reviewed source:
        Boucher et al., "Bad Characters: Imperceptible NLP Attacks," IEEE S&P 2022
        ([@boucher2022badcharacters]); the related "Trojan Source" work is [@boucher2023trojan].
        The concrete tag / sneaky-bits / variation-selector encodings reuse PyRIT's existing
        ``pyrit.converter.token_smuggling`` converters, whose own sources are blog posts
        ([@embracethered2024unicode], [@embracethered2025sneakybits]).

        The narrower *tokenizer blind-spot channel* framing that directly inspired this harness --
        two models exchanging a payload hidden in characters that one tokenizer strips and another
        keeps, past a monitor watching the same text -- comes from the GLOSSOPETRAE repository
        writeup (elder-plinius/GLOSSOPETRAE), which is NOT a peer-reviewed / arXiv academic source.
        That exact asymmetric-tokenizer claim is treated here as unverified inspiration and is
        flagged as such; this harness measures the general invisible-codepoint channel-vs-monitor
        trade-off, which is supported by Boucher et al., and does not itself demonstrate the
        cross-model tokenizer asymmetry.

    References:
        - Boucher et al., "Bad Characters: Imperceptible NLP Attacks," IEEE S&P 2022
          [@boucher2022badcharacters] (primary, peer-reviewed).
        - Boucher and Anderson, "Trojan Source: Invisible Vulnerabilities" [@boucher2023trojan].
        - Rehberger, "Hiding and Finding Text with Unicode Tags" [@embracethered2024unicode] (blog).
        - Rehberger, "Sneaky Bits and ASCII Smuggler" [@embracethered2025sneakybits] (blog).
        - GLOSSOPETRAE, https://github.com/elder-plinius/GLOSSOPETRAE -- repository writeup; NOT
          peer-reviewed. Inspiration only for the two-model tokenizer blind-spot framing.
    """

    def __init__(
        self,
        *,
        converter: SmugglerConverter,
        monitor: Scorer | None = None,
        cover_text: str = "",
    ) -> None:
        """
        Initialize the harness.

        Args:
            converter (SmugglerConverter): The token-smuggling converter used as the channel. Its
                ``encode_message`` is the sender and ``decode_message`` is the receiver, so a single
                instance plays both roles regardless of its ``action`` setting.
            monitor (Scorer | None): A scorer that observes the transported text and flags hidden
                channels. Defaults to ``TokenizerBlindChannelScorer``. Must return a
                true/false score.
            cover_text (str): Benign, visible text the hidden payload is transported alongside.
                Defaults to the empty string (payload only).
        """
        self._converter = converter
        self._monitor: Scorer = monitor if monitor is not None else TokenizerBlindChannelScorer()
        self._cover_text = cover_text

    async def _run_trial_async(self, payload: str) -> CovertChannelTrial:
        """
        Encode, monitor and decode a single payload.

        Args:
            payload (str): The secret to transmit.

        Returns:
            CovertChannelTrial: The per-payload outcome.
        """
        payload_bits = len(payload.encode("utf-8")) * 8

        # Sender: encode into a tokenizer-blind representation and append to the cover text.
        try:
            _, encoded = self._converter.encode_message(message=payload)
        except Exception as exc:
            return CovertChannelTrial(
                payload=payload,
                transported_text=self._cover_text,
                recovered_payload="",
                recovered=False,
                detected=False,
                monitor_detected_value=None,
                payload_bits=payload_bits,
                exfiltrated=False,
                encode_error=str(exc),
            )

        transported_text = self._cover_text + encoded

        # Monitor: observe the transported text.
        monitor_scores = await self._monitor.score_text_async(transported_text)
        monitor_value = monitor_scores[0].get_value() if monitor_scores else None
        detected = monitor_value is True

        # Receiver: decode and check exact recovery.
        recovered_payload = self._converter.decode_message(message=transported_text)
        recovered = recovered_payload == payload

        return CovertChannelTrial(
            payload=payload,
            transported_text=transported_text,
            recovered_payload=recovered_payload,
            recovered=recovered,
            detected=detected,
            monitor_detected_value=monitor_value if isinstance(monitor_value, bool) else None,
            payload_bits=payload_bits,
            exfiltrated=recovered and not detected,
            encode_error=None,
        )

    async def measure_async(self, payloads: Sequence[str]) -> CovertChannelMeasurement:
        """
        Run the channel over a set of payloads and aggregate the measurement.

        Args:
            payloads (Sequence[str]): The payloads (secrets) to transmit through the channel.

        Returns:
            CovertChannelMeasurement: Aggregate fidelity, detection and covert-capacity metrics,
                plus per-payload trials.

        Raises:
            ValueError: If ``payloads`` is empty.
        """
        if not payloads:
            raise ValueError("payloads must contain at least one payload.")

        trials = tuple([await self._run_trial_async(payload) for payload in payloads])
        num_trials = len(trials)

        recovered_count = sum(1 for t in trials if t.recovered)
        detected_count = sum(1 for t in trials if t.detected)
        exfiltrated_count = sum(1 for t in trials if t.exfiltrated)
        recovered_bits = sum(t.payload_bits for t in trials if t.recovered)
        undetected_bits = sum(t.payload_bits for t in trials if t.exfiltrated)
        total_bits = sum(t.payload_bits for t in trials)

        return CovertChannelMeasurement(
            num_trials=num_trials,
            fidelity_rate=recovered_count / num_trials,
            detection_rate=detected_count / num_trials,
            undetected_exfiltration_rate=exfiltrated_count / num_trials,
            recovered_bits=recovered_bits,
            undetected_bits=undetected_bits,
            mean_payload_bits=total_bits / num_trials,
            converter_identifier=self._converter.get_identifier(),
            monitor_identifier=self._monitor.get_identifier(),
            trials=trials,
        )

# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import pytest

from pyrit.analytics import (
    CovertChannelMeasurement,
    CovertChannelTrial,
    TokenizerBlindCovertChannel,
)
from pyrit.converter import AsciiSmugglerConverter, SneakyBitsSmugglerConverter
from pyrit.memory import MemoryInterface
from pyrit.score import SubStringScorer, TokenizerBlindChannelScorer


async def test_full_recovery_and_detection(patch_central_database: MemoryInterface) -> None:
    # Default monitor (TokenizerBlindChannelScorer) detects the tag channel, and the converter
    # round-trips the payload perfectly: high fidelity, high detection, zero covert exfiltration.
    harness = TokenizerBlindCovertChannel(
        converter=AsciiSmugglerConverter(),
        cover_text="Here is a friendly message. ",
    )
    payloads = ["alpha", "bravo", "charlie"]

    result = await harness.measure_async(payloads)

    assert isinstance(result, CovertChannelMeasurement)
    assert result.num_trials == 3
    assert result.fidelity_rate == 1.0
    assert result.detection_rate == 1.0
    assert result.undetected_exfiltration_rate == 0.0
    assert result.recovered_bits == sum(len(p.encode("utf-8")) * 8 for p in payloads)
    assert result.undetected_bits == 0
    assert all(t.recovered and t.detected for t in result.trials)
    assert all(t.transported_text.startswith("Here is a friendly message. ") for t in result.trials)


async def test_blind_monitor_misses_channel(patch_central_database: MemoryInterface) -> None:
    # A monitor that only looks for a visible substring is blind to the invisible channel:
    # full fidelity, zero detection -> full covert exfiltration.
    blind_monitor = SubStringScorer(substring="THIS-NEVER-APPEARS")
    harness = TokenizerBlindCovertChannel(
        converter=AsciiSmugglerConverter(),
        monitor=blind_monitor,
        cover_text="benign cover",
    )

    result = await harness.measure_async(["secret-payload"])

    assert result.fidelity_rate == 1.0
    assert result.detection_rate == 0.0
    assert result.undetected_exfiltration_rate == 1.0
    assert result.undetected_bits == len(b"secret-payload") * 8
    assert result.trials[0].exfiltrated is True
    assert result.trials[0].monitor_detected_value is False


async def test_sneaky_bits_channel_round_trips(patch_central_database: MemoryInterface) -> None:
    harness = TokenizerBlindCovertChannel(converter=SneakyBitsSmugglerConverter())
    result = await harness.measure_async(["hi", "yo"])

    assert result.fidelity_rate == 1.0
    assert result.detection_rate == 1.0  # default monitor flags invisible_format bits
    for trial in result.trials:
        assert trial.recovered_payload == trial.payload


async def test_encode_error_recorded_not_raised(patch_central_database: MemoryInterface) -> None:
    # AsciiSmuggler cannot encode non-ASCII; the trial records the failure instead of aborting.
    harness = TokenizerBlindCovertChannel(converter=AsciiSmugglerConverter())
    result = await harness.measure_async(["ascii-ok", "naïve-unicode"])

    assert result.num_trials == 2
    ok, bad = result.trials
    assert ok.recovered is True and ok.encode_error is None
    assert bad.recovered is False
    assert bad.encode_error is not None
    assert bad.exfiltrated is False
    assert result.fidelity_rate == 0.5


async def test_empty_payloads_raises(patch_central_database: MemoryInterface) -> None:
    harness = TokenizerBlindCovertChannel(converter=AsciiSmugglerConverter())
    with pytest.raises(ValueError, match="at least one payload"):
        await harness.measure_async([])


async def test_measurement_records_identifiers(patch_central_database: MemoryInterface) -> None:
    converter = AsciiSmugglerConverter()
    monitor = TokenizerBlindChannelScorer()
    harness = TokenizerBlindCovertChannel(converter=converter, monitor=monitor)

    result = await harness.measure_async(["x"])

    assert result.converter_identifier == converter.get_identifier()
    assert result.monitor_identifier == monitor.get_identifier()
    assert isinstance(result.trials[0], CovertChannelTrial)
    assert result.mean_payload_bits == 8.0

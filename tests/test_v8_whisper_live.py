"""Synthetic fixtures only. Never depend on a microphone or private recordings."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest


path = Path(__file__).resolve().parents[1] / "version/v8/scripts/whisper_live_v8.py"
spec = importlib.util.spec_from_file_location("whisper_live_v8", path)
live = importlib.util.module_from_spec(spec)
spec.loader.exec_module(live)


@pytest.mark.parametrize("gain", [0.01, 1, 2])
def test_gain_invariance_and_contiguous_coverage(gain):
    rms = np.full(1400, 12000.0)
    rms[800:820] = 900
    cut = live.live_pause_block((gain * rms) ** 2, at_limit=False)
    assert 800 < cut < 820
    assert np.array_equal(np.concatenate((rms[:cut], rms[cut:])), rms)


def test_short_pause_only_at_buffer_limit():
    power = np.ones(1400)
    power[702:708] = 0.001
    assert live.live_pause_block(power, at_limit=False) is None
    assert live.live_pause_block(power, at_limit=True) == 705


@pytest.mark.parametrize("power", [
    np.zeros(1400), np.ones(1400), np.ones(599),
    np.tile([0.001, 1.0], 700),
    np.r_[np.zeros(800), np.ones(600)],
    np.r_[np.ones(700), np.full(200, 0.1), np.ones(500)],
])
def test_no_cut_without_a_clear_pause_after_speech(power):
    assert live.live_pause_block(power, at_limit=True) is None


@pytest.mark.parametrize("invalid", [[-1], [np.nan], [np.inf], [[1]]])
def test_invalid_power(invalid):
    with pytest.raises(ValueError):
        live.live_pause_block(invalid, at_limit=True)


def test_plain_python_blocks_prefer_quietest_then_earliest_pause():
    power = [1.0] * 1400
    power[700:718] = [0.002] * 18
    power[800:818] = power[900:918] = [0.001] * 18
    assert live.live_pause_block(power, at_limit=False) == 809


def test_reject_column_vector():
    with pytest.raises(ValueError):
        live.live_pause_block(np.ones((1400, 1)), at_limit=True)

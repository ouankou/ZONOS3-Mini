"""speaker_mode=reference encodes the uploaded clip on the request's accelerator, CUDA or XPU."""

from __future__ import annotations

import base64
from types import SimpleNamespace

import pytest
import torch
import zonos3.tokenizer.dual_reference as dual_reference
import zonos3.tts.audio as tts_audio
from zonos3.reference.synth import _reference_codes


def _encode_on(monkeypatch, device: str) -> str:
    seen = {}

    def encode(waveform, sample_rate, *, max_seconds, device):
        seen["device"] = device
        return torch.zeros((1, 10), dtype=torch.int32)

    monkeypatch.setattr(dual_reference, "encode_dual_reference", encode)
    monkeypatch.setattr(tts_audio, "_decode_audio_bytes", lambda data: (torch.zeros(1, 22050), 44100))
    ctx = SimpleNamespace(device=device, config=SimpleNamespace(speaker_reference_max_seconds=30.0))
    request = SimpleNamespace(speaker_reference_codes=None, speaker_audio_base64=base64.b64encode(b"wav").decode())
    _reference_codes(ctx, request, "reference")
    return seen["device"]


@pytest.mark.parametrize("device", ["cuda:2", "xpu:1"])
def test_reference_clip_is_encoded_on_the_request_device(monkeypatch, device):
    assert _encode_on(monkeypatch, device) == device


def test_reference_clip_needs_an_accelerator(monkeypatch):
    with pytest.raises(ValueError, match="CUDA or XPU"):
        _encode_on(monkeypatch, "cpu")


@pytest.mark.parametrize(
    "device, environment, expected",
    [("xpu", None, "xpu:0"), ("cuda:2", None, "cuda:2"), (None, "xpu", "xpu:0"), (None, None, "cuda:0")],
)
def test_codec_device_has_an_explicit_index(monkeypatch, device, environment, expected):
    if environment is None:
        monkeypatch.delenv("ZONOS3_AUDIO_CODEC_DEVICE", raising=False)
    else:
        monkeypatch.setenv("ZONOS3_AUDIO_CODEC_DEVICE", environment)
    assert dual_reference._codec_device(device) == expected

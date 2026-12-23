"""The formats the upload accepts are the formats the server can decode.

M4A and AAC were accepted and advertised for as long as the upload existed,
and neither ever decoded: an upload is decoded from memory, and librosa only
falls back to ffmpeg for a path. These build each allowed format in memory
and put it through the server's own decode.
"""
import io
import re

import numpy as np
import pytest
import soundfile as sf
from fastapi import HTTPException

from melodai.runtime import pretty_title
from server import main

# How to write each allowed format with libsndfile. An extension added to
# ALLOWED without an entry here fails below rather than going unproven.
WRITERS = {
    ".wav": ("WAV", "PCM_16"),
    ".flac": ("FLAC", "PCM_16"),
    ".ogg": ("OGG", "VORBIS"),
    ".mp3": ("MP3", "MPEG_LAYER_III"),
}


def encoded(suffix, seconds=2):
    fmt, subtype = WRITERS[suffix]
    t = np.arange(main.SPECTROGRAM_RATE * seconds) / main.SPECTROGRAM_RATE
    buffer = io.BytesIO()
    sf.write(buffer, (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32),
             main.SPECTROGRAM_RATE, format=fmt, subtype=subtype)
    return buffer.getvalue()


def test_every_allowed_format_decodes():
    failed = []
    for suffix in sorted(main.ALLOWED):
        try:
            y, y16 = main._decode(encoded(suffix))
        except Exception as error:  # noqa: BLE001 - reported with its format
            failed.append(f"{suffix}: {error!r}")
            continue
        if abs(len(y) - 2 * main.SPECTROGRAM_RATE) >= main.SPECTROGRAM_RATE // 10 or not len(y16):
            failed.append(f"{suffix}: decoded {len(y)} and {len(y16)} samples")
    assert not failed, failed


def test_the_messages_name_exactly_the_allowed_formats():
    named = {"." + word.lower() for word in re.findall(r"[A-Z0-9]{2,}", main.FORMATS)}
    assert named == main.ALLOWED


def test_an_ogg_upload_is_titled_without_its_extension():
    assert pretty_title("Tum_Hi_Ho.ogg") == "Tum Hi Ho"


def test_a_small_file_that_unpacks_to_hundreds_of_megabytes_is_refused(monkeypatch):
    def explode(*_args, **_kwargs):
        raise AssertionError("decoded before its unpacked size was checked")
    monkeypatch.setattr(main.librosa, "load", explode)
    buffer = io.BytesIO()
    second = np.zeros((192000, 8), dtype=np.int16)
    with sf.SoundFile(buffer, "w", 192000, 8, format="FLAC", subtype="PCM_16") as out:
        for _ in range(main.MAX_SECONDS):
            out.write(second)
    assert len(buffer.getvalue()) < 1024 * 1024
    with pytest.raises(HTTPException) as refused:
        main._decode(buffer.getvalue())
    assert refused.value.status_code == 413


def test_samples_that_overflow_are_refused_rather_than_failing():
    # Near the largest 32-bit float, so resampling runs past it to infinity.
    # That raised outside the decoder's own error handling, as a 500.
    t = np.arange(44100 * 3) / 44100
    buffer = io.BytesIO()
    sf.write(buffer, (3e38 * np.sin(2 * np.pi * 440 * t)).astype(np.float32),
             44100, format="WAV", subtype="FLOAT")
    with pytest.raises(HTTPException) as refused:
        main._decode(buffer.getvalue())
    assert refused.value.status_code == 400

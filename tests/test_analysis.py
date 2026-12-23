"""The whole path a visitor's upload takes, on the model that ships.

The other tests stand in for the analysis or stop before it, so a dependency
that broke YAMNet or the energy head would pass every one of them.
"""
import io

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from server import main

RATE = main.SPECTROGRAM_RATE


def tune():
    """Twelve seconds of decaying notes, plain enough to need no audio file."""
    def note(pitch):
        t = np.arange(RATE // 4) / RATE
        return sum(np.sin(2 * np.pi * pitch * h * t) / h ** 1.5
                   for h in range(1, 8)) * np.exp(-3 * t)
    pitches = [262, 330, 392, 523, 220, 262, 330, 440, 175, 220, 262, 349, 196, 247, 294, 392]
    return 0.15 * np.concatenate([note(p) + note(p / 2) for p in pitches * 3])


def post(client, samples):
    buffer = io.BytesIO()
    sf.write(buffer, samples.astype(np.float32), RATE, format="WAV")
    return client.post("/api/analyse", files={"file": ("tune.wav", buffer.getvalue())})


def test_a_tune_is_analysed_and_noise_is_refused():
    main._rate_hits.clear()
    with TestClient(main.app) as client:
        answer = post(client, tune())
        noise = post(client, 0.1 * np.random.default_rng(0).normal(size=RATE * 5))

    assert answer.status_code == 200
    result = answer.json()
    assert len(result["energy"]["curve"]) == result["windows"] > 20
    assert 0 <= result["energy"]["trough"] <= result["energy"]["score"] <= result["energy"]["peak"] <= 1
    assert len(result["neighbours"]) == 5

    assert noise.status_code == 422
    assert "does not sound like music" in noise.json()["detail"]

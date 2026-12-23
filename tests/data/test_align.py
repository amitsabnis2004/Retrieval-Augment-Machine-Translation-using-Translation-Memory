import numpy as np
import pytest

from src.data.align import align_scores
from tests.fakes import FakeEncoder


def test_fake_encoder_normalized_and_deterministic():
    enc = FakeEncoder()
    a = enc.encode(["Hello, world", "Rain"])
    b = enc.encode(["Hello, world", "Rain"])
    assert a.dtype == np.float32 and a.shape == (2, 16)
    assert np.allclose(np.linalg.norm(a, axis=1), 1.0, atol=1e-5)
    assert np.array_equal(a, b)
    assert np.array_equal(enc.encode(["hello world"]), enc.encode(["Hello, world"])[:1])


def test_align_scores_identical_vs_different():
    pairs = [
        {"source_text": "Hello, world", "target_text": "hello world"},
        {"source_text": "Hello", "target_text": "Rain"},
    ]
    s = align_scores(pairs, FakeEncoder())
    assert len(s) == 2
    assert s[0] == pytest.approx(1.0, abs=1e-5)
    assert s[1] < 0.99


def test_align_scores_empty():
    assert align_scores([], FakeEncoder()).shape == (0,)


@pytest.mark.slow
def test_labse_alignment_real():
    from src.embeddings.labse import EmbeddingService

    enc = EmbeddingService(device="cpu")
    pairs = [
        {"source_text": "It is raining.", "target_text": "ಮಳೆ ಬರುತ್ತಿದೆ."},
        {"source_text": "It is raining.", "target_text": "ಅವನು ಶಾಲೆಗೆ ಹೋದನು."},
    ]
    s = align_scores(pairs, enc)
    assert s[0] > 0.6
    assert s[1] < s[0]


def test_align_scores_chunked_equals_whole():
    pairs = [{"source_text": f"Sentence {i}.", "target_text": f"ವಾಕ್ಯ {i % 7}"} for i in range(23)]
    whole = align_scores(pairs, FakeEncoder(), chunk=1000)
    assert np.allclose(align_scores(pairs, FakeEncoder(), chunk=5), whole, atol=1e-6)
    assert whole.shape == (23,) and whole.dtype == np.float32


def test_align_scores_resumes_from_checkpoint(tmp_path):
    class Counting(FakeEncoder):
        calls = 0

        def encode(self, texts):
            Counting.calls += 1
            return super().encode(texts)

    pairs = [{"source_text": f"en {i}", "target_text": f"kn {i % 3}"} for i in range(10)]
    whole = align_scores(pairs, FakeEncoder())
    first = align_scores(pairs, Counting(), chunk=4, checkpoint=tmp_path)
    assert np.allclose(first, whole) and Counting.calls == 6  # 3 chunks, 2 sides each

    parts = sorted(tmp_path.glob("*.npy"))
    parts[0].write_bytes(b"broken by a crash")
    parts[1].unlink()
    Counting.calls = 0
    again = align_scores(pairs, Counting(), chunk=4, checkpoint=tmp_path)
    assert np.array_equal(again, first) and Counting.calls == 4  # only the 2 lost chunks

    pairs[0]["target_text"] = "changed"
    Counting.calls = 0
    align_scores(pairs, Counting(), chunk=4, checkpoint=tmp_path)
    assert Counting.calls == 2  # changed text is never served from a saved chunk

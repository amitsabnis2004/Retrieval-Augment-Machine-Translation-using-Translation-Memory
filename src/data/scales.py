"""Size table, thresholds and source list per build scale (SPEC-002 section 5)."""
from pathlib import Path

FIXTURE_ROOT = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "data"
BPCC_PARTS = ("wiki", "daily", "ilci", "massive")

SOURCES = {
    "samanantar": {"licence": "CC0", "url": "https://huggingface.co/datasets/ai4bharat/samanantar"},
    "bpcc_wiki": {"licence": "CC-BY-4.0", "url": "https://huggingface.co/datasets/ai4bharat/BPCC"},
    "bpcc_daily": {"licence": "CC-BY-4.0", "url": "https://huggingface.co/datasets/ai4bharat/BPCC"},
    "bpcc_ilci": {"licence": "CC0", "url": "https://huggingface.co/datasets/ai4bharat/BPCC"},
    "bpcc_massive": {"licence": "CC0", "url": "https://huggingface.co/datasets/ai4bharat/BPCC"},
}

# align / align_strict: alignment cut for TM and training rows / for val and test rows.
# The fixture uses -1.0 (cosine floor) because FakeEncoder vectors of a real pair are unrelated.
SCALES = {
    "fixture": {
        "sizes": {"tm": 400, "train": 150, "gate_train": 60, "gate_dev": 30, "val": 40, "test": 40},
        "align": -1.0, "align_strict": -1.0, "root": FIXTURE_ROOT, "bpcc_parts": ("daily",),
        "samanantar": False,
    },
    "review1": {
        "sizes": {"tm": 50_000, "train": 10_000, "gate_train": 5_000, "gate_dev": 1_000, "val": 2_000, "test": 2_000},
        "align": 0.75, "align_strict": 0.80, "root": None, "bpcc_parts": BPCC_PARTS, "samanantar": True,
    },
    "review2": {
        "sizes": {"tm": 500_000, "train": 100_000, "gate_train": 5_000, "gate_dev": 1_000, "val": 2_000, "test": 2_000},
        "align": 0.75, "align_strict": 0.80, "root": None, "bpcc_parts": BPCC_PARTS, "samanantar": True,
    },
}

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

UNDECIDED = "undecided"
# Lowest LaBSE score per corpus_source; None drops the source. Samanantar and MASSIVE
# failed the second hand check (SPEC-002 results.md, Task 7). The build refuses UNDECIDED.
ALIGN = {"default": 0.75, "samanantar": None, "bpcc_massive": None}

# align / align_strict: cut per source for all rows / extra cut for val and test rows.
# samanantar: rows read from the start of the stream, 0 for none.
# The fixture uses -1.0 (cosine floor) because FakeEncoder vectors of a real pair are unrelated.
SCALES = {
    "fixture": {
        "sizes": {"tm": 400, "train": 150, "gate_train": 60, "gate_dev": 30, "val": 40, "test": 40},
        "align": {"default": -1.0}, "align_strict": -1.0, "root": FIXTURE_ROOT, "bpcc_parts": ("daily",),
        "samanantar": 0,
    },
    "review1": {
        "sizes": {"tm": 90_000, "train": 10_000, "gate_train": 5_000, "gate_dev": 1_000, "val": 2_000, "test": 2_000},
        "align": ALIGN, "align_strict": 0.80, "root": None, "bpcc_parts": BPCC_PARTS, "samanantar": 210_000,
    },
    "review2": {
        "sizes": {"tm": 500_000, "train": 100_000, "gate_train": 5_000, "gate_dev": 1_000, "val": 2_000, "test": 2_000},
        "align": ALIGN, "align_strict": 0.80, "root": None, "bpcc_parts": BPCC_PARTS, "samanantar": 1_860_000,
    },
}

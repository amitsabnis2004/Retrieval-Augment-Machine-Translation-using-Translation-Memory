"""SPEC-001 Task 2: can the en-indic encoder (source side) represent Kannada? Tokenizer only."""
import json
from pathlib import Path

from common import MODEL_NAME

HERE = Path(__file__).parent
FLORES = HERE / "out" / "flores" / "flores200_dataset" / "dev" / "kan_Knda.dev"
OUT = HERE / "out" / "tokens.json"
N = 200


def levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer(hyps, refs) -> float:
    return sum(levenshtein(h, r) for h, r in zip(hyps, refs)) / sum(len(r) for r in refs)


def main():
    from indicnlp.transliterate.unicode_transliterate import UnicodeIndicTransliterator as T
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    sents = FLORES.read_text(encoding="utf-8").splitlines()[:N]
    sides = {"source": (tok.src_spm, tok.src_encoder), "target": (tok.tgt_spm, tok.tgt_encoder)}
    variants = {
        "native": (lambda s: s, lambda s: s),
        "devanagari": (lambda s: T.transliterate(s, "kn", "hi"), lambda s: T.transliterate(s, "hi", "kn")),
    }
    result = {}
    for vname, (fwd, back) in variants.items():
        for sname, (spm, enc) in sides.items():
            n_unk = n_all = 0
            hyps, examples = [], []
            for s in sents:
                pieces = spm.EncodeAsPieces(fwd(s))
                n_all += len(pieces)
                n_unk += sum(p not in enc for p in pieces)
                rt = back(spm.DecodePieces([p if p in enc else "<unk>" for p in pieces]))
                hyps.append(rt)
                if len(examples) < 3:
                    examples.append({"original": s, "pieces": pieces[:30], "roundtrip": rt})
            result[f"{vname}_{sname}"] = {
                "unk_rate": n_unk / n_all,
                "roundtrip_cer": cer(hyps, sents),
                "n_pieces": n_all,
                "examples": examples,
            }
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    for k, v in result.items():
        print(k, f"unk_rate={v['unk_rate']:.4f}", f"cer={v['roundtrip_cer']:.4f}", v["n_pieces"])


if __name__ == "__main__":
    main()

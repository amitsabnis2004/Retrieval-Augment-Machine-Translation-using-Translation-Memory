import json
from datetime import date
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from src.models import train

VOCAB = 40
CLOSE = {"entry_id": "tm", "source_text": "Stored sentence.", "target_text": "ಉಳಿಸಿದ ವಾಕ್ಯ.",
         "dense_score": 0.9}


class Tok:
    """One id per word; 0 pads."""

    def __call__(self, text=None, text_target=None, truncation=False, padding=False,
                 max_length=None, return_tensors=None):
        texts = text if text_target is None else text_target
        single = isinstance(texts, str)
        ids = [[1 + sum(w.encode("utf-8")) % (VOCAB - 1) for w in t.split()]
               for t in ([texts] if single else texts)]
        if truncation:
            ids = [i[:max_length] for i in ids]
        if return_tensors is None:
            return {"input_ids": ids[0] if single else ids}
        width = max(map(len, ids))
        return {"input_ids": torch.tensor([i + [0] * (width - len(i)) for i in ids]),
                "attention_mask": torch.tensor([[1] * len(i) + [0] * (width - len(i)) for i in ids])}


class Tiny(nn.Module):
    """Token-mean cross-entropy over unmasked labels, as IndicTrans2."""

    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.embed = nn.Embedding(VOCAB, 8)
        self.q_proj = nn.Linear(8, 8)
        self.out_proj = nn.Linear(8, 8)
        self.head = nn.Linear(8, VOCAB)
        self.seen = []  # (training mode, rows)

    def forward(self, input_ids, attention_mask, labels):
        self.seen.append((self.training, len(input_ids)))
        mask = attention_mask.unsqueeze(-1)
        pooled = (self.embed(input_ids) * mask).sum(1) / mask.sum(1)
        logits = self.head(self.out_proj(self.q_proj(pooled))).unsqueeze(1)
        logits = logits.expand(-1, labels.shape[1], -1)
        loss = nn.functional.cross_entropy(logits.reshape(-1, VOCAB), labels.reshape(-1),
                                           ignore_index=-100)
        return SimpleNamespace(loss=loss)


def pairs(n):
    """Different label lengths, so micro-batches hold different numbers of label tokens."""
    return [(" ".join(f"s{i}{j}" for j in range(1 + i % 7)),
             " ".join(f"t{i}{j}" for j in range(1 + (i * i) % 23))) for i in range(n)]


def trained(n, micro, batch=16):
    model = train.add_lora(Tiny(), dropout=0.0)
    opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.5)
    steps = []
    real = opt.step
    opt.step = lambda *a, **k: (steps.append(1), real(*a, **k))[1]
    log = []
    train.train_loop(model, Tok(), opt, pairs(n), epochs=2, device="cpu", micro=micro,
                     batch=batch, on_step=log.append)
    params = {k: v for k, v in model.state_dict().items() if "lora_" in k}
    return len(steps), params, [r["loss"] for r in log], model


@pytest.mark.parametrize("n", [32, 42])
def test_two_micro_batches_of_8_equal_a_batch_of_16(n):
    steps_8, params_8, loss_8, model = trained(n, micro=8)
    steps_16, params_16, loss_16, _ = trained(n, micro=16)
    assert steps_8 == steps_16 == 2 * -(-n // 16)
    assert loss_8 == pytest.approx(loss_16, rel=1e-5)
    for name in params_8:
        assert torch.allclose(params_8[name], params_16[name], atol=1e-5), name
    assert max(rows for _, rows in model.base_model.model.seen) == 8


def test_only_lora_weights_are_trainable():
    model = train.add_lora(Tiny(), dropout=0.05)
    names = [n for n, p in model.named_parameters() if p.requires_grad]
    assert names and all("lora_" in n for n in names)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=0.1)
    train.train_loop(model, Tok(), opt, pairs(16), epochs=2, device="cpu")
    changed = {k for k, v in model.state_dict().items() if not torch.equal(v, before[k])}
    assert changed and all("lora_" in k for k in changed)


def test_labels_are_padded_with_minus_100():
    batch = train.encode(["a b c", "a"], ["x", "x y z"], Tok())
    assert batch["labels"][0].tolist()[1:] == [-100, -100]
    assert (batch["labels"][1] != -100).all()
    assert batch["input_ids"][1].tolist()[1:] == [0, 0]
    assert batch["attention_mask"][1].tolist() == [1, 0, 0]


def test_validation_runs_without_dropout_and_weighs_by_tokens():
    model = train.add_lora(Tiny(), dropout=0.5).train()
    val = pairs(20)
    loss = train.validation_loss(model, Tok(), val, device="cpu")
    assert model.training
    assert all(not training for training, _ in model.base_model.model.seen)
    batch = train.encode([s for s, _ in val], [t for _, t in val], Tok())
    with torch.no_grad():
        whole = model.eval()(**batch).loss.item()
    assert loss == pytest.approx(whole, rel=1e-5)


def test_an_existing_run_folder_is_refused(tmp_path):
    path = train.run_dir(tmp_path, "first", "")
    assert path == tmp_path / f"{date.today().isoformat()}-first"
    path.mkdir()
    with pytest.raises(SystemExit, match="exists"):
        train.run_dir(tmp_path, "first", "")
    assert train.run_dir(tmp_path, "first", "-smoke").name.endswith("-first-smoke")


def write(path, rows):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                    encoding="utf-8")


def example_rows(n, close, prefix="r"):
    return [{"id": f"{prefix}{i:04d}", "source_text": f"New sentence {i}.",
             "target_text": "ಹೊಸ ವಾಕ್ಯ.", "matches": [CLOSE] if i < close else []}
            for i in range(n)]


@pytest.fixture
def files(tmp_path):
    write(tmp_path / "train.jsonl", example_rows(56, 40))
    write(tmp_path / "val.jsonl", example_rows(230, 210, "v"))
    for split, rows in (("train", 56), ("val", 230)):
        (tmp_path / f"{split}.meta.json").write_text(
            json.dumps({"rows": rows, "tm": {"tm.db": "a"}}), encoding="utf-8")
    (tmp_path / "manifest.json").write_text("{}", encoding="utf-8")
    return tmp_path


def run(tmp_path, *extra, **kwargs):
    model = kwargs.pop("model", None) or Tiny()
    train.main(["--run", "t", "--train", str(tmp_path / "train.jsonl"),
                "--val", str(tmp_path / "val.jsonl"), "--runs", str(tmp_path / "runs"),
                "--manifest", str(tmp_path / "manifest.json"), "--device", "cpu", *extra],
               load_model=lambda device: (model, Tok()), **kwargs)
    return model


def folder(tmp_path, suffix=""):
    return tmp_path / "runs" / f"{date.today().isoformat()}-t{suffix}"


def log_of(path):
    return [json.loads(line) for line in (path / "log.jsonl").read_text(encoding="utf-8").splitlines()]


def config_of(path):
    return json.loads((path / "config.json").read_text(encoding="utf-8"))


def test_a_full_run_writes_config_log_and_adapter(files, monkeypatch):
    monkeypatch.setattr(train, "MIN_RETRIEVED", 40)
    model = run(files)
    out = folder(files)
    config, log = config_of(out), log_of(out)
    assert config["status"] == "completed" and config["rows"] == {
        "retrieved": 40, "random": 5, "none": 5}
    assert config["settings"]["epochs"] == 3 and config["settings"]["lr"] == 2e-4
    assert config["data"]["manifest_sha256"] and config["versions"]["torch"]
    assert [r["step"] for r in log if "step" in r] == list(range(1, 13))  # 3 x ceil(50 / 16)
    assert len([r for r in log if "val_loss" in r]) == 3
    assert log[-1]["event"] == "completed"
    assert (out / "adapter" / "adapter_model.safetensors").is_file()
    assert not (out / "adapter.tmp").exists()
    # Validation: the first 200 val rows with a close match, dropout off.
    assert sum(rows for training, rows in model.seen if not training) == 3 * 200


def test_too_few_retrieved_rows_stops_a_full_run(files):
    with pytest.raises(SystemExit, match="2,500|2500"):
        run(files)
    assert not (files / "runs").exists()


@pytest.mark.parametrize("damage", ["train.meta.json", "rows", "tm", "manifest.json"])
def test_a_full_run_needs_complete_and_matching_data(files, monkeypatch, damage):
    monkeypatch.setattr(train, "MIN_RETRIEVED", 40)
    if damage == "rows":
        write(files / "train.jsonl", example_rows(48, 40))
    elif damage == "tm":
        (files / "val.meta.json").write_text(
            json.dumps({"rows": 230, "tm": {"tm.db": "b"}}), encoding="utf-8")
    else:
        (files / damage).unlink()
    with pytest.raises(SystemExit):
        run(files)
    assert not (files / "runs").exists()


def test_a_crashed_run_does_not_look_finished(files, monkeypatch):
    monkeypatch.setattr(train, "MIN_RETRIEVED", 40)

    class Crashing(Tiny):
        def forward(self, **batch):
            if len(self.seen) == 4:
                raise RuntimeError("out of memory")
            return super().forward(**batch)

    with pytest.raises(RuntimeError, match="memory"):
        run(files, model=Crashing())
    out = folder(files)
    assert config_of(out)["status"] != "completed"
    assert not (out / "adapter").exists()
    assert all(r.get("event") != "completed" for r in log_of(out))
    with pytest.raises(SystemExit, match="exists"):
        run(files)


def test_smoke_takes_20_steps_and_reports_memory_and_time(files, capsys):
    run(files, "--smoke")
    out = folder(files, "-smoke")
    assert len([r for r in log_of(out) if "step" in r]) == 20
    report = config_of(out)["smoke"]
    assert report["peak_gb"] == 0 and report["seconds_per_step"] > 0
    assert report["estimated_minutes"] > 0
    assert "estimate" in capsys.readouterr().out


def test_smoke_fails_over_the_memory_limit(files, monkeypatch):
    monkeypatch.setattr(train, "peak_gb", lambda device: 7.2)
    with pytest.raises(SystemExit, match="7"):
        run(files, "--smoke")
    assert config_of(folder(files, "-smoke"))["status"] == "failed"


@pytest.mark.parametrize("score, status", [(95.0, "completed"), (89.9, "failed")])
def test_overfit_uses_32_retrieved_rows_and_passes_at_90(files, score, status):
    seen = {}

    def check(adapter, rows, device):
        seen.update(adapter=adapter, rows=rows)
        return score

    if status == "failed":
        with pytest.raises(SystemExit, match="90"):
            run(files, "--overfit", check=check)
    else:
        run(files, "--overfit", check=check)
    out = folder(files, "-overfit")
    config = config_of(out)
    assert config["status"] == status and config["overfit_chrfpp"] == score
    assert config["settings"] == {**config["settings"], "lr": 1e-3, "epochs": 150,
                                  "lora_dropout": 0.0}
    assert len(seen["rows"]) == 32 and {r["kind"] for r in seen["rows"]} == {"retrieved"}
    assert seen["adapter"] == out / "adapter"
    assert len([r for r in log_of(out) if "step" in r]) == 300


def test_smoke_and_overfit_exclude_each_other(files):
    with pytest.raises(SystemExit):
        run(files, "--smoke", "--overfit")


def test_a_row_whose_label_lost_a_digit_is_dropped():
    from IndicTransToolkit import IndicProcessor

    rows = [{"target_text": "ಈ 6: ಉಪ್ಪು."}, {"target_text": "ಈ 6 ಉಪ್ಪು."}]
    assert train.without_lost_digits(rows, IndicProcessor(inference=False)) == rows[1:]


def test_validation_rows_need_an_example_that_fits():
    class Builder:
        def has_placeholder(self, text):
            return "ID" in text

        def build(self, text, matches):
            return text, [] if "long" in text else matches

    def row(text, score):
        return {"source_text": text, "matches": [{"dense_score": score}, {"dense_score": 0.9}]}

    rows = [row("a", 0.65), row("b", 0.6499), row("long", 0.9), row("ID", 0.9)]
    assert train.validation_rows(rows, Builder()) == [{**rows[0], "matches": rows[0]["matches"][:1]}]

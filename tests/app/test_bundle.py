import json
import zipfile

import pytest

from src.app import bundle
from src.app.bundle import BASE_ZIP, MANIFEST, BundleError, main, pack, unpack


def write(path, data=b"x"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


@pytest.fixture
def project(tmp_path):
    root, hf = tmp_path / "root", tmp_path / "hf"
    for name in ("config.json", "adapter/adapter_config.json", "adapter/adapter_model.safetensors",
                 "gate/gate.json", "gate/gate.joblib", "log.jsonl", "adapter/secret.txt"):
        write(root / "runs" / "r1" / name, name.encode())
    write(root / "data/tm_store/tm.db", b"db")
    write(root / "data/tm_store/tm.index", b"index")
    write(root / "data/app/requests.db", b"typed by users")
    write(root / "data/processed/train.jsonl", b"training")
    write(root / ".env", b"HF_TOKEN=secret")
    for model in bundle.MODELS:
        write(hf / "hub" / model / "refs/main", b"abc")
        write(hf / "hub" / model / "snapshots/abc/model.safetensors", model.encode())
        write(hf / "hub" / model / "snapshots/abc/pytorch_model.bin", b"duplicate")
        write(hf / "hub" / model / "snapshots/abc/1_Pooling/config.json", b"{}")
        write(hf / "hub" / model / "snapshots/old/model.safetensors", b"old")
    write(hf / "token", b"secret")
    return {"root": root, "hf_home": hf}


@pytest.fixture
def zips(project, tmp_path):
    pack("r1", tmp_path / "zips", **project)
    return tmp_path / "zips"


def names(folder):
    return {p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()}


def test_only_the_listed_files_are_packed(zips):
    packed = {n for z in zips.glob("*.zip") for n in zipfile.ZipFile(z).namelist()}
    hub = {f"hf-cache/hub/{m}/{n}" for m in bundle.MODELS
           for n in ("refs/main", "snapshots/abc/model.safetensors", "snapshots/abc/1_Pooling/config.json")}
    run = {f"runs/r1/{n}" for n in ("config.json", "adapter/adapter_config.json",
                                    "adapter/adapter_model.safetensors", "gate/gate.json", "gate/gate.joblib")}
    assert packed == hub | run | {"tm_store/tm.db", "tm_store/tm.index", MANIFEST,
                                  "hf-cache/NOTICE.txt", "ATTRIBUTION.md"}


def test_round_trip(zips, project, tmp_path):
    target = tmp_path / "bundle"
    assert unpack(zips, target) == ["r1"]
    assert (target / "tm_store/tm.db").read_bytes() == b"db"
    adapter = "runs/r1/adapter/adapter_model.safetensors"
    assert (target / adapter).read_bytes() == (project["root"] / adapter).read_bytes()
    assert not [n for n in names(target) if n.endswith(".part")]


def test_unpacking_again_repairs_only_what_is_wrong(zips, tmp_path, capsys):
    target = tmp_path / "bundle"
    unpack(zips, target)
    write(target / "tm_store/tm.db", b"xx")  # same size, other content
    capsys.readouterr()
    unpack(zips, target)
    assert (target / "tm_store/tm.db").read_bytes() == b"db"
    assert [line.strip() for line in capsys.readouterr().out.splitlines() if line.startswith("  ")] \
        == ["tm_store/tm.db"]


def test_a_second_run_is_added(zips, project, tmp_path):
    for path in (project["root"] / "runs/r1").rglob("*"):
        if path.is_file():
            write(project["root"] / "runs/r2" / path.relative_to(project["root"] / "runs/r1"), b"new")
    pack("r2", zips, **project)
    assert unpack(zips, tmp_path / "bundle") == ["r1", "r2"]


def rewrite(path, change):
    with zipfile.ZipFile(path) as z:
        content = {n: z.read(n) for n in z.namelist()}
    change(content)
    with zipfile.ZipFile(path, "w") as z:
        for name, data in content.items():
            z.writestr(name, data)


def test_changed_content_is_named_and_not_kept(zips, tmp_path):
    rewrite(zips / "ramt-r1.zip", lambda c: c.update({"tm_store/tm.db": b"no"}))
    with pytest.raises(BundleError, match="tm_store/tm.db"):
        unpack(zips, tmp_path / "bundle")
    assert not (tmp_path / "bundle/tm_store/tm.db").exists()
    assert not [n for n in names(tmp_path / "bundle") if n.endswith(".part")]


def test_a_cut_off_zip_is_named(zips, tmp_path):
    data = (zips / BASE_ZIP).read_bytes()
    (zips / BASE_ZIP).write_bytes(data[: len(data) // 2])
    with pytest.raises(BundleError, match=BASE_ZIP):
        unpack(zips, tmp_path / "bundle")


@pytest.mark.parametrize("name", ["../outside.txt", "/outside.txt", "a/../../outside.txt",
                                  "C:/outside.txt", "..\\outside.txt"])
def test_a_path_outside_the_target_is_refused(zips, tmp_path, name):
    def change(content):
        manifest = json.loads(content[MANIFEST])
        manifest["files"].insert(0, {**manifest["files"][0], "path": name})
        content[MANIFEST] = json.dumps(manifest).encode()

    rewrite(zips / BASE_ZIP, change)
    with pytest.raises(BundleError, match="unsafe"):
        unpack(zips, tmp_path / "bundle")
    assert not list(tmp_path.rglob("outside.txt"))


def test_a_missing_zip_is_named(zips, tmp_path, capsys):
    (zips / "ramt-r1.zip").unlink()
    with pytest.raises(SystemExit) as stop:
        main(["unpack", "--from", str(zips), "--to", str(tmp_path / "bundle")])
    assert stop.value.code == 1 and "trained model" in capsys.readouterr().err
    (zips / BASE_ZIP).unlink()
    with pytest.raises(BundleError, match=BASE_ZIP):
        unpack(zips, tmp_path / "bundle")


def test_packing_an_incomplete_run_fails_without_a_zip(project, tmp_path):
    (project["root"] / "runs/r1/gate/gate.joblib").unlink()
    with pytest.raises(BundleError, match="gate.joblib"):
        pack("r1", tmp_path / "zips", **project)
    assert not (tmp_path / "zips").exists()

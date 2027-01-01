import contextlib
import json
import socket
import sqlite3

import pytest
import uvicorn
from conftest import InputAsDrums, needs_ffmpeg, run as run_cli, stub_models  # noqa: F401

from breakdig import __version__, cli, indexer
from breakdig import export as export_module
from breakdig.db import Index

pytestmark = needs_ffmpeg

run = run_cli  # the shared CLI runner from conftest


@pytest.fixture(autouse=True)
def no_server(monkeypatch):
    monkeypatch.setattr(uvicorn, "run", lambda *a, **kw: pytest.fail("started a server"))


def test_index_find_export_stats(capsys, tmp_path, fixture_audio, stub_models, monkeypatch):
    home = str(tmp_path / "home")
    code, out, _ = run(capsys, "--home", home, "index", str(fixture_audio["mix"].parent))
    assert code == 0
    # The fixture folder also holds the four stem files, which are real audio too.
    assert "0 already indexed, 5 to do" in out
    assert "Done in" in out

    code, out, _ = run(capsys, "--home", home, "index", str(fixture_audio["mix"].parent))
    assert "5 already indexed, 0 to do" in out and "nothing new" in out

    code, out, _ = run(capsys, "--home", home, "find", "--only", "drums", "--search", "fixture.wav")
    assert code == 0
    lines = out.splitlines()
    assert lines[0].split() == ["ID", "ARTIST", "-", "TITLE", "BARS", "START", "END", "BPM", "CLEAN"]
    assert ":5-8" in lines[2] and "0:08.000" in lines[2] and "0:16.000" in lines[2] and "120.0" in lines[2]
    assert "1 section(s)" in out

    code, out, _ = run(capsys, "--home", home, "find", "--search", "no such track")
    assert code == 0 and "No indexed track matches --search 'no such track'." in out
    code, out, _ = run(capsys, "--home", home, "find", "--only", "vocals", "--search", "fixture WAV")
    assert code == 0 and "No matching sections. Try --min-bars 1 or --silence-db 25." in out

    code, out, _ = run(capsys, "--home", home, "find", "--search", "fixture.wav", "--json")
    (hit,) = json.loads(out)
    assert hit["first_bar"] == 5 and hit["bars"] == 4

    for limit, n in ((hit["clean"], 1), (hit["clean"] - 1, 0)):
        code, out, _ = run(capsys, "--home", home, "find", "--search", "fixture.wav", "--json",
                           "--cleaner-than", str(limit))
        assert len(json.loads(out)) == n

    code, out, _ = run(capsys, "--home", home, "find", "--pick", hit["id"], "--json")
    (picked,) = json.loads(out)  # strict JSON: a picked section has no score, so clean is null
    assert picked["start"] == hit["start"] and picked["clean"] is None

    code, out, _ = run(capsys, "--home", home, "export", "--pick", hit["id"], "--out", str(tmp_path / "out"))
    assert code == 0 and "wrote" in out and "1 file(s)" in out
    assert len(list((tmp_path / "out").glob("*.wav"))) == 1
    monkeypatch.setattr(export_module, "load_separator", InputAsDrums)
    code, out, _ = run(capsys, "--home", home, "export", "--pick", hit["id"], "--keep", "bass,drums",
                       "--out", str(tmp_path / "out"))
    assert code == 0 and " - drums+bass - 4 bars - " in out

    (tmp_path / "a file").write_text("")
    code, _, err = run(capsys, "--home", home, "export", "--pick", hit["id"], "--out", str(tmp_path / "a file"))
    assert code != 0 and err.startswith("breakdig: ") and "a file" in err

    code, out, _ = run(capsys, "--home", home, "stats", "--failures")
    assert "indexed" in out and "Speed:" in out


def test_empty_index_and_no_results(capsys, tmp_path):
    Index(tmp_path).close()
    code, out, _ = run(capsys, "--home", str(tmp_path), "find")
    assert code == 0 and f"The index at {tmp_path} is empty. Run: breakdig index <folder>" in out
    code, again, _ = run(capsys, "find", "--home", str(tmp_path))
    assert again == out
    code, out, _ = run(capsys, "--home", str(tmp_path), "export", "--out", str(tmp_path / "o"))
    assert "Nothing to export. The index at" in out


def test_empty_index_with_failures_says_how_to_retry(capsys, tmp_path):
    with Index(tmp_path) as index:
        index.save({"key": "k", "path": "x.mp3", "status": "failed", "error": "separation failed"})
    code, out, _ = run(capsys, "--home", str(tmp_path), "find")
    assert "1 file(s) failed; see breakdig stats --failures" in out and "--retry-failed" in out


@pytest.mark.parametrize("cmd", [["find"], ["prune"], ["stats"], ["export", "--out", "o"], ["ui", "--no-browser"]])
def test_a_mistyped_home_is_not_an_empty_index(capsys, tmp_path, cmd):
    code, _, err = run(capsys, "--home", str(tmp_path / "typo"), *cmd)
    assert code != 0 and "there is no index at" in err and not (tmp_path / "typo").exists()


@pytest.mark.parametrize("argv, message", [
    (["find", "--bpm", "fast"], "--bpm takes a number or a range"),
    (["find", "--only", "guitar"], "--only takes one to three of"),
    (["find", "--only", ""], "--only takes one to three of"),
    (["find", "--only", "drums", "--no", "bass"], "use --only or --no, not both"),
    (["find", "--only", "drums", "--with", "bass"], "use --only or --with, not both"),
    (["find", "--with", "drums", "--no", "drums"], "cannot share stems: drums"),
    (["find", "--with", "drums", "--no", ""], "--no takes one to three"),
    (["find", "--with", "drums", "--cleaner-than", "-20"], "--cleaner-than needs unwanted stems"),
    (["find", "--silence-db", "0"], "--silence-db takes 1 to 60"),
    (["find", "--limit", "0"], "must be 1 or more"),
    (["find", "--min-bars", "-1"], "must be 1 or more"),
    (["find", "--min-bars", "two"], "expected a whole number, got 'two'"),
    (["index", "x", "--shifts", "-1"], "must be 0 or more"),
    (["ui", "--port", "70000"], "ports go up to 65535"),
    (["index", r'D:\My Music" --exclude *.tmp'], "has a quote in it"),
    (["export", "--pick", "banana", "--out", "x"], "section ids look like 12:5-8"),
    (["export", "--pick", "99:1-4", "--out", "x"], "no indexed track with id 99"),
    (["export", "--keep", "drums,kazoo", "--out", "x"], "--keep takes one to three of"),
    (["export", "--sp404", "sp1200", "--out", "x"], "invalid choice: 'sp1200'"),
    (["index", "Z:/definitely/not/here"], "not found: Z:/definitely/not/here"),
])
def test_bad_input_gives_a_clear_message(capsys, tmp_path, argv, message):
    Index(tmp_path).close()
    code, _, err = run(capsys, "--home", str(tmp_path), *argv)
    assert code != 0 and message in err


def test_model_that_will_not_load_stops_before_any_file(capsys, tmp_path, fixture_audio, monkeypatch):
    def broken(*a, **kw):
        raise ValueError("Model file htdemucs_typo.yaml not found")
    monkeypatch.setattr(indexer, "Separator", broken)
    home = tmp_path / "home"
    code, _, err = run(capsys, "--home", str(home), "index", str(fixture_audio["mix"]), "--model", "htdemucs_typo.yaml")
    assert code != 0 and "cannot load the models" in err and "htdemucs_typo.yaml" in err
    code, out, _ = run(capsys, "--home", str(home), "stats")
    assert "0 indexed" in out


@pytest.mark.parametrize("stage, error, code, message", [
    ("BeatTracker", RuntimeError("cannot download final0.ckpt"), 1, "cannot load the models"),
    ("Separator", KeyboardInterrupt(), 130, "Stopped."),  # during the first model download
])
def test_models_load_before_any_file(capsys, tmp_path, fixture_audio, monkeypatch,
                                     stage, error, code, message):
    def broken(*a, **kw):
        raise error
    monkeypatch.setattr(indexer, "Separator", lambda *a, **kw: object())
    monkeypatch.setattr(indexer, "BeatTracker", lambda *a, **kw: object())
    monkeypatch.setattr(indexer, stage, broken)
    home = tmp_path / "home"
    got, out, err = run(capsys, "--home", str(home), "index", str(fixture_audio["mix"]))
    assert got == code and message in out + err
    assert "0 indexed" in run(capsys, "--home", str(home), "stats")[1]


def test_a_database_error_mid_run_says_what_was_kept(capsys, tmp_path, fixture_audio, stub_models,
                                                      monkeypatch):
    real = indexer.Indexer.index_file

    def fills_up(self, f):
        if self.index.stats()["ok"]:
            raise sqlite3.OperationalError("database or disk is full")
        return real(self, f)
    monkeypatch.setattr(indexer.Indexer, "index_file", fills_up)
    code, _, err = run(capsys, "--home", str(tmp_path), "index", str(fixture_audio["mix"]),
                       str(fixture_audio["drums"]))
    assert code == 1 and err.splitlines()[-1] == ("breakdig: database or disk is full. 1 tracks were "
                                                  "committed; run the same command again to carry on.")


def test_a_damaged_index_file_gives_a_message(capsys, tmp_path):
    (tmp_path / "index.sqlite").write_bytes(b"not sqlite" * 100)
    code, _, err = run(capsys, "--home", str(tmp_path), "find")
    assert code == 1 and err.startswith("breakdig: file is not a database")


def test_folder_without_audio(capsys, tmp_path):
    (tmp_path / "music").mkdir()
    (tmp_path / "music" / "readme.txt").write_text("hi")
    code, out, _ = run(capsys, "--home", str(tmp_path / "h"), "index", str(tmp_path / "music"))
    assert code == 0 and "No audio files found" in out
    # As cmd.exe passes "C:\...\music\\" (the backslash escapes the closing quote).
    code, out, _ = run(capsys, "--home", str(tmp_path / "h"), "index", str(tmp_path / "music") + '"')
    assert code == 0 and "No audio files found" in out


def test_missing_ffmpeg(capsys, tmp_path, monkeypatch):
    monkeypatch.setattr(cli.audio, "have_ffmpeg", lambda: False)
    code, _, err = run(capsys, "--home", str(tmp_path), "index", str(tmp_path))
    assert code != 0 and "ffmpeg" in err and "winget install" in err


def test_ui_port_in_use(capsys, tmp_path):
    with socket.create_server(("127.0.0.1", 0)) as held:
        port = held.getsockname()[1]
        Index(tmp_path).close()
        code, _, err = run(capsys, "ui", "--home", str(tmp_path), "--port", str(port), "--no-browser")
    assert code != 0 and f"port {port} is in use" in err


def test_ui_host_that_is_not_this_machine(capsys, tmp_path):
    Index(tmp_path).close()
    code, _, err = run(capsys, "ui", "--home", str(tmp_path), "--host", "192.0.2.7", "--no-browser")
    assert code != 0 and "cannot listen on 192.0.2.7" in err and "in use" not in err


def test_ui_on_every_interface_shows_a_url_a_browser_can_open(capsys, tmp_path, monkeypatch):
    Index(tmp_path).close()
    monkeypatch.setattr(socket, "create_server", lambda *a, **kw: contextlib.nullcontext())
    monkeypatch.setattr(uvicorn, "run", lambda app, host, **kw: print("serving", host))
    code, out, err = run(capsys, "ui", "--home", str(tmp_path), "--host", "0.0.0.0", "--no-browser")
    assert code == 0 and "on http://127.0.0.1:" in out and "serving 0.0.0.0" in out
    assert "anyone who can reach this machine" in err


def test_no_command_prints_help(capsys):
    code, out, _ = run(capsys)
    assert code == 0 and out.startswith("usage:")


def test_clock_rounds_before_splitting_minutes():
    assert cli._clock(59.9996) == "1:00.000"
    assert cli._clock(67.6) == "1:07.600"


def test_version(capsys):
    code, out, _ = run(capsys, "--version")
    assert code == 0 and out.strip() == f"breakdig {__version__}"


def test_value_error_exits_with_code_2(capsys, tmp_path):
    Index(tmp_path).close()
    for argv in (
        ["find", "--with", "drums", "--no", "drums"],
        ["find", "--only", "drums", "--with", "bass"],
    ):
        code, _, err = run(capsys, "--home", str(tmp_path), *argv)
        assert code == 2 and err.startswith("breakdig: ")


def test_prune_dry_run_unplugged_and_profiles(capsys, tmp_path, monkeypatch):
    home = tmp_path / "home"
    kept = tmp_path / "kept.wav"
    deleted = tmp_path / "deleted.wav"
    unplugged = "Z:/Unplugged/track.wav"
    unplugged_copy = "Z:/Unplugged/copy.flac"
    stale_copy = tmp_path / "stale_copy.flac"
    kept.write_bytes(b"ok")

    with Index(home) as index:
        # Empty index exits 0.
        code, out, _ = run(capsys, "--home", str(home), "prune")
        assert code == 0 and "Removed 0 track(s)" in out

        index.save({"key": "k_kept", "path": str(kept), "status": "ok"},
                   [(0, 0.0, 2.0, -20.0, -70.0, -70.0, -70.0, -20.0)])
        index.save({"key": "k_del", "path": str(deleted), "status": "ok"},
                   [(0, 0.0, 2.0, -20.0, -70.0, -70.0, -70.0, -20.0)])
        index.save({"key": "k_unp", "path": unplugged, "status": "ok"})
        index.save_copy({"path": str(stale_copy), "key": "k_kept", "duration": 2.0, "size": 1, "mtime_ns": 1})
        index.save_copy({"path": unplugged_copy, "key": "k_kept", "duration": 2.0, "size": 1, "mtime_ns": 1})
        for k in ("k_kept", "k_del", "k_unp", "k_orphan"):
            index.profile_path(k).write_bytes(b"npz")

    from breakdig import db as db_module
    real_root = db_module._root_present
    monkeypatch.setattr(db_module, "_root_present", lambda p: False if p.startswith("Z:/") else real_root(p))

    code, out, _ = run(capsys, "--home", str(home), "prune", "--dry-run", "--json")
    assert code == 0
    dry = json.loads(out)
    assert dry["dry_run"] is True
    assert dry["counts"] == {
        "removed_tracks": 1,
        "removed_copies": 1,
        "removed_profiles": 2,
        "skipped_unplugged": 2,
    }
    assert dry["removed_tracks"] == [str(deleted)]
    assert dry["removed_copies"] == [str(stale_copy)]
    assert set(dry["skipped_unplugged"]) == {unplugged, unplugged_copy}
    # Nothing changed on dry-run.
    with Index(home) as index:
        assert index.stats()["ok"] == 3
        assert index.profile_path("k_del").exists() and index.profile_path("k_orphan").exists()

    code, out, _ = run(capsys, "--home", str(home), "prune")
    assert code == 0
    assert "Removed 1 track(s), 1 copy row(s), 2 profile(s)." in out
    assert "Skipped 2 unplugged-drive entries" in out
    with Index(home) as index:
        assert {r["key"] for r in index.ok_tracks()} == {"k_kept", "k_unp"}
        assert index.conn.execute("SELECT COUNT(*) FROM bars").fetchone()[0] == 1
        assert index.copy_at(str(stale_copy)) is None
        assert index.copy_at(unplugged_copy) is not None
        assert index.profile_path("k_kept").exists() and index.profile_path("k_unp").exists()
        assert not index.profile_path("k_del").exists() and not index.profile_path("k_orphan").exists()

    code, out, _ = run(capsys, "--home", str(home), "prune", "--include-unplugged", "--json")
    assert code == 0
    final = json.loads(out)
    assert final["counts"] == {
        "removed_tracks": 1,
        "removed_copies": 1,
        "removed_profiles": 1,
        "skipped_unplugged": 0,
    }
    with Index(home) as index:
        assert {r["key"] for r in index.ok_tracks()} == {"k_kept"}
        assert index.copy_at(unplugged_copy) is None
        assert not index.profile_path("k_unp").exists()


def test_model_and_cascade_forwarding(capsys, tmp_path, fixture_audio, stub_models, monkeypatch):
    from breakdig import separate as separate_module
    from breakdig.web import app as web_module

    # load_separator passes model through for both single-model and cascade modes.
    sep_calls, cascade_calls = [], []

    class FakeSep:
        def __init__(self, mdir, model=None, **kw):
            sep_calls.append(model)

    class FakeCascade:
        def __init__(self, mdir, config=None, **kw):
            cascade_calls.append((config.mode, config.fast_model))

    monkeypatch.setattr(export_module, "Separator", FakeSep)
    monkeypatch.setattr(export_module, "CascadeSeparator", FakeCascade)
    export_module.load_separator(model="htdemucs.yaml")
    export_module.load_separator(cascade="auto", model="htdemucs.yaml")
    assert sep_calls == ["htdemucs.yaml"]
    assert cascade_calls == [("auto", "htdemucs.yaml")]
    assert separate_module.DEFAULT_MODEL

    # Index fixture once, then verify export --model and drill --model/--cascade forwarding.
    home = str(tmp_path / "home")
    assert run(capsys, "--home", home, "index", str(fixture_audio["mix"]))[0] == 0
    with Index(home) as index:
        tid = index.ok_tracks()[0]["id"]

    export_loads = []

    def fake_export_load(cascade="off", model=None):
        export_loads.append((cascade, model))
        return InputAsDrums()

    monkeypatch.setattr(export_module, "load_separator", fake_export_load)
    code, _, err = run(capsys, "--home", home, "export", "--pick", f"{tid}:5-8",
                       "--keep", "drums", "--model", "htdemucs.yaml", "--cascade", "auto",
                       "--out", str(tmp_path / "out_exp"))
    assert code == 0, err
    assert export_loads == [("auto", "htdemucs.yaml")]

    index_calls = []
    real_index_files = cli._index_files

    def spy_index_files(index, files, model=None, shifts=1, retry_failed=False, say=print, cascade="off"):
        index_calls.append((model, cascade))
        return real_index_files(index, files, model=model, shifts=shifts,
                                retry_failed=retry_failed, say=say, cascade=cascade)

    monkeypatch.setattr(cli, "_index_files", spy_index_files)
    export_loads.clear()
    code, _, err = run(capsys, "--home", home, "drill", str(fixture_audio["mix"]),
                       "--keep", "drums", "--model", "htdemucs.yaml", "--cascade", "always",
                       "--ladder", "80-100:20", "--out", str(tmp_path / "out_drill"))
    assert code == 0, err
    assert index_calls == [("htdemucs.yaml", "always")]
    assert export_loads == [("always", "htdemucs.yaml")]

    ui_calls = []

    def fake_create_app(home_arg, host="127.0.0.1", cascade="off", model=None):
        ui_calls.append((host, cascade, model))
        return object()

    monkeypatch.setattr(web_module, "create_app", fake_create_app)
    monkeypatch.setattr(socket, "create_server", lambda *a, **kw: contextlib.nullcontext())
    monkeypatch.setattr(uvicorn, "run", lambda *a, **kw: None)
    code, _, err = run(capsys, "--home", home, "ui", "--model", "htdemucs.yaml",
                       "--cascade", "auto", "--no-browser")
    assert code == 0, err
    assert ui_calls == [("127.0.0.1", "auto", "htdemucs.yaml")]


def test_cli_find_with_octave_and_existing_only(capsys, tmp_path):
    home = tmp_path / "home"
    kept = tmp_path / "kept.wav"
    kept.write_bytes(b"audio")
    gone = tmp_path / "gone.wav"
    combo = [-20.0, -22.0, -62.0, -24.0]
    full = [-20.0, -22.0, -18.0, -24.0]

    def mk_bars(rows, sec):
        mix_vals = [10 * __import__("math").log10(sum(10 ** (v / 10) for v in r)) for r in rows]
        return [(i, i * sec, (i + 1) * sec, *r, m) for i, (r, m) in enumerate(zip(rows, mix_vals))]

    import numpy as np
    with Index(home) as index:
        beats_180 = np.arange(8 * 4 + 1) * (60.0 / 180.0)
        index.save({
            "key": "k1", "path": str(kept), "artist": "Break", "title": "Fast", "album": "",
            "duration": 32 * 60.0 / 180.0, "bpm": 180.0, "status": "ok",
            "beats": beats_180.astype(np.float64).tobytes(),
        }, mk_bars([full] * 4 + [combo] * 4, 4 * 60.0 / 180.0))
        beats_90 = np.arange(4 * 4 + 1) * (60.0 / 90.0)
        index.save({
            "key": "k2", "path": str(gone), "artist": "Break", "title": "Missing", "album": "",
            "duration": 16 * 60.0 / 90.0, "bpm": 90.0, "status": "ok",
            "beats": beats_90.astype(np.float64).tobytes(),
        }, mk_bars([combo] * 4, 4 * 60.0 / 90.0))

    code, out, _ = run(capsys, "--home", str(home), "find", "--with", "drums", "--no", "vocals",
                       "--bpm", "85-100", "--octave", "--json")
    assert code == 0
    hits = json.loads(out)
    assert {h["title"] for h in hits} == {"Fast", "Missing"}

    code, out, _ = run(capsys, "--home", str(home), "find", "--with", "drums", "--no", "vocals",
                       "--bpm", "85-100", "--octave", "--existing-only", "--json")
    assert code == 0
    (only_live,) = json.loads(out)
    assert only_live["id"] == "1:5-8" and only_live["bpm"] == pytest.approx(180.0)
    assert only_live["clean"] == pytest.approx(-42.0)

    code, out, _ = run(capsys, "--home", str(home), "find", "--with", "drums", "--no", "vocals",
                       "--bpm", "85-100", "--existing-only", "--json")
    assert code == 0 and json.loads(out) == []

    code, out, _ = run(capsys, "--home", str(home), "find", "--with", "drums")
    assert code == 0 and "-" in out

    kept.unlink()
    code, out, _ = run(capsys, "--home", str(home), "find", "--existing-only")
    assert code == 0 and "No indexed track files exist on disk." in out

"""CPU-only tests for gated RoFormer/SCNet cascade, float32 residual recovery,
constant-RAM streaming stretch, and detected downbeat/meter count-ins.
"""

import builtins
import json
import tracemalloc

import numpy as np
import pytest
import soundfile as sf
from conftest import needs_ffmpeg, run

from breakdig import beats, drill, separate
from breakdig.db import STEMS
from breakdig.drill import (
    Ladder,
    StreamingStretcher,
    plan,
    plan_from_beats,
    render_streaming,
    stream_stretch,
    total_seconds,
)
from breakdig.isolate import isolate
from breakdig.separate import (
    AudioSeparatorStage,
    CascadeConfig,
    CascadeSeparator,
    SeparationStage,
    SeparationUnavailable,
    estimate_bleed_and_density,
    recover_residual_float32,
)


def _synthetic_stems(seconds: float = 2.0, sr: int = 44100) -> dict[str, np.ndarray]:
    """Deterministic stereo synthetic 4-stem signals with distinct frequency bands."""
    n = round(seconds * sr)
    t = np.arange(n, dtype=np.float64) / sr
    # Percussive bursts for drums, low sine for bass, mid harmonic for vocals, high pad for other.
    beat_env = np.exp(-((t % 0.25) / 0.025))
    rng = np.random.default_rng(42)
    drums_l = 0.35 * beat_env * rng.standard_normal(n)
    drums_r = 0.35 * beat_env * rng.standard_normal(n)
    bass = 0.28 * np.sin(2.0 * np.pi * 82.4 * t)
    vocals = 0.30 * (np.sin(2.0 * np.pi * 440.0 * t) + 0.35 * np.sin(2.0 * np.pi * 880.0 * t))
    other = 0.22 * np.sin(2.0 * np.pi * 1318.5 * t)
    return {
        "drums": np.column_stack([drums_l, drums_r]).astype(np.float32),
        "bass": np.column_stack([bass, 0.9 * bass]).astype(np.float32),
        "vocals": np.column_stack([vocals, vocals]).astype(np.float32),
        "other": np.column_stack([0.85 * other, other]).astype(np.float32),
    }


def _bleed_db(estimate: np.ndarray, truth: np.ndarray) -> float:
    err = estimate.astype(np.float64) - truth.astype(np.float64)
    sig_pow = float(np.mean(truth.astype(np.float64) ** 2)) + 1e-12
    err_pow = float(np.mean(err ** 2)) + 1e-12
    return 10.0 * float(np.log10(err_pow / sig_pow))


class _InjectedFastStage:
    """Simulates a fast Demucs pass: clean on solo passages, ~-12 dB bleed on dense mixes."""

    name = "htdemucs_ft"
    stems = STEMS

    def __init__(self, truth: dict[str, np.ndarray], bleed: float = 0.25):
        self.truth = truth
        self.bleed = bleed
        self.calls = 0

    def separate_array(self, audio: np.ndarray, sample_rate: int) -> dict[str, np.ndarray]:
        self.calls += 1
        n = len(audio)
        t = {s: self.truth[s][:n] for s in STEMS}
        active = sum(float(np.mean(t[s] ** 2)) > 1e-6 for s in STEMS)
        if active <= 1:
            return {s: t[s].copy() for s in STEMS}
        b = np.float32(self.bleed)
        # Simulate cross-stem bleed and slight energy drop recovered later by residual pass.
        return {
            "drums": (t["drums"] + b * t["vocals"] - np.float32(0.05) * t["other"]).astype(np.float32),
            "bass": (t["bass"] + np.float32(0.15) * t["drums"]).astype(np.float32),
            "vocals": (np.float32(1.0 - self.bleed) * t["vocals"] + np.float32(0.12) * t["other"]).astype(np.float32),
            "other": (np.float32(0.85) * t["other"] + b * t["vocals"]).astype(np.float32),
        }


class _InjectedRoFormerStage:
    """Simulates high-precision Mel-Band RoFormer vocal extraction."""

    name = "mel_band_roformer"
    stems = ("vocals",)

    def __init__(self, truth_vocals: np.ndarray, residual_leak: float = 0.005):
        self.truth_vocals = truth_vocals
        self.residual_leak = np.float32(residual_leak)
        self.calls = 0

    def separate_array(self, audio: np.ndarray, sample_rate: int) -> dict[str, np.ndarray]:
        self.calls += 1
        n = len(audio)
        v = self.truth_vocals[:n]
        # Tiny 0.5% leakage (-46 dB) to prove real numerical improvement.
        est = ((np.float32(1.0) - self.residual_leak) * v).astype(np.float32)
        return {"vocals": est}


class _InjectedSCNetStage:
    """Simulates SCNet XL separating the float32-subtracted vocal-free instrumental."""

    name = "scnet_xl"
    stems = ("drums", "bass", "other")

    def __init__(self, truth: dict[str, np.ndarray]):
        self.truth = truth
        self.calls = 0
        self.received_inputs: list[np.ndarray] = []

    def separate_array(self, audio: np.ndarray, sample_rate: int) -> dict[str, np.ndarray]:
        self.calls += 1
        self.received_inputs.append(audio.copy())
        n = len(audio)
        d = self.truth["drums"][:n]
        b = self.truth["bass"][:n]
        # Clean extraction of drums and bass; leave remainder for other + float32 residual recovery.
        other = np.subtract(audio, np.add(d, b, dtype=np.float32), dtype=np.float32)
        return {"drums": d.copy(), "bass": b.copy(), "other": other}


def test_separation_stage_protocol_and_residual_recovery_float32():
    truth = _synthetic_stems(seconds=1.0)
    mix = sum(truth.values()).astype(np.float32)
    partial = {
        "drums": truth["drums"],
        "bass": truth["bass"],
        "vocals": truth["vocals"],
        "other": (truth["other"] * np.float32(0.7)).astype(np.float32),
    }
    recovered, residual_db = recover_residual_float32(mix, partial, target_stem="other")
    reconstructed = sum(recovered[s] for s in STEMS)
    assert np.allclose(reconstructed, mix, atol=1e-5)
    assert residual_db > -40.0  # captured the dropped 30% of 'other'
    assert isinstance(_InjectedRoFormerStage(truth["vocals"]), SeparationStage)
    assert isinstance(AudioSeparatorStage("models", "htdemucs_ft.yaml"), SeparationStage)


def test_cascade_skips_heavy_pass_on_simple_solo_passage():
    truth = _synthetic_stems(seconds=2.0)
    solo_truth = {
        "drums": truth["drums"],
        "bass": np.zeros_like(truth["drums"]),
        "vocals": np.zeros_like(truth["drums"]),
        "other": np.zeros_like(truth["drums"]),
    }
    mix = solo_truth["drums"].copy()
    fast = _InjectedFastStage(solo_truth)
    roformer = _InjectedRoFormerStage(solo_truth["vocals"])
    scnet = _InjectedSCNetStage(solo_truth)

    sep = CascadeSeparator(
        config=CascadeConfig(mode="auto", residual_recovery=True),
        fast_stage=fast,
        roformer_stage=roformer,
        scnet_stage=scnet,
    )
    res = sep.separate_array(mix, 44100)
    assert res.gated_heavy_pass is False
    assert fast.calls == 1
    assert roformer.calls == 0
    assert scnet.calls == 0
    assert res.stages_run == ("htdemucs_ft", "residual_float32")
    assert np.allclose(sum(res.stems[s] for s in STEMS), mix, atol=1e-5)


def test_cascade_triggers_on_dense_mix_and_reduces_bleed_by_20_to_35_db():
    truth = _synthetic_stems(seconds=2.0)
    mix = sum(truth.values()).astype(np.float32)
    fast = _InjectedFastStage(truth, bleed=0.25)
    roformer = _InjectedRoFormerStage(truth["vocals"], residual_leak=0.005)
    scnet = _InjectedSCNetStage(truth)

    # Baseline fast pass bleed on drums stem (contaminated by -12 dB vocals).
    fast_only = fast.separate_array(mix, 44100)
    fast_bleed_db = _bleed_db(fast_only["drums"], truth["drums"])
    overlap, bleed_metric = estimate_bleed_and_density(mix, fast_only, 44100)
    assert overlap > 0.9
    assert bleed_metric > -22.0

    # Reset and run full gated cascade.
    fast.calls = 0
    sep = CascadeSeparator(
        config=CascadeConfig(mode="auto", residual_recovery=True),
        fast_stage=fast,
        roformer_stage=roformer,
        scnet_stage=scnet,
    )
    res = sep.separate_array(mix, 44100)
    assert res.gated_heavy_pass is True
    assert fast.calls == 1 and roformer.calls == 1 and scnet.calls == 1
    assert res.stages_run == ("htdemucs_ft", "mel_band_roformer", "scnet_xl", "residual_float32")

    # Verify SCNet received exact 32-bit float subtraction (mix - vocals).
    expected_inst = np.subtract(mix, res.stems["vocals"], dtype=np.float32)
    assert np.allclose(scnet.received_inputs[0], expected_inst, atol=1e-6)

    # Verify >20 dB bleed reduction on drums and other stems + exact float32 conservation.
    cascade_drums_bleed = _bleed_db(res.stems["drums"], truth["drums"])
    cascade_other_bleed = _bleed_db(res.stems["other"], truth["other"])
    fast_other_bleed = _bleed_db(fast_only["other"], truth["other"])
    assert (fast_bleed_db - cascade_drums_bleed) >= 25.0
    assert (fast_other_bleed - cascade_other_bleed) >= 20.0
    assert np.allclose(sum(res.stems[s] for s in STEMS), mix, atol=1e-5)


def test_cascade_windowed_gating_skips_simple_window_and_cascades_dense_window():
    sr = 44100
    part = _synthetic_stems(seconds=2.0, sr=sr)
    n = len(part["drums"])
    zeros = np.zeros((n, 2), dtype=np.float32)
    # First 2s: solo drums. Second 2s: dense 4-stem mix.
    full_truth = {
        "drums": np.concatenate([part["drums"], part["drums"]], axis=0),
        "bass": np.concatenate([zeros, part["bass"]], axis=0),
        "vocals": np.concatenate([zeros, part["vocals"]], axis=0),
        "other": np.concatenate([zeros, part["other"]], axis=0),
    }
    mix = sum(full_truth.values()).astype(np.float32)

    class _SliceStage:
        def __init__(self, name, stems, fn):
            self.name = name
            self.stems = stems
            self.fn = fn
            self.calls = 0

        def separate_array(self, audio, sample_rate):
            self.calls += 1
            return self.fn(audio)

    def fast_fn(seg):
        # Detect whether vocals frequency (440 Hz) is present in this slice.
        spec = np.abs(np.fft.rfft(seg[:, 0]))
        freqs = np.fft.rfftfreq(len(seg), 1.0 / sr)
        has_vox = spec[(freqs > 420) & (freqs < 460)].max() > 0.05 * len(seg)
        if not has_vox:
            return {"drums": seg.copy(), "bass": np.zeros_like(seg),
                    "vocals": np.zeros_like(seg), "other": np.zeros_like(seg)}
        return {"drums": seg * 0.4, "bass": seg * 0.2, "vocals": seg * 0.2, "other": seg * 0.2}

    fast = _SliceStage("htdemucs_ft", STEMS, fast_fn)
    roformer = _SliceStage("mel_band_roformer", ("vocals",), lambda seg: {"vocals": seg * 0.25})
    scnet = _SliceStage(
        "scnet_xl", ("drums", "bass", "other"),
        lambda seg: {"drums": seg * 0.5, "bass": seg * 0.25, "other": seg * 0.25},
    )

    sep = CascadeSeparator(
        config=CascadeConfig(mode="auto", window_seconds=2.0, crossfade_seconds=0.05),
        fast_stage=fast,
        roformer_stage=roformer,
        scnet_stage=scnet,
    )
    res = sep.separate_array(mix, sr)
    windows = res.metadata["windows"]
    assert len(windows) >= 2
    assert windows[0]["gated_heavy_pass"] is False
    assert windows[-1]["gated_heavy_pass"] is True
    assert roformer.calls < fast.calls
    assert np.allclose(sum(res.stems[s] for s in STEMS), mix, atol=1e-5)


def test_cascade_drop_in_file_api_and_missing_optional_backend(tmp_path, monkeypatch):
    truth = _synthetic_stems(seconds=1.0)
    mix = sum(truth.values()).astype(np.float32)
    wav_in = tmp_path / "mix.wav"
    sf.write(wav_in, mix, 44100, subtype="FLOAT")

    sep = CascadeSeparator(
        config=CascadeConfig(mode="always"),
        roformer_stage=_InjectedRoFormerStage(truth["vocals"]),
        scnet_stage=_InjectedSCNetStage(truth),
    )
    out_files = sep.separate(str(wav_in), str(tmp_path / "stems"))
    assert set(out_files) == set(STEMS)
    iso = isolate(mix, 44100, {"drums"}, sep)
    assert iso.shape == mix.shape

    # Missing audio_separator raises SeparationUnavailable cleanly.
    real_import = builtins.__import__

    def no_audio_sep(name, *args, **kwargs):
        if name.startswith("audio_separator"):
            raise ImportError("No module named 'audio_separator'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_audio_sep)
    stage = AudioSeparatorStage(tmp_path, "htdemucs_ft.yaml")
    with pytest.raises(SeparationUnavailable, match="audio-separator"):
        stage.separate_array(mix, 44100)


def test_streaming_stretch_constant_ram_seamless_and_pitch_preserved():
    sr = 44100
    seconds = 12.0
    t = np.arange(int(seconds * sr), dtype=np.float32) / sr
    tone = 0.3 * np.sin(2.0 * np.pi * 440.0 * t)
    mix = np.column_stack([tone, tone]).astype(np.float32)
    tf = 0.75
    planned = round((seconds / tf) * sr)

    # Stream from a generator so the full stretched buffer is never held at once.
    def gen():
        step = 16384
        for pos in range(0, len(mix), step):
            yield mix[pos: pos + step]

    tracemalloc.start()
    total_frames = 0
    max_chunk_frames = 0
    sample_window = []
    for chunk in stream_stretch(
        gen(), sr, sr, tf, channels=2, planned_frames=planned,
        chunk_frames=32768, overlap_frames=4096, backend="auto",
    ):
        assert chunk.dtype == np.float32 and chunk.shape[1] == 2
        total_frames += len(chunk)
        max_chunk_frames = max(max_chunk_frames, len(chunk))
        if len(sample_window) < 4:
            sample_window.append(chunk)
    _cur, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert total_frames == planned
    assert max_chunk_frames <= 45000  # bounded chunk size, far below 705,600 total frames
    # Full output stereo float32 would be ~5.6 MB; chunked peak stays well bounded.
    assert peak_bytes < 4 * 1024 * 1024

    joined = np.concatenate(sample_window, axis=0)
    # Interior continuity: no click at chunk boundaries, and 440 Hz pitch preserved.
    assert np.abs(np.diff(joined[1000:-1000, 0])).max() < 0.06
    seg = joined[4096: 4096 + sr, 0]
    freqs = np.fft.rfftfreq(len(seg), 1.0 / sr)
    peak_hz = freqs[int(np.argmax(np.abs(np.fft.rfft(seg))))]
    assert abs(peak_hz - 440.0) < 5.0


def test_streaming_stretch_resampling_and_ola_fallback(monkeypatch):
    sr = 48000
    out_sr = 44100
    t = np.arange(sr * 3, dtype=np.float32) / sr
    tone = 0.3 * np.sin(2.0 * np.pi * 440.0 * t)
    mix = np.column_stack([tone, tone]).astype(np.float32)
    tf = 0.8
    planned = round((3.0 / tf) * out_sr)

    # Pure-NumPy OLA backend works without python_stretch and preserves pitch & length.
    chunks = list(stream_stretch(
        mix, sr, out_sr, tf, planned_frames=planned,
        chunk_frames=32768, overlap_frames=4096, backend="ola",
    ))
    out = np.concatenate(chunks, axis=0)
    assert out.shape == (planned, 2)
    seg = out[out_sr // 2: out_sr // 2 + out_sr, 0]
    freqs = np.fft.rfftfreq(len(seg), 1.0 / out_sr)
    peak_hz = freqs[int(np.argmax(np.abs(np.fft.rfft(seg))))]
    assert abs(peak_hz - 440.0) < 10.0

    # Auto mode falls back to 'ola' when python_stretch is absent; explicit 'signalsmith' errors cleanly.
    real_import = builtins.__import__

    def no_stretch(name, *args, **kwargs):
        if name == "python_stretch":
            raise ImportError("No module named 'python_stretch'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_stretch)
    s_auto = StreamingStretcher(2, 44100, 0.8, backend="auto")
    assert s_auto.backend == "ola"
    with pytest.raises(RuntimeError, match="python-stretch"):
        StreamingStretcher(2, 44100, 0.8, backend="signalsmith")


def test_detect_meter_and_downbeat_aligned_count_ins():
    # 3/4 waltz at 120 BPM (beat = 0.5s, bar = 1.5s), no pickup.
    b3 = np.arange(0.0, 12.01, 0.5)
    d3 = b3[::3]
    m3 = beats.detect_meter(b3, d3)
    assert m3.beats_per_bar == 3 and m3.bpm == pytest.approx(120.0) and m3.confidence == 1.0

    rungs3, info3 = plan_from_beats(12.0, b3, d3, Ladder("80-100", (80, 100)))
    assert info3.beats_per_bar == 3
    assert rungs3[0].beats_per_bar == 3 and rungs3[0].count_in_beats == 3
    assert rungs3[0].count_in_seconds == pytest.approx(3 * 0.5 / 0.8)
    assert rungs3[0].gap_seconds == pytest.approx(3 * 0.5 / 0.8)

    # 6/8 compound meter has secondary pulse accent on beat 4 (index 3).
    b6 = np.arange(0.0, 18.01, 0.5)
    d6 = b6[::6]
    m6 = beats.detect_meter(b6, d6)
    assert m6.beats_per_bar == 6
    acc6 = beats.subdivision_accents(6)
    assert acc6[0] == 1.0 and acc6[3] > acc6[1]

    # 4/4 at 120 BPM with a 1-beat pickup (first_downbeat = 0.5s):
    # count-in plays 3 beats (1.5s / tf) so first_downbeat lands squarely on Beat 1 (2.0s / tf).
    b4 = np.arange(0.0, 16.01, 0.5)
    d4 = b4[1::4]  # first downbeat at 0.5s -> 1 anacrusis beat
    m4 = beats.detect_meter(b4, d4)
    assert m4.beats_per_bar == 4 and m4.first_downbeat == pytest.approx(0.5) and m4.anacrusis_beats == 1
    rungs4, _ = plan_from_beats(16.0, b4, d4, Ladder("80-100", (80, 100)))
    assert rungs4[0].count_in_beats == 3
    assert rungs4[0].count_in_seconds == pytest.approx(1.5 / 0.8)
    # Count-in + scaled first_downbeat equals an exact whole bar at the rung tempo.
    assert (rungs4[0].count_in_seconds + m4.first_downbeat / 0.8) == pytest.approx(4 * 0.5 / 0.8)

    # Half-beat pickup (first_downbeat = 0.25s) keeps 4 clicks and pads 0.25s/tf before music.
    rungs_half = plan(16.0, 120.0, Ladder("80-100", (80, 100)), count_in=4,
                      beats_per_bar=4, first_downbeat=0.25, align_downbeat=True)
    assert rungs_half[0].count_in_beats == 4
    assert (rungs_half[0].count_in_seconds + 0.25 / 0.8) == pytest.approx(4 * 0.5 / 0.8)


def test_render_streaming_matches_planned_total_frames():
    rate = 44100
    t = np.arange(2 * rate, dtype=np.float32) / rate
    mix = np.column_stack([0.2 * np.sin(2 * np.pi * 440 * t)] * 2).astype(np.float32)
    rungs = plan(2.0, 120.0, Ladder("80-100", (80, 100)), passes=2, count_in=3, beats_per_bar=3)
    blocks = list(render_streaming(mix, rate, rate, rungs, passes=2, count_in=3, chunk_frames=16384, overlap_frames=2048))
    ref_blocks = list(drill.render(mix, rate, rate, rungs, passes=2, count_in=3))
    assert len(blocks) > 6  # streamed in bounded chunks
    assert sum(len(b) for b in blocks) == sum(len(b) for b in ref_blocks)
    assert abs(sum(len(b) for b in blocks) - round(total_seconds(rungs, passes=2) * rate)) <= 4


@needs_ffmpeg
def test_cli_drill_auto_count_in_waltz_and_backwards_compat(capsys, tmp_path, fixture_audio, monkeypatch):
    from breakdig import indexer

    # Stub 3/4 meter (3 beats per bar at 120 BPM) for the fixture audio.
    class WaltzBeats:
        def __call__(self, mono, sr):
            b = np.arange(0.0, 32.01, 0.5)
            return b, b[::3]

    class WaltzIndexer(indexer.Indexer):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            from conftest import TrueStems

            self._sep = TrueStems(fixture_audio)
            self._beats = WaltzBeats()

    monkeypatch.setattr(indexer, "Indexer", WaltzIndexer)
    home = str(tmp_path / "home")
    out = str(tmp_path / "out")
    code, stdout, stderr = run(
        capsys, "drill", str(fixture_audio["mix"]), "--home", home, "--out", out,
        "--ladder", "80-100:20", "--count-in", "auto", "--format", "wav", "--json",
    )
    assert code == 0, stderr
    (manifest,) = json.loads(stdout)
    expected = total_seconds(plan(32.0, 120.0, Ladder("80-100", (80, 100)), count_in=3, beats_per_bar=3))
    assert manifest["seconds"] == pytest.approx(expected, abs=0.1)
    assert separate.CascadeConfig(mode="auto").mode == "auto"


def test_cascade_chunk_seconds_does_not_mutate_config_and_device_skips_unloaded(tmp_path):
    truth = _synthetic_stems(seconds=2.0)
    mix = sum(truth.values()).astype(np.float32)
    wav = tmp_path / "in.wav"
    sf.write(wav, mix, 44100, subtype="FLOAT")
    fast = _InjectedFastStage(truth)
    roformer = _InjectedRoFormerStage(truth["vocals"])
    scnet = _InjectedSCNetStage(truth)
    cfg = CascadeConfig(mode="auto", window_seconds=None)
    sep = CascadeSeparator(config=cfg, fast_stage=fast, roformer_stage=roformer, scnet_stage=scnet)
    sep.separate(str(wav), str(tmp_path / "out"), chunk_seconds=1.0)
    assert sep.config is cfg and sep.config.window_seconds is None

    unloaded = AudioSeparatorStage(tmp_path, "htdemucs_ft.yaml")
    sep2 = CascadeSeparator(config=cfg, fast_stage=unloaded)
    assert sep2.device == "cpu"


def test_plan_rejects_non_finite_and_mp3_sink_abort_is_clean(tmp_path):
    ladder = Ladder("80-100", (80, 100))
    for bad_sec, bad_bpm in ((float("nan"), 120.0), (10.0, float("inf")), (10.0, float("nan"))):
        with pytest.raises(ValueError):
            plan(bad_sec, bad_bpm, ladder)
    if needs_ffmpeg.args[0]:
        return
    sink = drill.Mp3Sink(tmp_path / "aborted.mp3", 2, 44100)
    sink.write(np.zeros((4410, 2), dtype=np.float32))
    sink.abort()
    assert not (tmp_path / "aborted.mp3").exists()
    assert not (tmp_path / "aborted.mp3.part").exists()
    assert sink.enc.proc.stderr.closed

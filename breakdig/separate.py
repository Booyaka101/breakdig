"""Multi-stem separation: Demucs single-pass and fast-pass gated RoFormer/SCNet cascade."""

import contextlib
import io
import logging
import os
import random
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np
import soundfile as sf

from .db import STEMS

DEFAULT_MODEL = "htdemucs_ft.yaml"
DEFAULT_ROFORMER_MODEL = "model_bs_roformer_ep_317_sdr_12.9755.ckpt"
DEFAULT_SCNET_MODEL = "scnet_xl_ihf.ckpt"
SAMPLE_RATE = 44100
SEPARATION_SAMPLE_RATE = SAMPLE_RATE
# audio-separator concatenates chunks with no crossfade, so seams need flagging.
LONG_FILE_SECONDS = 20 * 60
CHUNK_SECONDS = 600
_FLOOR_DB = -120.0
_EPS = 1e-12


class SeparationUnavailable(RuntimeError):
    """Raised when an optional separation backend is not installed or usable."""


@runtime_checkable
class SeparationStage(Protocol):
    """Pluggable separation stage contract shared with earforge."""

    name: str
    stems: tuple[str, ...]

    def separate_array(self, audio: np.ndarray, sample_rate: int) -> dict[str, np.ndarray]:
        """Separate float32 (frames, channels) audio into {stem: float32 (frames, channels)}."""
        ...


@dataclass
class SeparationResult:
    """Structured output from a single-stage or cascaded separation pass."""

    stems: dict[str, np.ndarray]
    sample_rate: int
    stages_run: tuple[str, ...]
    gated_heavy_pass: bool
    bleed_metric_db: float | None = None
    residual_energy_db: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CascadeConfig:
    """Configuration for fast-pass gated Mel-Band RoFormer / SCNet XL separation."""

    mode: str = "auto"  # "off", "auto", or "always"
    fast_model: str = DEFAULT_MODEL
    roformer_model: str = DEFAULT_ROFORMER_MODEL
    scnet_model: str = DEFAULT_SCNET_MODEL
    shifts: int = 1
    min_active_stems: int = 2
    active_threshold_db: float = -36.0
    overlap_ratio_threshold: float = 0.15
    bleed_metric_threshold_db: float = -22.0
    residual_recovery: bool = True
    residual_target: str = "other"
    window_seconds: float | None = None
    crossfade_seconds: float = 0.05

    def __post_init__(self) -> None:
        if self.mode not in ("off", "auto", "always"):
            raise ValueError(f"cascade mode must be 'off', 'auto', or 'always', got {self.mode!r}")
        if self.residual_target not in STEMS:
            raise ValueError(f"residual_target must be one of {STEMS}, got {self.residual_target!r}")
        if self.window_seconds is not None and self.window_seconds <= 0:
            raise ValueError(f"window_seconds must be positive, got {self.window_seconds!r}")


def _as_2d_float32(audio: np.ndarray) -> np.ndarray:
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.ndim != 2:
        raise ValueError(f"expected 1D or 2D audio array, got shape {arr.shape}")
    return np.ascontiguousarray(arr, dtype=np.float32)


def _match_shape(stem: np.ndarray, target_shape: tuple[int, int]) -> np.ndarray:
    frames, channels = target_shape
    arr = _as_2d_float32(stem)
    if arr.shape[1] != channels:
        if arr.shape[1] == 1:
            arr = np.repeat(arr, channels, axis=1)
        elif channels == 1:
            arr = arr.mean(axis=1, keepdims=True)
        else:
            arr = arr[:, :channels]
    if len(arr) > frames:
        arr = arr[:frames]
    elif len(arr) < frames:
        arr = np.pad(arr, ((0, frames - len(arr)), (0, 0)))
    return np.ascontiguousarray(arr, dtype=np.float32)


def _rms_db(audio: np.ndarray) -> float:
    arr = np.asarray(audio, dtype=np.float64)
    if arr.size == 0:
        return _FLOOR_DB
    power = float(np.mean(arr * arr))
    return max(10.0 * float(np.log10(power + _EPS)), _FLOOR_DB)


def _zero_stems(shape: tuple[int, int]) -> dict[str, np.ndarray]:
    return {s: np.zeros(shape, dtype=np.float32) for s in STEMS}


def recover_residual_float32(
    mix: np.ndarray,
    stems: dict[str, np.ndarray],
    target_stem: str = "other",
) -> tuple[dict[str, np.ndarray], float]:
    """Recover exact 32-bit float subtraction residual into ``target_stem``.

    Guarantees float32 sum conservation: ``sum(out[s] for s in STEMS) == mix``
    up to float32 rounding so transients and harmonics are never dropped.
    Returns ``(updated_stems, residual_energy_db)`` where ``residual_energy_db``
    is the RMS level (dB) of the residual prior to folding it back in.
    """
    if target_stem not in STEMS:
        raise ValueError(f"target_stem must be one of {STEMS}, got {target_stem!r}")
    mix32 = _as_2d_float32(mix)
    out = {
        s: _match_shape(stems[s], mix32.shape) if s in stems else np.zeros(mix32.shape, dtype=np.float32)
        for s in STEMS
    }
    total = np.zeros(mix32.shape, dtype=np.float32)
    for s in STEMS:
        np.add(total, out[s], out=total, dtype=np.float32)
    residual = np.subtract(mix32, total, dtype=np.float32)
    residual_db = _rms_db(residual)
    out[target_stem] = np.add(out[target_stem], residual, dtype=np.float32)
    return out, residual_db


def estimate_bleed_and_density(
    mix: np.ndarray,
    stems: dict[str, np.ndarray],
    sample_rate: int,
    *,
    hop_seconds: float = 0.05,
    active_threshold_db: float = -36.0,
    min_active_stems: int = 2,
) -> tuple[float, float]:
    """Estimate multi-stem overlap ratio and cross-stem bleed level (dB) on a fast pass.

    Returns ``(overlap_ratio, bleed_metric_db)``:
    - ``overlap_ratio`` is the fraction of active mix frames where at least
      ``min_active_stems`` stems carry energy above ``active_threshold_db``
      relative to the mix frame power.
    - ``bleed_metric_db`` is the stronger of (a) maximum normalized pairwise
      cross-stem correlation in active frames and (b) 32-bit float reconstruction
      residual ratio relative to the mix, expressed in dB.
    """
    mix32 = _as_2d_float32(mix)
    if mix32.shape[0] == 0:
        return 0.0, _FLOOR_DB
    matched = {s: _match_shape(stems.get(s, np.zeros(mix32.shape, dtype=np.float32)), mix32.shape) for s in STEMS}

    hop = max(1, round(hop_seconds * sample_rate))
    n_frames = max(1, mix32.shape[0] // hop)
    usable = n_frames * hop if mix32.shape[0] >= hop else mix32.shape[0]
    mix_mono = mix32[:usable].mean(axis=1, dtype=np.float64)
    if usable >= hop:
        mix_pow = (mix_mono.reshape(n_frames, hop) ** 2).mean(axis=1)
    else:
        mix_pow = np.array([float(np.mean(mix_mono ** 2))], dtype=np.float64)

    peak_pow = float(mix_pow.max(initial=0.0))
    if peak_pow <= 1e-10:
        return 0.0, _FLOOR_DB

    rel_floor = 10.0 ** (active_threshold_db / 10.0)
    active_mix = mix_pow > max(peak_pow * rel_floor, 1e-10)
    if not np.any(active_mix):
        return 0.0, _FLOOR_DB

    stem_monos = {}
    active_counts = np.zeros(len(mix_pow), dtype=np.int32)
    for s in STEMS:
        sm = matched[s][:usable].mean(axis=1, dtype=np.float64)
        stem_monos[s] = sm
        if usable >= hop:
            sp = (sm.reshape(n_frames, hop) ** 2).mean(axis=1)
        else:
            sp = np.array([float(np.mean(sm ** 2))], dtype=np.float64)
        active_counts += (sp > np.maximum(mix_pow * rel_floor, 1e-10)).astype(np.int32)

    overlap_ratio = float(np.mean(active_counts[active_mix] >= min_active_stems))

    # Pairwise waveform correlation across stems with non-trivial energy (> -60 dB vs mix).
    mix_energy = float(np.dot(mix_mono, mix_mono))
    stem_energies = {s: float(np.dot(stem_monos[s], stem_monos[s])) for s in STEMS}
    min_pair_energy = max(mix_energy * 1e-6, _EPS)
    max_corr = 0.0
    names = list(STEMS)
    for i in range(len(names)):
        ei = stem_energies[names[i]]
        if ei < min_pair_energy:
            continue
        ai = stem_monos[names[i]]
        for j in range(i + 1, len(names)):
            ej = stem_energies[names[j]]
            if ej < min_pair_energy:
                continue
            corr = abs(float(np.dot(ai, stem_monos[names[j]]))) / float(np.sqrt(ei * ej) + _EPS)
            max_corr = max(max_corr, corr)

    corr_db = max(20.0 * float(np.log10(max_corr + _EPS)), _FLOOR_DB) if max_corr > 0.0 else _FLOOR_DB

    # Also measure float32 reconstruction residual relative to mix.
    total = np.zeros(mix32.shape, dtype=np.float32)
    for s in STEMS:
        np.add(total, matched[s], out=total, dtype=np.float32)
    residual = np.subtract(mix32, total, dtype=np.float32)
    res_ratio = float(np.sqrt(np.mean(residual.astype(np.float64) ** 2) / (np.mean(mix32.astype(np.float64) ** 2) + _EPS)))
    res_db = max(20.0 * float(np.log10(res_ratio + _EPS)), _FLOOR_DB) if res_ratio > 1e-6 else _FLOOR_DB

    return overlap_ratio, max(corr_db, res_db)


def _normalize_stem_key(filename_stem: str) -> str | None:
    low = filename_stem.lower()
    for s in STEMS:
        if low == s or low.endswith(f"_{s}") or f"({s})" in low:
            return s
    if "instrumental" in low or "no_vocals" in low:
        return "instrumental"
    return None


def _build_audio_separator(model_dir: str | Path, model: str, shifts: int = 1, stage_label: str = "") -> Any:
    """Instantiate and load an audio-separator model with breakdig's non-normalising settings."""
    try:
        from audio_separator.separator import Separator as _Sep
    except ImportError as e:
        ctx = f" to load stage '{stage_label}' ({model})" if stage_label else ""
        raise SeparationUnavailable(
            f"audio-separator is required{ctx}. Install it with: pip install 'audio-separator[gpu]'"
        ) from e
    # onnxruntime prints a line about CUDA DLLs to stdout while this loads.
    with contextlib.redirect_stdout(io.StringIO()):
        sep = _Sep(
            log_level=logging.ERROR,
            model_file_dir=str(model_dir),
            use_soundfile=True,
            # Stems are peak-normalised one by one above this threshold, which
            # would skew stem-vs-mix levels. The indexer feeds a -6 dB copy so
            # nothing gets near 1.0 and this never triggers.
            normalization_threshold=1.0,
            sample_rate=SAMPLE_RATE,
            demucs_params={"segment_size": "Default", "shifts": shifts, "overlap": 0.25,
                           "segments_enabled": True},
        )
        sep.load_model(model)
    return sep


class Separator:
    """Single-model four-stem separator backed by audio-separator (default Demucs)."""

    def __init__(self, model_dir: str | Path, model: str = DEFAULT_MODEL, shifts: int = 1):
        self.model = model
        self._sep = _build_audio_separator(model_dir, model, shifts=shifts)

    @property
    def device(self) -> str:
        return str(self._sep.torch_device)

    def separate(self, wav_path: str, out_dir: str, chunk_seconds: float | None = None) -> dict[str, str]:
        """Separate wav_path into out_dir and return {stem: path} for the four stems."""
        # Chunked runs return paths that already include a relative out_dir, unchunked ones do not.
        out_dir = os.path.abspath(out_dir)
        self._sep.chunk_duration = chunk_seconds
        self._sep.output_dir = out_dir
        if self._sep.model_instance is not None:
            self._sep.model_instance.output_dir = out_dir
        names = {s.capitalize(): s for s in STEMS}
        # Demucs separates at a random time offset, which moves bleed levels by up to
        # 20 dB on real records; a fixed seed makes re-indexing give the same bars.
        random.seed(0)
        # Demucs hardcodes a tqdm bar per file; keep it off the caller's console.
        with contextlib.redirect_stderr(io.StringIO()):
            files = self._sep.separate(wav_path, custom_output_names=names)
        found = {}
        for f in files:
            p = f if os.path.isabs(f) else os.path.join(out_dir, f)
            stem = Path(p).stem.lower()
            if stem in STEMS:
                found[stem] = p
        missing = [s for s in STEMS if s not in found]
        if missing:
            raise RuntimeError(f"model {self.model} did not produce stems: {', '.join(missing)}")
        return found


class AudioSeparatorStage:
    """Lazy audio-separator adapter conforming to the SeparationStage protocol."""

    def __init__(
        self,
        model_dir: str | Path,
        model: str,
        *,
        name: str | None = None,
        stems: tuple[str, ...] = STEMS,
        shifts: int = 1,
    ):
        self.model_dir = Path(model_dir)
        self.model = model
        self.name = name or Path(model).stem
        self.stems = tuple(stems)
        self.shifts = shifts
        self._sep: Any = None

    def _ensure_loaded(self) -> Any:
        if self._sep is None:
            self._sep = _build_audio_separator(
                self.model_dir, self.model, shifts=self.shifts, stage_label=self.name,
            )
        return self._sep

    @property
    def device(self) -> str:
        return str(self._sep.torch_device) if self._sep is not None else "unloaded"

    def separate_array(self, audio: np.ndarray, sample_rate: int) -> dict[str, np.ndarray]:
        sep = self._ensure_loaded()
        x = _as_2d_float32(audio)
        with tempfile.TemporaryDirectory(prefix="breakdig-stage-") as tmp:
            in_wav = os.path.join(tmp, "input.wav")
            sf.write(in_wav, x, sample_rate, subtype="FLOAT")
            sep.chunk_duration = None
            sep.output_dir = tmp
            if sep.model_instance is not None:
                sep.model_instance.output_dir = tmp
            names = {s.capitalize(): s for s in self.stems}
            random.seed(0)
            with contextlib.redirect_stderr(io.StringIO()):
                files = sep.separate(in_wav, custom_output_names=names)
            out: dict[str, np.ndarray] = {}
            for f in files:
                p = f if os.path.isabs(f) else os.path.join(tmp, f)
                key = _normalize_stem_key(Path(p).stem)
                if key in self.stems:
                    data, _ = sf.read(p, dtype="float32", always_2d=True)
                    out[key] = _match_shape(data, x.shape)
        missing = [s for s in self.stems if s not in out]
        if missing:
            raise RuntimeError(f"stage {self.name} ({self.model}) did not produce stems: {', '.join(missing)}")
        return out


class CascadeSeparator:
    """Fast-pass gated Mel-Band RoFormer + SCNet XL cascade with float32 residual recovery.

    In ``auto`` mode, runs the fast 4-stem stage first and measures mix density and
    cross-stem bleed. Simple passages (e.g. solo drum breaks) skip the heavy stages
    entirely; dense/bleeding mixes trigger sequential Mel-Band RoFormer vocal
    extraction, exact 32-bit float subtraction (``instrumental = mix - vocals``),
    SCNet XL separation of the vocal-free instrumental, and 32-bit float residual
    recovery.
    """

    def __init__(
        self,
        model_dir: str | Path | None = None,
        *,
        config: CascadeConfig | None = None,
        fast_stage: SeparationStage | None = None,
        roformer_stage: SeparationStage | None = None,
        scnet_stage: SeparationStage | None = None,
    ):
        self.model_dir = Path(model_dir) if model_dir is not None else None
        self.config = config or CascadeConfig()
        self._fast_stage = fast_stage
        self._roformer_stage = roformer_stage
        self._scnet_stage = scnet_stage
        self.last_result: SeparationResult | None = None

    def _resolve_stage(
        self,
        attr: str,
        name: str,
        model: str,
        stems: tuple[str, ...],
        shifts: int = 1,
    ) -> SeparationStage:
        stage = getattr(self, attr)
        if stage is None:
            if self.model_dir is None:
                raise SeparationUnavailable(f"model_dir is required when no {name} stage is injected")
            stage = AudioSeparatorStage(self.model_dir, model, name=name, stems=stems, shifts=shifts)
            setattr(self, attr, stage)
        return stage

    @property
    def device(self) -> str:
        for stage in (self._fast_stage, self._roformer_stage, self._scnet_stage):
            if stage is not None and hasattr(stage, "device"):
                dev = str(stage.device)
                if dev != "unloaded":
                    return dev
        return "cpu"

    def _run_heavy_cascade(self, mix32: np.ndarray, sample_rate: int) -> tuple[dict[str, np.ndarray], list[str]]:
        roformer = self._resolve_stage(
            "_roformer_stage", "mel_band_roformer", self.config.roformer_model, ("vocals",),
        )
        scnet = self._resolve_stage(
            "_scnet_stage", "scnet_xl", self.config.scnet_model, ("drums", "bass", "other"),
        )

        vocal_out = roformer.separate_array(mix32, sample_rate)
        if "vocals" not in vocal_out:
            raise RuntimeError(f"vocal stage {roformer.name} did not produce 'vocals'")
        vocals = _match_shape(vocal_out["vocals"], mix32.shape)

        # 32-bit float subtraction removes vocals before separating the instrumental bed.
        instrumental = np.subtract(mix32, vocals, dtype=np.float32)
        inst_out = scnet.separate_array(instrumental, sample_rate)

        stems: dict[str, np.ndarray] = {"vocals": vocals}
        for s in ("drums", "bass", "other"):
            if s in inst_out:
                stems[s] = _match_shape(inst_out[s], mix32.shape)
            else:
                stems[s] = np.zeros(mix32.shape, dtype=np.float32)
        return stems, [roformer.name, scnet.name]

    def _separate_clip(self, mix32: np.ndarray, sample_rate: int) -> SeparationResult:
        cfg = self.config
        stages_run: list[str] = []
        overlap_ratio = 0.0
        bleed_db = _FLOOR_DB
        gated_heavy = False

        if cfg.mode == "always":
            stems, heavy_names = self._run_heavy_cascade(mix32, sample_rate)
            stages_run.extend(heavy_names)
            gated_heavy = True
            overlap_ratio, bleed_db = estimate_bleed_and_density(
                mix32, stems, sample_rate,
                active_threshold_db=cfg.active_threshold_db,
                min_active_stems=cfg.min_active_stems,
            )
        else:
            fast = self._resolve_stage(
                "_fast_stage", "htdemucs_ft", cfg.fast_model, STEMS, shifts=cfg.shifts,
            )
            raw_fast = fast.separate_array(mix32, sample_rate)
            stems = {
                s: _match_shape(raw_fast[s], mix32.shape) if s in raw_fast else np.zeros(mix32.shape, dtype=np.float32)
                for s in STEMS
            }
            stages_run.append(fast.name)
            overlap_ratio, bleed_db = estimate_bleed_and_density(
                mix32, stems, sample_rate,
                active_threshold_db=cfg.active_threshold_db,
                min_active_stems=cfg.min_active_stems,
            )
            need_heavy = (
                cfg.mode == "auto"
                and (overlap_ratio >= cfg.overlap_ratio_threshold or bleed_db >= cfg.bleed_metric_threshold_db)
            )
            if need_heavy:
                stems, heavy_names = self._run_heavy_cascade(mix32, sample_rate)
                stages_run.extend(heavy_names)
                gated_heavy = True

        residual_db: float | None = None
        if cfg.residual_recovery:
            stems, residual_db = recover_residual_float32(mix32, stems, target_stem=cfg.residual_target)
            stages_run.append("residual_float32")

        return SeparationResult(
            stems=stems,
            sample_rate=sample_rate,
            stages_run=tuple(stages_run),
            gated_heavy_pass=gated_heavy,
            bleed_metric_db=bleed_db,
            residual_energy_db=residual_db,
            metadata={"overlap_ratio": overlap_ratio},
        )

    def _separate_windowed(
        self,
        mix32: np.ndarray,
        sample_rate: int,
        *,
        window_seconds: float | None = None,
    ) -> SeparationResult:
        cfg = self.config
        win_sec = cfg.window_seconds if window_seconds is None else window_seconds
        win_frames = max(1, round((win_sec or 0.0) * sample_rate))
        if win_frames >= mix32.shape[0]:
            return self._separate_clip(mix32, sample_rate)

        fade_frames = min(max(0, round(cfg.crossfade_seconds * sample_rate)), win_frames // 4)
        hop = max(1, win_frames - fade_frames)
        accum = _zero_stems(mix32.shape)
        weight = np.zeros((mix32.shape[0], 1), dtype=np.float32)

        stages_seen: list[str] = []
        window_meta: list[dict[str, Any]] = []
        any_heavy = False
        max_bleed = _FLOOR_DB
        pos = 0
        while pos < mix32.shape[0]:
            end = min(pos + win_frames, mix32.shape[0])
            seg = mix32[pos:end]
            res = self._separate_clip(seg, sample_rate)
            any_heavy = any_heavy or res.gated_heavy_pass
            if res.bleed_metric_db is not None and res.bleed_metric_db > max_bleed:
                max_bleed = res.bleed_metric_db
            for name in res.stages_run:
                if name not in stages_seen:
                    stages_seen.append(name)
            window_meta.append({
                "start_frame": pos,
                "end_frame": end,
                "gated_heavy_pass": res.gated_heavy_pass,
                "overlap_ratio": res.metadata.get("overlap_ratio", 0.0),
                "bleed_metric_db": res.bleed_metric_db,
            })

            w = np.ones((len(seg), 1), dtype=np.float32)
            if pos > 0 and fade_frames > 0:
                n = min(fade_frames, len(seg))
                w[:n, 0] = np.linspace(0.0, 1.0, n, dtype=np.float32)
            if end < mix32.shape[0] and fade_frames > 0:
                n = min(fade_frames, len(seg))
                w[-n:, 0] *= np.linspace(1.0, 0.0, n, dtype=np.float32)
            for s in STEMS:
                accum[s][pos:end] += res.stems[s] * w
            weight[pos:end] += w
            if end >= mix32.shape[0]:
                break
            pos += hop

        weight = np.maximum(weight, 1e-6)
        stems = {s: (accum[s] / weight).astype(np.float32) for s in STEMS}
        residual_db: float | None = None
        if cfg.residual_recovery:
            stems, residual_db = recover_residual_float32(mix32, stems, target_stem=cfg.residual_target)
            if "residual_float32" not in stages_seen:
                stages_seen.append("residual_float32")
        return SeparationResult(
            stems=stems,
            sample_rate=sample_rate,
            stages_run=tuple(stages_seen),
            gated_heavy_pass=any_heavy,
            bleed_metric_db=max_bleed,
            residual_energy_db=residual_db,
            metadata={"windows": window_meta},
        )

    def separate_array(
        self,
        audio: np.ndarray,
        sample_rate: int = SAMPLE_RATE,
        *,
        window_seconds: float | None = None,
    ) -> SeparationResult:
        """Separate float32 audio array through the gated cascade and return SeparationResult."""
        mix32 = _as_2d_float32(audio)
        win_sec = self.config.window_seconds if window_seconds is None else float(window_seconds)
        if win_sec is not None:
            result = self._separate_windowed(mix32, sample_rate, window_seconds=win_sec)
        else:
            result = self._separate_clip(mix32, sample_rate)
        self.last_result = result
        return result

    def separate(self, wav_path: str, out_dir: str, chunk_seconds: float | None = None) -> dict[str, str]:
        """Drop-in file-based separation matching Separator.separate()."""
        out_dir = os.path.abspath(out_dir)
        os.makedirs(out_dir, exist_ok=True)
        audio, sr = sf.read(wav_path, dtype="float32", always_2d=True)
        win_sec = float(chunk_seconds) if (chunk_seconds is not None and self.config.window_seconds is None) else None
        result = self.separate_array(audio, sr, window_seconds=win_sec)
        found: dict[str, str] = {}
        for s in STEMS:
            p = os.path.join(out_dir, f"{s}.wav")
            sf.write(p, result.stems[s], sr, subtype="FLOAT")
            found[s] = p
        return found


"""Beat, downbeat, and meter tracking with beat_this."""

import warnings
from collections import Counter
from dataclasses import dataclass
from itertools import pairwise

import numpy as np

# beat_this pulls in rotary_embedding_torch, which warns about a torch API rename on import.
warnings.filterwarnings("ignore", category=FutureWarning, module="rotary_embedding_torch")

MIN_DOWNBEATS = 8
MIN_BEATS_PER_BAR = 2
MAX_BEATS_PER_BAR = 12


@dataclass(frozen=True)
class MeterInfo:
    """Detected meter and downbeat alignment derived from beat/downbeat grids."""

    beats_per_bar: int
    bpm: float
    beat_seconds: float
    first_downbeat: float
    anacrusis_beats: int = 0
    confidence: float = 0.0


class BeatTracker:
    def __init__(self):
        import torch
        from beat_this.inference import Audio2Beats

        self.device = ("cuda" if torch.cuda.is_available() else "cpu")
        # Audio2Beats is File2Beats minus the file loading; the mix is already decoded.
        self._model = Audio2Beats(checkpoint_path="final0", device=self.device, dbn=False)

    def __call__(self, mono: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
        beats, downbeats = self._model(mono, sr)
        beats = refine(np.asarray(beats, dtype=np.float64), mono, sr)
        downbeats = np.asarray(downbeats, dtype=np.float64)
        # Keep downbeats locked onto the refined beat they came from.
        if len(beats) and len(downbeats):
            downbeats = beats[nearest(beats, downbeats)]
        return beats, np.unique(downbeats)


def nearest(sorted_times: np.ndarray, times: np.ndarray) -> np.ndarray:
    """The index of the closest of sorted_times to each of times, the earlier one on a tie."""
    if len(sorted_times) == 1:
        return np.zeros(len(times), dtype=np.intp)
    i = np.clip(np.searchsorted(sorted_times, times), 1, len(sorted_times) - 1)
    return np.where(times - sorted_times[i - 1] <= sorted_times[i] - times, i - 1, i)


def detect_meter(
    beats: np.ndarray,
    downbeats: np.ndarray,
    *,
    default_beats_per_bar: int = 4,
    default_bpm: float = 120.0,
) -> MeterInfo:
    """Infer beats-per-bar, tempo, first downbeat, and anacrusis from beat/downbeat arrays."""
    b = np.sort(np.asarray(beats, dtype=np.float64))
    d = np.sort(np.asarray(downbeats, dtype=np.float64))
    beat_sec = float(np.median(np.diff(b))) if len(b) > 1 else 60.0 / default_bpm
    if not np.isfinite(beat_sec) or beat_sec <= 0.0:
        beat_sec = 60.0 / default_bpm
    bpm = 60.0 / beat_sec
    first_db = float(d[0]) if len(d) else 0.0
    tol = 0.25 * beat_sec
    anacrusis = int(np.sum(b < first_db - tol)) if (len(b) and len(d)) else 0

    if len(d) < 2:
        return MeterInfo(default_beats_per_bar, bpm, beat_sec, first_db, anacrusis, 0.0)

    counts: list[int] = []
    for start, end in pairwise(d):
        if end <= start:
            continue
        if len(b) >= 2:
            n = int(np.sum((b >= start - tol) & (b < end - tol)))
        else:
            n = round((end - start) / beat_sec)
        if MIN_BEATS_PER_BAR <= n <= MAX_BEATS_PER_BAR:
            counts.append(n)

    if not counts:
        bar_sec = float(np.median(np.diff(d)))
        est = round(bar_sec / beat_sec) if bar_sec > 0 else default_beats_per_bar
        est = max(MIN_BEATS_PER_BAR, min(MAX_BEATS_PER_BAR, est))
        return MeterInfo(est, bpm, beat_sec, first_db, anacrusis, 0.0)

    tally = Counter(counts)
    top_freq = max(tally.values())
    med = float(np.median(counts))
    # Tie-break toward the count closest to the median bar length.
    best = min((k for k, v in tally.items() if v == top_freq), key=lambda k: (abs(k - med), k))
    confidence = top_freq / len(counts)
    return MeterInfo(best, bpm, beat_sec, first_db, anacrusis, confidence)


def subdivision_accents(beats_per_bar: int) -> tuple[float, ...]:
    """Musical click accent pattern (0..1) for one bar of `beats_per_bar` beats."""
    n = max(1, int(beats_per_bar))
    if n == 1:
        return (1.0,)
    weights = [0.55] * n
    weights[0] = 1.0
    if n == 6:
        weights[3] = 0.78  # compound duple (6/8) secondary pulse
    elif n == 9:
        weights[3] = weights[6] = 0.75
    elif n == 12:
        weights[3] = weights[6] = weights[9] = 0.75
    elif n == 5:
        weights[3] = 0.72
    elif n == 7:
        weights[4] = 0.72
    return tuple(weights)


def refine(times: np.ndarray, mono: np.ndarray, sr: int, radius: float = 0.025) -> np.ndarray:
    """Move each beat onto the sharpest energy rise within +-radius seconds.

    beat_this works on 20 ms frames, which is enough for tempo but audible as a
    flam or a clipped attack when you cut a loop on it. A beat with no clear
    onset nearby is left where it was."""
    hop = max(1, sr // 1000)
    n = len(mono) // hop
    if n == 0 or len(times) == 0:
        return times
    frames = mono[: n * hop].reshape(n, hop).astype(np.float64)
    energy = np.log10((frames ** 2).mean(axis=1) + 1e-10)
    # Rise over 3 ms rather than 1 ms, so a single noisy frame can't win. Before the
    # file counts as silence, so a hit on the very first sample is still an onset.
    padded = np.concatenate([np.full(3, -10.0), energy])
    rise = padded[3:] - padded[:-3]
    out = times.copy()
    fps = sr / hop
    r = int(round(radius * fps))
    for i, t in enumerate(times):
        c = int(round(t * fps))
        lo, hi = max(0, c - r), min(n, c + r + 1)
        if hi - lo < 3:
            continue
        j = lo + int(np.argmax(rise[lo:hi]))
        # A rise of 0.5 in log10 energy is ~5 dB inside 3 ms: a real attack.
        if rise[j] >= 0.5:
            # The rise peaks at the end of the 3 ms window; the attack starts at its beginning.
            out[i] = max(0, j - 3) * hop / sr
    return out


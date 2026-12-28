"""Practice drills: a tempo ladder rendered into one plain audio file per song.

Each rung of the ladder is a click count-in, the song stretched to that rung's
speed, and a bar or so of silence, so the file trains the same way Anytune's
Step-It-Up loop trainer plays: one tempo per repetition, climbing to full speed.
Stretching uses constant-RAM chunked Signalsmith Stretch through python-stretch
(or a pure-NumPy overlap-add fallback when python-stretch is unavailable), whose
timeFactor is the speed multiplier: timeFactor 0.7 makes the pass 1/0.7 times as
long, which plays at 70% speed.
"""

import math
import os
import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr
from mutagen.id3 import COMM, ID3, TALB, TIT2, TLEN, TPE1
from mutagen.wave import WAVE

from . import __version__, mp3
from .beats import MeterInfo, detect_meter, subdivision_accents
from .export import add_cues, capped_name

DEFAULT_LADDER = "70-100:5"
# At or above this a rung sits inside Signalsmith Stretch's 0.75x-1.5x sweet spot.
SWEET_SPOT_FLOOR = 65
DEFAULT_BPM = 120.0
BAR_BEATS = 4
CLICK_SECONDS = 0.030
FADE_SECONDS = 0.005
# Beat 1 of the count-in is louder and higher, secondary meter pulses sit in between.
ACCENT_CLICK = (1568.0, 0.85)
SECONDARY_CLICK = (1318.5, 0.70)
NORMAL_CLICK = (1046.5, 0.55)
SEPARATOR_BEEP = (880.0, 0.15, 0.15)  # hertz, beep length, silence between the two beeps
DEFAULT_STREAM_CHUNK_FRAMES = 44100 * 8  # ~2.8 MB stereo float32 constant working buffer
DEFAULT_STREAM_OVERLAP_FRAMES = 12288


@dataclass(frozen=True)
class Ladder:
    label: str  # as typed, without the step, e.g. '70-100'
    percents: tuple[int, ...]


def parse_ladder(text: str) -> Ladder:
    """'70-100:5' into the rung speeds 70, 75, ..., 100. The end speed is always a rung."""
    rest, _, step_text = text.partition(":")
    try:
        start, end = (int(x) for x in rest.split("-"))
        step = int(step_text) if step_text else 5
    except ValueError:
        raise ValueError(f"--ladder takes START-END:STEP like {DEFAULT_LADDER}, got {text!r}") from None
    if not 50 <= start < end <= 100:
        raise ValueError(f"--ladder speeds must satisfy 50 <= start < end <= 100, got {text!r}")
    if not 1 <= step <= 20:
        raise ValueError(f"--ladder step must be 1 to 20, got {text!r}")
    percents = list(range(start, end, step))
    if percents[-1] != end:
        percents.append(end)
    return Ladder(f"{start}-{end}", tuple(percents))


@dataclass(frozen=True)
class Rung:
    percent: int
    time_factor: float  # percent / 100: the speed the pass plays at
    pass_seconds: float  # the drilled audio at this rung's speed
    count_in_seconds: float  # the clicks before the pass
    gap_seconds: float  # the silence after each pass but the file's very last one
    offset: float  # where this rung's count-in starts in the output
    beats_per_bar: int = BAR_BEATS
    count_in_beats: int = BAR_BEATS
    beat_seconds: float = 0.0


def _aligned_count_in_beats_and_seconds(
    beat: float,
    beats_per_bar: int,
    count_in: int,
    first_downbeat: float,
    align_downbeat: bool,
) -> tuple[int, float]:
    """Return (click_count, base_count_in_seconds) at 100% speed."""
    if not align_downbeat or first_downbeat <= 1e-6:
        return count_in, count_in * beat
    bar_sec = beats_per_bar * beat
    min_beats = max(2, count_in - beats_per_bar + 1) if count_in >= beats_per_bar else max(2, count_in)
    min_sec = min_beats * beat
    bars = max(1, math.ceil((first_downbeat + min_sec - 1e-9) / bar_sec))
    base_sec = bars * bar_sec - first_downbeat
    # Count every beat index k >= 0 with k * beat strictly before the music enters.
    clicks = math.floor((base_sec - 1e-9) / beat) + 1
    return max(1, clicks), base_sec


def plan(song_seconds: float, bpm: float, ladder: Ladder, passes: int = 1,
         count_in: int = 4, gap_bars: int = 1, *, beats_per_bar: int = BAR_BEATS,
         first_downbeat: float = 0.0, align_downbeat: bool = False) -> list[Rung]:
    """The rungs of one drill, in playing order, pure and deterministic.

    Each rung contributes its count-in, then `passes` passes with a gap after
    every pass but the file's very last one. The count-in and the gap run at the
    rung's own tempo, so the click always matches what follows. A bar defaults to
    four beats at the song's bpm, or `beats_per_bar` when a detected meter is given."""
    if not math.isfinite(song_seconds) or song_seconds <= 0:
        raise ValueError(f"nothing to drill: the song is {song_seconds:.3f}s long")
    if not math.isfinite(bpm) or bpm <= 0:
        raise ValueError(f"a drill needs a tempo, got {bpm:g} BPM")
    if beats_per_bar < 1:
        raise ValueError(f"beats_per_bar must be 1 or more, got {beats_per_bar}")
    beat = 60.0 / bpm
    click_count, base_ci_sec = _aligned_count_in_beats_and_seconds(
        beat, beats_per_bar, count_in, first_downbeat, align_downbeat
    )
    rungs = []
    t = 0.0
    for i, percent in enumerate(ladder.percents):
        tf = percent / 100.0
        rung_beat = beat / tf
        gap_seconds = gap_bars * beats_per_bar * rung_beat
        last = i == len(ladder.percents) - 1
        rung = Rung(
            percent, tf, song_seconds / tf, base_ci_sec / tf, gap_seconds, t,
            beats_per_bar=beats_per_bar, count_in_beats=click_count, beat_seconds=rung_beat,
        )
        rungs.append(rung)
        # count-in, every pass with its gap, then the final rung's trailing gap back off.
        t += rung.count_in_seconds + passes * (rung.pass_seconds + gap_seconds)
        if last:
            t -= gap_seconds
    return rungs


def plan_from_beats(
    song_seconds: float,
    beats: np.ndarray,
    downbeats: np.ndarray,
    ladder: Ladder,
    *,
    passes: int = 1,
    count_in: int | None = None,
    gap_bars: int = 1,
    default_bpm: float = DEFAULT_BPM,
    align_downbeat: bool = True,
) -> tuple[list[Rung], MeterInfo]:
    """Plan a drill directly from detected beats and downbeats.

    Infers beats-per-bar, tempo, and first downbeat via ``detect_meter`` and
    aligns the count-in clicks so the song's first downbeat lands on beat 1.
    """
    meter = detect_meter(beats, downbeats, default_beats_per_bar=BAR_BEATS, default_bpm=default_bpm)
    chosen_count_in = meter.beats_per_bar if count_in is None else count_in
    rungs = plan(
        song_seconds,
        meter.bpm,
        ladder,
        passes=passes,
        count_in=chosen_count_in,
        gap_bars=gap_bars,
        beats_per_bar=meter.beats_per_bar,
        first_downbeat=meter.first_downbeat,
        align_downbeat=align_downbeat,
    )
    return rungs, meter


def total_seconds(rungs: list[Rung], passes: int = 1) -> float:
    """What render() adds up to, including every count-in and gap."""
    t = sum(r.count_in_seconds + passes * (r.pass_seconds + r.gap_seconds) for r in rungs)
    return t - rungs[-1].gap_seconds if rungs else 0.0


def click(rate: int, freq: float, amplitude: float) -> np.ndarray:
    """A short decaying burst: how a metronome sounds, rather than a square edge."""
    t = np.arange(round(CLICK_SECONDS * rate)) / rate
    return (amplitude * np.sin(2 * np.pi * freq * t) * np.exp(-t / 0.008)).astype(np.float32)


def _place(buf: np.ndarray, sound: np.ndarray, frame: int) -> None:
    n = min(len(sound), len(buf) - frame)
    if n > 0:
        buf[frame: frame + n] += sound[:n, None]


def _count_in(rung: Rung, count: int, rate: int, channels: int) -> np.ndarray:
    """Clicks on each beat of the count-in at the rung's own tempo.

    Beat 1 of each bar is accented, compound/asymmetric secondary pulses get a
    mid accent, and every click lands on a whole frame.
    """
    buf = np.zeros((round(rung.count_in_seconds * rate), channels), dtype=np.float32)
    n_clicks = rung.count_in_beats if rung.beat_seconds > 0 else count
    beat = rung.beat_seconds if rung.beat_seconds > 0 else rung.count_in_seconds / max(1, count)
    accents = subdivision_accents(rung.beats_per_bar)
    accent = click(rate, *ACCENT_CLICK)
    secondary = click(rate, *SECONDARY_CLICK)
    normal = click(rate, *NORMAL_CLICK)
    for beat_index in range(n_clicks):
        weight = accents[beat_index % len(accents)]
        if weight >= 0.95:
            sound = accent
        elif weight >= 0.65:
            sound = secondary
        else:
            sound = normal
        _place(buf, sound, round(beat_index * beat * rate))
    return buf


def _fade_edges(y: np.ndarray, rate: int, seconds: float = FADE_SECONDS) -> None:
    n = min(round(seconds * rate), len(y) // 2)
    if n > 0:
        ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)
        y[:n] *= ramp[:, None]
        y[len(y) - n:] *= ramp[::-1][:, None]


def _ola_time_stretch(segment: np.ndarray, time_factor: float, sample_rate: int) -> np.ndarray:
    """Pure-NumPy WSOLA-style Hann overlap-add time-stretcher (fallback without python-stretch)."""
    n_in, channels = segment.shape
    if n_in == 0:
        return np.zeros((0, channels), dtype=np.float32)
    target = max(1, round(n_in / time_factor))
    if abs(time_factor - 1.0) < 1e-6:
        return np.ascontiguousarray(segment, dtype=np.float32)

    win = min(max(256, round(0.046 * sample_rate) // 2 * 2), max(4, n_in // 2 * 2))
    syn_hop = max(1, win // 2)
    ana_hop = max(1.0, syn_hop * time_factor)
    search = min(syn_hop // 2, 256)
    hann = np.hanning(win).astype(np.float32)

    n_frames = math.ceil(target / syn_hop) + 1
    out_len = max((n_frames - 1) * syn_hop + win, target + win)
    out = np.zeros((out_len, channels), dtype=np.float32)
    norm = np.zeros(out_len, dtype=np.float32)
    mono = segment.mean(axis=1, dtype=np.float32)
    prev_ana = 0
    for k in range(n_frames):
        syn_pos = k * syn_hop
        ideal = round(k * ana_hop)
        if k == 0 or search == 0:
            ana_pos = min(max(0, ideal), max(0, n_in - win))
        else:
            ref_start = min(prev_ana + syn_hop, max(0, n_in - syn_hop))
            ref = mono[ref_start: ref_start + syn_hop]
            lo = max(0, ideal - search)
            hi = min(max(0, n_in - win), ideal + search)
            if hi > lo and len(ref) == syn_hop and float(np.dot(ref, ref)) > 1e-10:
                best_pos, best_score = lo, -1e30
                step = 2 if (hi - lo) > 64 else 1
                for cand in range(lo, hi + 1, step):
                    c = mono[cand: cand + syn_hop]
                    score = float(np.dot(ref, c))
                    if score > best_score:
                        best_score = score
                        best_pos = cand
                ana_pos = best_pos
            else:
                ana_pos = min(max(0, ideal), max(0, n_in - win))
        prev_ana = ana_pos
        end = min(ana_pos + win, n_in)
        frame = segment[ana_pos:end]
        w = hann[: len(frame)]
        out[syn_pos: syn_pos + len(frame)] += frame * w[:, None]
        norm[syn_pos: syn_pos + len(frame)] += w

    valid = norm[:target] > 1e-6
    result = np.zeros((target, channels), dtype=np.float32)
    result[valid] = out[:target][valid] / norm[:target][valid, None]
    return result


class StreamingStretcher:
    """Constant-RAM chunked time-stretcher wrapping Signalsmith Stretch or NumPy OLA.

    Processes arbitrarily long audio streams in bounded ``chunk_frames`` windows
    with overlap-add crossfading and streaming ``soxr.ResampleStream`` output so
    memory stays O(chunk_frames) regardless of song duration.
    """

    def __init__(
        self,
        channels: int,
        sample_rate: int,
        time_factor: float,
        *,
        chunk_frames: int = DEFAULT_STREAM_CHUNK_FRAMES,
        overlap_frames: int = DEFAULT_STREAM_OVERLAP_FRAMES,
        backend: str = "auto",
    ):
        if channels < 1:
            raise ValueError(f"channels must be >= 1, got {channels}")
        if sample_rate < 1:
            raise ValueError(f"sample_rate must be >= 1, got {sample_rate}")
        if time_factor <= 0:
            raise ValueError(f"time_factor must be positive, got {time_factor}")
        if chunk_frames <= overlap_frames or overlap_frames < 0:
            raise ValueError("chunk_frames must exceed overlap_frames >= 0")
        if backend not in ("auto", "signalsmith", "ola"):
            raise ValueError(f"backend must be 'auto', 'signalsmith', or 'ola', got {backend!r}")

        self.channels = channels
        self.sample_rate = sample_rate
        self.time_factor = float(time_factor)
        self.chunk_frames = int(chunk_frames)
        self.overlap_frames = int(overlap_frames)
        self._stretch = None

        if backend in ("auto", "signalsmith"):
            try:
                import python_stretch

                stretch = python_stretch.Signalsmith.Stretch()
                stretch.preset(channels, sample_rate)
                stretch.timeFactor = self.time_factor
                self._stretch = stretch
                self.backend = "signalsmith"
            except ImportError as e:
                if backend == "signalsmith":
                    raise RuntimeError(
                        "python-stretch is not installed; install python-stretch or use backend='auto'"
                    ) from e
                self.backend = "ola"
        else:
            self.backend = "ola"

    def _stretch_segment(self, seg: np.ndarray) -> np.ndarray:
        if abs(self.time_factor - 1.0) < 1e-6:
            return np.ascontiguousarray(seg, dtype=np.float32)
        if self.backend == "signalsmith" and self._stretch is not None:
            self._stretch.reset()
            self._stretch.timeFactor = self.time_factor
            # copy=True: a mono slice transposes to a view the nanobind binding refuses.
            y = self._stretch.process(np.array(seg.T, dtype=np.float32, order="C", copy=True)).T
            return np.ascontiguousarray(y, dtype=np.float32)
        return _ola_time_stretch(seg, self.time_factor, self.sample_rate)

    def _iter_input_chunks(self, source: np.ndarray | Iterable[np.ndarray]) -> Iterator[np.ndarray]:
        if isinstance(source, np.ndarray):
            arr = source if source.ndim == 2 else source[:, None]
            step = self.chunk_frames
            for pos in range(0, len(arr), step):
                yield np.asarray(arr[pos: pos + step], dtype=np.float32)
            return
        for block in source:
            b = np.asarray(block, dtype=np.float32)
            if b.ndim == 1:
                b = b[:, None]
            if len(b):
                yield b

    def _stretch_blocks(self, source: np.ndarray | Iterable[np.ndarray]) -> Iterator[np.ndarray]:
        if abs(self.time_factor - 1.0) < 1e-6:
            yield from self._iter_input_chunks(source)
            return
        # Trim the stretcher's edge transient on interior boundaries and crossfade only steady-state audio.
        trim_in = self.overlap_frames // 3
        fade_in = self.overlap_frames - 2 * trim_in
        hop = self.chunk_frames - self.overlap_frames
        buf = np.zeros((0, self.channels), dtype=np.float32)
        prev_tail: np.ndarray | None = None
        trim_out = round(trim_in / self.time_factor)
        fade_out = round(fade_in / self.time_factor)

        def _emit_segment(seg: np.ndarray, is_first: bool, is_last: bool) -> np.ndarray | None:
            nonlocal prev_tail
            y = self._stretch_segment(seg)
            if not is_first and trim_out > 0 and len(y) > trim_out:
                y = y[trim_out:]
            if not is_last and trim_out > 0 and len(y) > trim_out + fade_out:
                y = y[:-trim_out]
            if prev_tail is not None:
                n = min(len(prev_tail), len(y), fade_out)
                if n > 0:
                    w = np.linspace(0.0, 1.0, n, dtype=np.float32)[:, None]
                    y = y.copy()
                    y[:n] = prev_tail[:n] * (1.0 - w) + y[:n] * w
            if not is_last and fade_out > 0 and len(y) > fade_out:
                ready, prev_tail = y[:-fade_out], y[-fade_out:].copy()
                return ready
            prev_tail = None
            return y

        first = True
        for block in self._iter_input_chunks(source):
            buf = np.concatenate([buf, block], axis=0) if len(buf) else block
            while len(buf) > self.chunk_frames:
                seg = buf[: self.chunk_frames]
                buf = buf[hop:]
                ready = _emit_segment(seg, is_first=first, is_last=False)
                first = False
                if ready is not None and len(ready):
                    yield ready

        if len(buf):
            ready = _emit_segment(buf, is_first=first, is_last=True)
            if ready is not None and len(ready):
                yield ready
        elif prev_tail is not None and len(prev_tail):
            yield prev_tail

    def _resample_blocks(self, blocks: Iterator[np.ndarray], out_rate: int) -> Iterator[np.ndarray]:
        if out_rate == self.sample_rate:
            yield from blocks
            return
        resampler = soxr.ResampleStream(self.sample_rate, out_rate, self.channels, dtype="float32")
        for block in blocks:
            y = resampler.resample_chunk(block, last=False)
            if len(y):
                yield y if y.ndim == 2 else y[:, None]
        tail = resampler.resample_chunk(np.zeros((0, self.channels), dtype=np.float32), last=True)
        if len(tail):
            yield tail if tail.ndim == 2 else tail[:, None]

    def stream(
        self,
        source: np.ndarray | Iterable[np.ndarray],
        *,
        out_rate: int | None = None,
        planned_frames: int | None = None,
        fade_seconds: float = FADE_SECONDS,
    ) -> Iterator[np.ndarray]:
        """Yield stretched float32 (frames, channels) blocks with edge fades and exact length."""
        target_rate = out_rate or self.sample_rate
        raw_blocks = self._resample_blocks(self._stretch_blocks(source), target_rate)
        fade_n = max(0, round(fade_seconds * target_rate))
        if planned_frames is not None:
            fade_n = min(fade_n, planned_frames // 2)

        emitted = 0
        fade_in_pos = 0
        tail = np.zeros((0, self.channels), dtype=np.float32)

        def _apply_fade_in(chunk: np.ndarray) -> np.ndarray:
            nonlocal fade_in_pos
            if fade_n <= 0 or fade_in_pos >= fade_n:
                return chunk
            take = min(len(chunk), fade_n - fade_in_pos)
            chunk = chunk.copy()
            ramp = np.linspace(fade_in_pos / max(1, fade_n - 1),
                               (fade_in_pos + take - 1) / max(1, fade_n - 1),
                               take, dtype=np.float32) if fade_n > 1 else np.zeros(take, dtype=np.float32)
            chunk[:take] *= ramp[:, None]
            fade_in_pos += take
            return chunk

        for block in raw_blocks:
            if planned_frames is not None:
                remaining = planned_frames - emitted - len(tail)
                if remaining <= 0:
                    break
                if len(block) > remaining:
                    block = block[:remaining]
            if not len(block):
                continue
            combined = np.concatenate([tail, block], axis=0) if len(tail) else block
            if fade_n > 0 and len(combined) > fade_n:
                ready = _apply_fade_in(combined[:-fade_n])
                tail = combined[-fade_n:]
                emitted += len(ready)
                yield ready.astype(np.float32, copy=False)
            elif fade_n == 0:
                emitted += len(combined)
                yield combined.astype(np.float32, copy=False)
                tail = np.zeros((0, self.channels), dtype=np.float32)
            else:
                tail = combined

        if planned_frames is not None:
            short = planned_frames - emitted - len(tail)
            if short > 0:
                pad = np.zeros((short, self.channels), dtype=np.float32)
                tail = np.concatenate([tail, pad], axis=0) if len(tail) else pad

        if len(tail):
            tail = _apply_fade_in(tail)
            n = min(fade_n, len(tail))
            if n > 0:
                tail = tail.copy()
                ramp = np.linspace(1.0, 0.0, n, dtype=np.float32)
                tail[len(tail) - n:] *= ramp[:, None]
            yield tail.astype(np.float32, copy=False)


def stream_stretch(
    source: np.ndarray | Iterable[np.ndarray],
    rate: int,
    out_rate: int,
    time_factor: float,
    *,
    channels: int | None = None,
    planned_frames: int | None = None,
    chunk_frames: int = DEFAULT_STREAM_CHUNK_FRAMES,
    overlap_frames: int = DEFAULT_STREAM_OVERLAP_FRAMES,
    backend: str = "auto",
    fade_seconds: float = FADE_SECONDS,
) -> Iterator[np.ndarray]:
    """Stream-stretch audio in constant RAM, yielding float32 (frames, channels) chunks."""
    if isinstance(source, np.ndarray):
        ch = source.shape[1] if source.ndim == 2 else 1
        stream_src: np.ndarray | Iterable[np.ndarray] = source
    else:
        it = iter(source)
        first = next(it, None)
        if first is None:
            return
        first_arr = np.asarray(first, dtype=np.float32)
        if first_arr.ndim == 1:
            first_arr = first_arr[:, None]
        ch = channels or first_arr.shape[1]

        def _chain() -> Iterator[np.ndarray]:
            yield first_arr
            yield from it

        stream_src = _chain()

    stretcher = StreamingStretcher(
        ch, rate, time_factor,
        chunk_frames=chunk_frames, overlap_frames=overlap_frames, backend=backend,
    )
    yield from stretcher.stream(
        stream_src, out_rate=out_rate, planned_frames=planned_frames, fade_seconds=fade_seconds,
    )


def _stretched(mix: np.ndarray, rung: Rung, rate: int, out_rate: int, *, backend: str = "auto") -> np.ndarray:
    """The mix at the rung's speed, faded in and out, exactly rung.pass_seconds long."""
    planned = round(rung.pass_seconds * out_rate)
    if backend == "auto":
        try:
            import python_stretch

            channels = mix.shape[1]
            stretch = python_stretch.Signalsmith.Stretch()
            stretch.preset(channels, rate)
            stretch.timeFactor = rung.time_factor
            # copy=True: a mono mix transposes to an already-contiguous view of the read-only
            # decode buffer, which the binding refuses; it needs an array of its own.
            y = stretch.process(np.array(mix.T, dtype=np.float32, order="C", copy=True)).T
            if out_rate != rate:
                y = soxr.resample(y, rate, out_rate, quality="VHQ")
            y = y[:planned] if len(y) >= planned else np.pad(y, ((0, planned - len(y)), (0, 0)))
            _fade_edges(y, out_rate)
            return y.astype(np.float32, copy=False)
        except ImportError:
            pass
    chunks = list(stream_stretch(mix, rate, out_rate, rung.time_factor, planned_frames=planned, backend=backend))
    if not chunks:
        return np.zeros((planned, mix.shape[1]), dtype=np.float32)
    return np.concatenate(chunks, axis=0)


def separator_beep(rate: int, channels: int) -> np.ndarray:
    """Two 880 Hz beeps with a beep-sized gap: one song is over, the next is coming."""
    hz, length, silence = SEPARATOR_BEEP
    n = round(length * rate)
    beep = np.zeros((n, 1), dtype=np.float32)
    beep[:, 0] = 0.6 * np.sin(2 * np.pi * hz * np.arange(n) / rate)
    _fade_edges(beep, rate)
    both = np.repeat(beep, channels, axis=1)
    return np.concatenate([both, np.zeros((round(silence * rate), channels), dtype=np.float32), both])


def _silence_chunks(frames: int, channels: int, chunk_frames: int) -> Iterator[np.ndarray]:
    rem = frames
    while rem > 0:
        n = min(rem, chunk_frames)
        yield np.zeros((n, channels), dtype=np.float32)
        rem -= n


def render(mix: np.ndarray, rate: int, out_rate: int, rungs: list[Rung], passes: int = 1,
           count_in: int = 4) -> Iterator[np.ndarray]:
    """Yield the drill as float32 (frames, channels) blocks at out_rate, in playing order.

    Yields one block per count-in, pass, and gap for backwards compatibility; use
    ``render_streaming`` for constant-RAM bounded-chunk rendering.
    """
    channels = mix.shape[1]
    for i, rung in enumerate(rungs):
        yield _count_in(rung, count_in, out_rate, channels)
        for rep in range(passes):
            yield _stretched(mix, rung, rate, out_rate)
            if not (i == len(rungs) - 1 and rep == passes - 1):
                yield np.zeros((round(rung.gap_seconds * out_rate), channels), dtype=np.float32)


def render_streaming(
    mix: np.ndarray,
    rate: int,
    out_rate: int,
    rungs: list[Rung],
    passes: int = 1,
    count_in: int = 4,
    *,
    chunk_frames: int = DEFAULT_STREAM_CHUNK_FRAMES,
    overlap_frames: int = DEFAULT_STREAM_OVERLAP_FRAMES,
    backend: str = "auto",
) -> Iterator[np.ndarray]:
    """Yield the drill in bounded constant-RAM float32 (frames, channels) chunks."""
    channels = mix.shape[1]
    for i, rung in enumerate(rungs):
        ci = _count_in(rung, count_in, out_rate, channels)
        for pos in range(0, len(ci), chunk_frames):
            yield ci[pos: pos + chunk_frames]
        planned = round(rung.pass_seconds * out_rate)
        for rep in range(passes):
            yield from stream_stretch(
                mix, rate, out_rate, rung.time_factor,
                planned_frames=planned,
                chunk_frames=chunk_frames,
                overlap_frames=overlap_frames,
                backend=backend,
            )
            if not (i == len(rungs) - 1 and rep == passes - 1):
                yield from _silence_chunks(round(rung.gap_seconds * out_rate), channels, chunk_frames)


def wav_subtype(bits: int, peak: float) -> str:
    """The same depth rule as every breakdig export: keep 16-bit sources at 16, go float
    when the master decodes past full scale, 24-bit for the rest."""
    if 0 < bits <= 16:
        return "PCM_16"
    return "FLOAT" if peak > 1.0 else "PCM_24"


def drill_name(artist: str, title: str, label: str, ext: str) -> str:
    """'{artist} - {title} - drill {label}.mp3', capped like every breakdig filename."""
    return capped_name(f"{artist} - {title}", f" - drill {label}.{ext}")


def origin_text(source: str, label: str, passes: int, count_in: int, gap_bars: int,
                bars: str, stems: str, key: str) -> str:
    """What the comment tag records: source, the drill's own settings, key, version."""
    parts = f"{source} drill {label} passes={passes} count_in={count_in} gap_bars={gap_bars}"
    if bars:
        parts += f" bars {bars}"
    if stems:
        parts += f" stems {stems}"
    if key:
        parts += f" {key}"
    return f"{parts} breakdig {__version__}"


# The same shape as the export tags: everything after the source path is machine-readable,
# so a rerun can tell its own files from a stranger's with the same name. The version is
# recorded but not part of the identity, so a newer breakdig overwrites its older files.
_ORIGIN = re.compile(r"(.+) drill (\d+-\d+) passes=(\d+) count_in=(\d+) gap_bars=(\d+)"
                     r"(?: bars (\d+-\d+))?(?: stems (\S+))? ([0-9a-f]{40})(?: breakdig (\S+))?")


def read_origin(path: Path) -> tuple | None:
    """(source, label, passes, count_in, gap_bars, bars, stems, key, version) from a drill
    we wrote."""
    try:
        tags = WAVE(path).tags if path.suffix.lower() == ".wav" else ID3(path)
    except Exception:
        return None
    comments = tags.getall("COMM:breakdig:eng") if tags else []
    m = _ORIGIN.fullmatch(str(comments[0])) if comments else None
    return m.groups() if m else None


def _identities(origin: tuple) -> set[tuple]:
    source, label, passes, count_in, gap_bars, bars, stems, key, _version = origin
    fixed = (label, int(passes), int(count_in), int(gap_bars), bars or "", stems or "")
    return {("path", source, *fixed), ("key", key, *fixed)}


def mine(source: str, key: str, label: str, passes: int, count_in: int, gap_bars: int,
         bars: str, stems: str) -> set[tuple]:
    """A drill counts as ours if its source path or its content key matches, so a rerun
    overwrites its own file even after the library has moved."""
    fixed = (label, int(passes), int(count_in), int(gap_bars), bars or "", stems or "")
    return {("path", source, *fixed)} | ({("key", key, *fixed)} if key else set())


def free_path(out: Path, name: str, identities: set[tuple]) -> Path:
    """Where to write the drill: its name, or 'name (2).mp3' when a file of that name
    belongs to a different drill."""
    suffix = Path(name).suffix
    stem, n = name[: -len(suffix)], 1
    while True:
        dest = out / name
        origin = read_origin(dest) if dest.exists() else None
        if origin is None and not dest.exists() or origin is not None and _identities(origin) & identities:
            return dest
        n += 1
        name = f"{stem} ({n}){suffix}"


class WavSink:
    """Writes float32 blocks to a WAV as they come, then tags it like every breakdig export."""

    def __init__(self, dest: Path, channels: int, rate: int, subtype: str):
        self.dest, self.tmp = dest, dest.with_name(dest.name + ".part")
        self.f = sf.SoundFile(self.tmp, "w", samplerate=rate, channels=channels,
                              subtype=subtype, format="WAV")

    def write(self, block: np.ndarray) -> None:
        self.f.write(block)

    def finish(self, artist: str, title: str, album: str, seconds: float, comment: str,
               cues: list[tuple[int, str]] | None = None) -> None:
        self.f.close()
        if cues:
            add_cues(self.tmp, [frame for frame, _ in cues], [label for _, label in cues])
        w = WAVE(self.tmp)
        w.add_tags()
        w.tags.add(TIT2(encoding=3, text=title))
        w.tags.add(TPE1(encoding=3, text=artist))
        if album:
            w.tags.add(TALB(encoding=3, text=album))
        w.tags.add(TLEN(encoding=3, text=str(round(seconds * 1000))))
        w.tags.add(COMM(encoding=3, lang="eng", desc="breakdig", text=comment))
        w.save()
        os.replace(self.tmp, self.dest)

    def abort(self) -> None:
        self.f.close()
        self.tmp.unlink(missing_ok=True)


class Mp3Sink:
    """Streams float32 blocks into ffmpeg's libmp3lame, then tags the file with mutagen."""

    def __init__(self, dest: Path, channels: int, rate: int):
        self.dest, self.tmp = dest, dest.with_name(dest.name + ".part")
        self.enc = mp3.Encoder(self.tmp, channels, rate)

    def write(self, block: np.ndarray) -> None:
        self.enc.write(block)

    def finish(self, artist: str, title: str, album: str, seconds: float, comment: str,
               cues: list[tuple[int, str]] | None = None) -> None:
        self.enc.close()  # cue points are a WAV feature; MP3 cue points stay out of scope
        mp3.add_id3(self.tmp, artist, title, album, seconds, comment)
        os.replace(self.tmp, self.dest)

    def abort(self) -> None:
        for stream in (self.enc.proc.stdin, self.enc.proc.stderr):
            if stream is None:
                continue
            try:
                if stream is self.enc.proc.stderr:
                    stream.read()
                stream.close()
            except OSError:
                pass
        self.enc.proc.wait()
        self.tmp.unlink(missing_ok=True)


def open_sink(fmt: str, dest: Path, channels: int, rate: int, subtype: str = "PCM_16"):
    if fmt == "mp3":
        return Mp3Sink(dest, channels, rate)
    return WavSink(dest, channels, rate, subtype)


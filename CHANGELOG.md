# Changelog

## 0.4.1 (2027-01-02)

- Applied the Booyaka v3 design system to the local web UI (`breakdig/web/static/index.html`)
  with Pure Paper Light and Crisp Obsidian Dark themes, Signal Terracotta accent, and zero CDN
  dependencies. Theme preference persists under `localStorage["booyaka:theme"]` with
  `prefers-color-scheme` fallback, same-origin `postMessage` sync, and `?embed=1` chrome hiding.
- Added the 46px top instrument bar (brand mark, dynamic version pill from `/api/stats`, active
  stem query chip, CPU-mode status pill, keyboard shortcuts popover on `?`, and theme toggle)
  and an inline hairline metric ledger for tracks, audio hours, bars, matches, picked count, and
  active engine/cascade settings.
- Restyled filters, stem chips, tactile switches, sortable results ledger with semantic row bars
  and per-bar 4-stem SVG energy strips, and the fixed transport/export dock while keeping all
  existing API contracts and controls intact. Added `Ctrl+Enter`, `/`, `?`, and `Esc` shortcuts,
  kept `ArrowUp`/`ArrowDown`/`Space` scoped away from the `#volume` range slider, restored focus
  to `#shortcuts-toggle` when closing the shortcuts popover from inside it, and reset the header
  pattern chip to `-` when a query fails or clears results.

## 0.4.0 (2027-01-01)

- Added `breakdig prune [--dry-run] [--include-unplugged] [--json]` (`Index.prune()` in
  `breakdig/db.py`) to remove missing track rows (cascading bars), stale `copies` rows, and
  orphaned `.npz` profiles while preserving unplugged external drives unless
  `--include-unplugged` is passed. Shared `_root_present()` with `indexer._gone()`, and extended
  `Index.sweep_profiles()` with `exclude_keys` and `dry_run`.
- Added `--existing-only` on `find`, `export`, and `GET /api/sections` (plus an `existing only`
  checkbox in the web UI) to skip indexed tracks whose source file is currently missing. Empty
  `--existing-only` CLI results now point to `breakdig prune` or reconnecting the drive.
- Added `--octave` half/double-time BPM matching on `find`, `export`, and `GET /api/sections`
  (plus a `±2x BPM` checkbox in the web UI) so `--bpm 85-100` matches `beat_this` detections at
  half time (45 BPM) and double time (180 BPM).
- Added composable `--with STEMS` queries (`having()` and extended `pattern_from()`) that can
  be used alone or combined with disjoint `--no STEMS`, such as `--with drums --no vocals`, in
  CLI and Web UI (`with` mode with an optional `And without` row). Guarded empty
  `pattern.silent` in `cleanliness()`, `SORTS`, and the UI table (`-` for null Clean dB),
  raised a clear `ValueError` for `--cleaner-than` without unwanted stems, and exited with
  code 2 on invalid CLI arguments (`ValueError`).
- Propagated optional `--model` into `export.load_separator()`, `export.export()`,
  `SharedSeparator`, `create_app()`, and the `export`, `drill`, and `ui` commands (with
  model-scoped preview cache keys and header status display in the web UI). Fixed `cmd_drill`
  to forward both `model=args.model` and `cascade=args.cascade` into `_index_files()`.

## 0.3.1 (2026-12-28)

- Wired `--cascade {off,auto,always}` into `breakdig ui` for isolated previews and exports,
  with cascade-scoped clip cache keys so `off` and cascaded previews never collide.
- Web UI improvements (`breakdig/web/static/index.html`, `breakdig/web/app.py`): added a
  `Stop` button in the player dock that halts playback and aborts in-flight preview fetches,
  added a CPU-mode status badge in the header when CUDA is unavailable (plus active cascade
  mode in header stats), added `scope="col"` and `:focus-visible` focus rings, skipped
  creating empty output directories when every requested export ID is stale, and made
  `Origin` vs `Host` checking case-insensitive.
- Hardening fixes: made `CascadeSeparator.separate(..., chunk_seconds=...)` thread-safe by
  passing `window_seconds` instead of mutating `self.config`; skipped unloaded stages in
  `CascadeSeparator.device`; kept `breakdig drill --count-in auto` table and JSON manifest
  BPM aligned with the detected section meter; drained/closed `stderr` cleanly in
  `Mp3Sink.abort()`; rejected non-finite or non-positive BPM values in `parse_bpm()`,
  non-finite `cleaner_than` in `find()`, and non-finite inputs in `drill.plan()`; guarded
  `add_cues()` against label count mismatches and 32-bit RIFF size overflow near 4 GiB.
- Updated package author and license copyright holder to Christo Bosch (`LICENSE`,
  `pyproject.toml`) and replaced the broken third-party `setup-ffmpeg@v3` CI action with
  native Linux (`apt-get`) and Windows (`choco`) ffmpeg steps.

## 0.3.0 (2026-12-20)

- Fast-pass gated Mel-Band RoFormer / SCNet XL multi-model separation cascade and 32-bit float
  subtraction residual recovery (`breakdig/separate.py`): adds the pluggable `SeparationStage`
  protocol, `SeparationResult`, `CascadeConfig`, `AudioSeparatorStage`, and `CascadeSeparator`
  (sharing the separation stage contract with `earforge`). Dense or bleeding mixes trigger
  sequential vocal extraction, exact 32-bit float vocal subtraction (`mix - vocals`), SCNet XL
  instrumental separation, and exact float32 residual recovery (`recover_residual_float32`) to
  cut stem bleed by 20-35 dB while simple passages skip the heavy models. Exposed via opt-in
  `--cascade {off,auto,always}` on `index`, `export`, and `drill` (default `off`).
- Constant-RAM streaming Signalsmith Stretch renderer (`breakdig/drill.py`): adds
  `StreamingStretcher`, `stream_stretch`, and `render_streaming` using bounded working chunks,
  steady-state interior overlap-add crossfading, unity bypass at 100% speed, streaming
  `soxr.ResampleStream` resampling, and a pure-NumPy WSOLA Hann overlap-add fallback when
  `python-stretch` is absent. `breakdig drill` now streams directly into WAV and MP3 sinks
  while keeping `drill.render()` backwards compatible.
- Detected downbeat and meter count-ins (`breakdig/beats.py`, `breakdig/drill.py`,
  `breakdig/cli.py`): adds `MeterInfo`, `detect_meter`, `subdivision_accents`, and
  `plan_from_beats` to infer beats-per-bar (3/4, 4/4, 5/4, 6/8, etc.), tempo, first downbeat,
  and anacrusis pickup alignment. `breakdig drill --count-in auto` aligns count-in clicks to
  the track's detected meter and first downbeat while keeping `--count-in 4` as the default.

## 0.2.0 (2026-10-04)

- `breakdig drill` turns a setlist (a folder, loose files, or an .m3u/.txt list) into one
  practice MP3 per song: a click count-in at the rung's own tempo, the song at 70% speed, a
  one-bar gap, then 75%, 80%, 85%, 90%, 95% and 100%. `--ladder` picks the speeds,
  `--passes` repeats each rung, `--bars A-B` drills a section from the beat grid,
  `--keep`/`--drop` drill some stems instead of the mix, `--combined` puts the whole setlist
  in one file separated by two beeps, and `--format wav` writes WAV instead of 192 kbps MP3.
  Everything is indexed first with the usual resumable indexer, a rerun overwrites its own
  files, and `drills.csv` maps every drill back to its source. Stretching is Signalsmith
  Stretch through python-stretch, offline. A WAV drill has a cue point on every rung (and
  repeat), a combined WAV one per song, and the `--out` folder is skipped when setlist
  folders are scanned.
- Reads WavPack, Monkey's Audio, Musepack, MP2 and AIFC files too.
- Artist and title come from WAV LIST/INFO and WMA tags, which were ignored before.
- Indexing a drive root skips the Recycle Bin, System Volume Information and the `._` files
  macOS leaves on FAT and exFAT drives.
- A lossless copy of a track first indexed from an MP3 or other lossy file now takes its
  place, so sections are cut from the lossless file. The lossy one becomes its duplicate.
- The duplicate check no longer slows down as a sample pack of short loops is indexed, and
  long mixes use less memory during beat tracking.
- `breakdig ui --host 0.0.0.0` prints and opens a URL a browser can use, and a host that
  cannot be bound says so instead of claiming the port is in use.
- In the UI, a preview stops when a new search no longer lists its row, and isolated
  previews you skipped past while they queued are dropped instead of separated, so the one
  you want is not kept waiting.
- `--shifts` rejects negative numbers up front, and `breakdig` on its own prints the help.

## 0.1.0 (2026-09-29)

First release.

- `breakdig index` separates each track into drums, bass, vocals and other with Demucs
  (htdemucs_ft through audio-separator), finds downbeats with beat_this, and stores
  per-bar stem levels in a local SQLite index. Resumable and idempotent; the same audio
  in another format or at another path is recognised and not separated twice, and a
  retagged, moved or renamed file keeps its analysis. `--exclude` skips files and folders
  by name, and a second run on the same index stops rather than racing the first. Reads
  MP3, FLAC, WAV, AIFF, M4A, AAC, OGG, Opus and WMA.
- `breakdig find` lists bar-exact sections by what is playing: drums only, vocals only,
  bass and drums only, anything with no drums, and so on. Filters for length, tempo and
  words in the tags or path; sorted by how clean the section is, and `--cleaner-than`
  sets a floor.
  `--silence-db` loosens the silence rule when separation bleed hides sections you can hear.
- `breakdig export` cuts sections from the original file at the bar lines, snapped to
  the quietest point within 2 ms, as tagged WAV. `--sp404` writes 16-bit 48 kHz files named
  BRK_0001.WAV with an index.csv, and `--sp404 sx` writes 44.1 kHz for the SX, A and
  original 404. Exporting again overwrites or skips what is there, even
  after the library moves, and relists clips from an export that was cut off.
- `breakdig export --keep drums` (or `drums,bass`, and so on) exports only those stems:
  each section is separated again with a few seconds either side and put back at the
  source sample rate, so the drums can be taken out of bars where a bassline or pad plays
  over them.
- Exported WAVs have a cue point on every beat.
- `breakdig ui` opens a local web UI to filter, audition and export sections. Previews loop
  with no gap, ticked rows are kept across searches, and the filters, volume and loop
  setting are remembered. Each row shows a small grid of the four stems' levels per bar,
  and a keep menu previews and exports just the stems you pick.
- `breakdig stats` shows what is indexed, what failed and why, and indexing speed.
- `python -m breakdig` works as well as the `breakdig` command.
- `find --json` includes each section's beat times and per-bar stem levels.

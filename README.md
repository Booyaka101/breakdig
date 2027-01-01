<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/assets/banner-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset=".github/assets/banner-light.svg">
    <img alt="breakdig: Find bar-exact drum breaks and acapellas locally, export SP-404 loops, and render tempo drills." src=".github/assets/banner-light.svg" width="100%">
  </picture>
</p>

<p align="center">
  <a href="#quick-start"><picture><source media="(prefers-color-scheme: dark)" srcset=".github/assets/btn-1-dark.svg"><source media="(prefers-color-scheme: light)" srcset=".github/assets/btn-1-light.svg"><img alt="Quick Start" src=".github/assets/btn-1-light.svg" height="34"></picture></a>&nbsp;
  <a href="https://github.com/Booyaka101/breakdig/releases/latest"><picture><source media="(prefers-color-scheme: dark)" srcset=".github/assets/btn-2-dark.svg"><source media="(prefers-color-scheme: light)" srcset=".github/assets/btn-2-light.svg"><img alt="Release v0.4.0" src=".github/assets/btn-2-light.svg" height="34"></picture></a>&nbsp;
  <a href="https://pypi.org/project/breakdig/"><picture><source media="(prefers-color-scheme: dark)" srcset=".github/assets/btn-3-dark.svg"><source media="(prefers-color-scheme: light)" srcset=".github/assets/btn-3-light.svg"><img alt="PyPI Package" src=".github/assets/btn-3-light.svg" height="34"></picture></a>
</p>

<p align="center">
  <a href="https://github.com/Booyaka101/breakdig/releases/latest"><img alt="Release" src="https://img.shields.io/github/v/release/Booyaka101/breakdig?style=flat-square&label=release&labelColor=181816&color=c24d2c"></a>
  <a href="https://pypi.org/project/breakdig/"><img alt="PyPI" src="https://img.shields.io/pypi/v/breakdig?style=flat-square&label=pypi&labelColor=181816&color=1f6f4a"></a>
  <a href="https://github.com/Booyaka101/breakdig/actions/workflows/ci.yml"><img alt="CI" src="https://img.shields.io/github/actions/workflow/status/Booyaka101/breakdig/ci.yml?branch=main&style=flat-square&label=ci&labelColor=181816&color=1f6f4a"></a>
  <img alt="Python 3.11+" src="https://img.shields.io/badge/python-3.11%2B-5c5a54?style=flat-square&labelColor=181816">
  <a href="LICENSE"><img alt="MIT License" src="https://img.shields.io/github/license/Booyaka101/breakdig?style=flat-square&labelColor=181816&color=5c5a54"></a>
</p>

<p align="center">
  <a href="#quick-start">Quick Start</a>&nbsp;&middot;&nbsp;<a href="#pipeline">Pipeline</a>&nbsp;&middot;&nbsp;<a href="#web-ui">Web UI</a>&nbsp;&middot;&nbsp;<a href="#drills">Drills</a>&nbsp;&middot;&nbsp;<a href="#telemetry">Telemetry</a>&nbsp;&middot;&nbsp;<a href="#reference">Reference</a>
</p>

---

breakdig runs every track in a folder through Demucs source separation and a downbeat tracker, then keeps a small SQLite index of how loud the drums, bass, vocals and everything else are in each bar. After that you can ask for "drums only, at least 2 bars, 85 to 100 BPM" and get back exact bar ranges you can audition and export from the original files. Or let `breakdig drill` turn a setlist into a tempo-ladder practice file per song: a click count-in, the song at 70% speed, then 75% on up to 100%.

Everything runs locally. Nothing is uploaded anywhere.

<p align="center">
  <img src="docs/demo.gif" alt="breakdig local web UI demo" width="100%">
</p>

<table>
  <tr>
    <td width="50%" align="center">
      <img src="docs/exported.png" alt="Drums only search results with exported WAV reveal links" width="100%">
      <br><sub>Drums-only query with playback and exported file links</sub>
    </td>
    <td width="50%" align="center">
      <img src="docs/keep-drums.png" alt="Without vocals query showing per-bar stem level grids and keep drums export" width="100%">
      <br><sub>Without-vocals filter with per-bar stem grids and <code>keep drums</code></sub>
    </td>
  </tr>
</table>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/assets/demo-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset=".github/assets/demo-light.svg">
    <img alt="breakdig terminal replay" src=".github/assets/demo-light.svg" width="100%">
  </picture>
</p>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/divider-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset=".github/assets/divider-light.svg">
  <img alt="" src=".github/assets/divider-light.svg" width="100%">
</picture>

## Quick Start

You need Python 3.11, ffmpeg on PATH, and for reasonable speed an NVIDIA GPU. On Windows:

```powershell
winget install Python.Python.3.11
winget install Gyan.FFmpeg
```

**Windows zip (simplest):** download `breakdig-0.4.0-windows.zip` from the [GitHub release](https://github.com/Booyaka101/breakdig/releases/latest), unzip it somewhere permanent, and run `install.bat`. It creates a virtual environment next to itself, installs breakdig into it, and swaps in the CUDA build of PyTorch if `nvidia-smi` is present. It prints the full path to `breakdig.bat` to use afterwards; add the folder to PATH to type just `breakdig`.

**Or with pip:**

```powershell
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install breakdig
pip install --force-reinstall --no-deps torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu130
```

> **Note:** On Windows, pip resolves torch to the CPU-only build, and separation on the CPU is 10 to 30 times slower. The `cu130` wheels need NVIDIA driver 580 or newer; with an older driver use `cu126` in the URL instead. breakdig prints a warning when it is running without CUDA.

The first `breakdig index` downloads two models: `htdemucs_ft` (322 MB) into `%LOCALAPPDATA%\breakdig\models`, and the `beat_this` checkpoint (81 MB) into the PyTorch hub cache at `%USERPROFILE%\.cache\torch\hub\checkpoints`. If the Demucs download is cut short, the run stops and deletes the partial file, and the next run downloads it again.

### 1. Index a folder

This is the slow part and it only happens once per track. Re-running only processes new files. `Ctrl+C` is safe at any point, and a second `index` run on the same index while one is going stops straight away and says so.

```text
> breakdig index D:\Music\Breaks
Scanning 14 files...
0 already indexed, 14 to do. Index: C:\Users\you\AppData\Local\breakdig
Done in 189s: 14 ok.
Separated tracks took 13.5s each on average.
```

```text
> breakdig index D:\Music\Breaks
Scanning 14 files...
14 already indexed, 0 to do. Index: C:\Users\you\AppData\Local\breakdig
Done in 0s: nothing new.
```

### 2. Find sections

With no options, `find` looks for drums alone. `--silence-db 25` loosens the silence rule and finds a little more:

```text
> breakdig find
ID          ARTIST - TITLE                               BARS     START       END    BPM  CLEAN
-----------------------------------------------------------------------------------------------
13:107-108  Bebop - Fidget Kaos                             2  3:15.724  3:19.403  130.2  -34.0
14:165-166  Innyu - For The Hell Of It                      2  5:07.525  5:11.300  127.7  -30.4

2 section(s). CLEAN is the loudest unwanted stem minus the target, in dB; lower is cleaner.
```

```text
> breakdig find --silence-db 25
ID          ARTIST - TITLE                               BARS     START       END    BPM  CLEAN
-----------------------------------------------------------------------------------------------
13:107-109  Bebop - Fidget Kaos                             3  3:15.724  3:21.264  130.0  -29.8
14:164-166  Innyu - For The Hell Of It                      3  5:05.649  5:11.300  127.7  -26.5
14:7-8      Innyu - For The Hell Of It                      2  0:11.273  0:15.062  127.8  -26.4

3 section(s). CLEAN is the loudest unwanted stem minus the target, in dB; lower is cleaner.
```

### 3. Export loops or open the UI

Give the same filters to `export`, or pick sections by ID with `--pick 13:107-109 14:7-8` (the other filters are ignored then):

```text
> breakdig export --silence-db 25 --out D:\Samples\breaks
wrote   D:\Samples\breaks\Bebop - Fidget Kaos - 3 bars - 130 BPM - 03.16.wav
wrote   D:\Samples\breaks\Innyu - For The Hell Of It - 3 bars - 128 BPM - 05.06.wav
wrote   D:\Samples\breaks\Innyu - For The Hell Of It - 2 bars - 128 BPM - 00.11.wav

3 file(s) in D:\Samples\breaks
```

Or run everything in the browser:

```text
> breakdig ui
breakdig UI on http://127.0.0.1:8765  (Ctrl+C to stop)
```

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/divider-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset=".github/assets/divider-light.svg">
  <img alt="" src=".github/assets/divider-light.svg" width="100%">
</picture>

## Pipeline

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/assets/pipeline-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset=".github/assets/pipeline-light.svg">
    <img alt="breakdig 5-stage pipeline: Scan, Separate, Grid, Find, Export" src=".github/assets/pipeline-light.svg" width="100%">
  </picture>
</p>

What you can search for (`drums`, `bass`, `vocals`, `other`):

| You want | Use |
| --- | --- |
| Drum breaks | `--only drums` (the default) |
| Acapellas | `--only vocals` |
| Bass and drums | `--only bass,drums` |
| Anything without drums | `--no drums` |
| Instrumentals | `--no vocals` |
| Drums playing, no vocals | `--with drums --no vocals` |
| Drums playing (any other stems) | `--with drums` |

Other filters: `--min-bars N` (default `2`), `--bpm 90` or `--bpm 85-100`, `--octave` (also match half-time and double-time detections from `beat_this`), `--search "words"` (every word must appear in artist, title, album or path), `--cleaner-than -25`, `--sort clean|bars|bpm|artist`, `--limit N`, `--skip-seams`, `--existing-only`, and `--json` for scripting.

Run `breakdig prune [--dry-run] [--include-unplugged] [--json]` to drop deleted tracks, stale copy rows, and orphaned `.npz` profiles while keeping entries on unplugged drives.

`index`, `export`, `drill`, and `ui` also accept `--model MODEL` and `--cascade {off,auto,always}` (default `off`) for an opt-in multi-model Mel-Band RoFormer and SCNet XL separation cascade with exact float32 residual recovery when dense or bleeding mixes need extra isolation.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/divider-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset=".github/assets/divider-light.svg">
  <img alt="" src=".github/assets/divider-light.svg" width="100%">
</picture>

## Web UI

`breakdig ui` serves on `http://127.0.0.1:8765` and opens your browser. Pick stems, set filters and press Find. The play button loads just that section and loops it with no gap at the loop point, so you hear how it will loop in a sampler. Tick rows and press Export to write them to the folder at the bottom, then click `reveal` to open the file in Explorer.

| Control | Action |
| --- | --- |
| <kbd>Space</kbd> | Play or stop the selected row |
| <kbd>&uarr;</kbd> / <kbd>&darr;</kbd> | Move through the section list |
| `Stems` grid | Per-bar level cells for `drums`, `bass`, `vocals`, `other` (top to bottom) |
| `keep` menu | Previews and exports isolated stems (`--keep`) before writing files |
| `Stop` | Stops active playback and cancels any in-flight preview separation |
| `clear` | Unticks all rows across searches |

Ticked rows stay ticked when you sort or search again, so one export can collect sections from several searches; an export unticks what it handled. Filters, volume and loop setting are remembered. When PyTorch is running without CUDA, the header shows a CPU-mode notice so you know upfront why `keep` previews take longer.

`--port` picks another port, `--model` picks a separation model, `--cascade {off,auto,always}` enables the RoFormer/SCNet cascade for isolated previews and exports, and `--no-browser` skips opening a tab. Previews are cached in the index folder, up to about 500 MB, oldest removed first. It listens only on localhost; `--host 0.0.0.0` works with a warning, because anyone who can reach the port can browse your index and write exports anywhere you can.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/divider-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset=".github/assets/divider-light.svg">
  <img alt="" src=".github/assets/divider-light.svg" width="100%">
</picture>

## Drills

`breakdig drill` turns a setlist (a folder, loose files, or an `.m3u`/`.txt` list with one path per line, `#` lines are comments) into one practice MP3 per song: a click count-in, the whole song at 70% speed, a one-bar gap, then 75%, 80%, 85%, 90%, 95% and 100%. Every input is indexed first with the same resumable index as `breakdig index`, and stretching streams through Signalsmith Stretch at constant RAM (with a pure-NumPy WSOLA fallback when `python-stretch` is absent).

```text
> breakdig drill D:\Gigs\Nov14 --out D:\Drills
Scanning 14 files...
14 already indexed, 0 to do. Index: C:\Users\you\AppData\Local\breakdig
Done in 0s: nothing new.

Zipp - Pour Quoi Royale  140.2 BPM
   70%    98.1 BPM  4:10
   75%   105.1 BPM  3:53
   80%   112.1 BPM  3:39
   85%   119.2 BPM  3:26
   90%   126.2 BPM  3:14
   95%   133.2 BPM  3:04
  100%   140.2 BPM  2:55
wrote   D:\Drills\Zipp - Pour Quoi Royale - drill 70-100.mp3

14 file(s) in D:\Drills
```

Each rung gets a click count-in at its own tempo (beat 1 accented) and a bar of silence after. Use `--count-in auto` (`v0.3.0`) to align count-in clicks to the track's detected meter (3/4, 4/4, 5/4, 6/8, etc.) and first downbeat instead of the default 4 clicks. Reruns overwrite their own files using the comment tag, duplicate artist/title pairs become `... (2).mp3`, and every song is logged in `drills.csv`.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/divider-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset=".github/assets/divider-light.svg">
  <img alt="" src=".github/assets/divider-light.svg" width="100%">
</picture>

## Telemetry

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/assets/metrics-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset=".github/assets/metrics-light.svg">
    <img alt="breakdig measured throughput on RTX 4090" src=".github/assets/metrics-light.svg" width="100%">
  </picture>
</p>

Measured on an RTX 4090 with the default `htdemucs_ft.yaml` model:

- **64 tracks, 2.5 hours of audio:** 11.3 s per track, 12.6x realtime (`breakdig stats`).
- **50-track folder, 1.8 hours of audio (unattended):** 9.4 s per separated track.
- **21-minute MP3 (chunked):** 89 s.
- **Exporting with `--keep`:** first clip takes about 9 s (mostly model load), then about 6x realtime. Eight sections (7.5 minutes of audio) took 78 s.
- **Drills with `--drop vocals`:** 14-track CC demo corpus became 6.1 hours of drills in about 10 minutes (42 s per song, mostly separation). Stretching runs around 90x realtime on one core.
- **Re-running on an indexed folder:** a second or two. Unchanged files and byte-for-byte copies are not read again.
- **Index footprint:** about 25 KB per minute of audio (~90 KB for a typical track).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/divider-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset=".github/assets/divider-light.svg">
  <img alt="" src=".github/assets/divider-light.svg" width="100%">
</picture>

## Reference

<details>
<summary><strong>More CLI examples &amp; <code>drill</code> options</strong></summary>

Example `--no drums` query:

```text
> breakdig find --no drums --limit 5
ID          ARTIST - TITLE                               BARS     START       END    BPM  CLEAN
-----------------------------------------------------------------------------------------------
7:25-28     Igor Leontyev - Remote District                 4  0:16.358  0:21.674  183.1  -55.7
10:1-16     Zipp - Coffee Break                            16  0:01.526  0:33.507   60.3  -55.5
2:56-57     Dog On Springs - Footloose (feat. Paul Whit~    2  1:31.346  1:34.819  137.3  -55.3
7:4-6       Igor Leontyev - Remote District                 3  0:03.016  0:06.369  182.8  -54.9
2:43-45     Dog On Springs - Footloose (feat. Paul Whit~    3  1:09.037  1:14.137  142.3  -52.3

5 section(s). CLEAN is the loudest unwanted stem minus the target, in dB; lower is cleaner.
```

`breakdig drill` options:

| Flag | Description |
| --- | --- |
| `--ladder START-END:STEP` | Speeds in percent (default `70-100:5`); `50 <= start < end <= 100` and step `1` to `20` |
| `--passes N` | Repeat each rung `N` times (default `1`) |
| `--count-in N\|auto` | Clicks before each rung (default `4`), or `auto` for detected meter and first downbeat |
| `--gap-bars N` | Bars of silence after each rung (default `1`) |
| `--bars A-B` | Drill bars `A` to `B` from the beat grid instead of the whole song, e.g. `--bars 9-16` |
| `--keep STEMS` / `--drop STEMS` | Drill only some stems, e.g. `--drop vocals` to practice with the band; needs a GPU and about one separation per song |
| `--model MODEL` | Separation model file for indexing and `--keep`/`--drop` (default `htdemucs_ft.yaml`) |
| `--cascade {off,auto,always}` | Multi-model RoFormer/SCNet cascade mode for `--keep`/`--drop` (default `off`) |
| `--format mp3\|wav` | `mp3` at 192 kbps CBR (44.1 kHz) or `wav` at source rate (default `mp3`) |
| `--combined` | One file for the whole setlist instead of one per song, songs separated by two 880 Hz beeps |
| `--json` | Print a JSON manifest instead of the table |

Below 65% the stretch leaves the 0.75x-1.5x range Signalsmith Stretch sounds best in, and the run says so before it renders anything. A WAV drill carries a cue point on each rung's count-in labelled with its speed (and on every repeat), and a combined WAV carries one cue per song labelled with its title. The `--out` folder is skipped when folders are scanned, so drills never get indexed themselves.

With numeric `--count-in`, count-in and gap timing assumes 4/4 at the indexed tempo; use `--count-in auto` to follow detected meter. A `--keep`/`--drop` drill is only as clean as Demucs, so listen once before trusting it.

</details>

<details>
<summary><strong>How a bar is judged</strong></summary>

For every bar, breakdig has the mean level in dB of each separated stem and of the mix.

- A stem is **active** in a bar if it is no more than 12 dB below the mix.
- A stem is **silent** if it is more than 30 dB below the loudest active stem in that bar, or below -90 dBFS. Silent wins over active, so a bar of digital silence has nothing active in it.
- A bar where a stem is neither is a grey zone and never matches. That is deliberate: it keeps a break with a quiet bassline under it out of "drums only".
- Consecutive matching bars become a section, and a section must be at least `--min-bars` long.
- **CLEAN** is the loudest stem that should be silent minus the target stem, taken from the dirtiest bar in the section. `-40` is very clean, `-15` means you will probably hear something else in there. Results are sorted by it.
- **BPM** is 60 divided by the median beat interval inside the section, so tempo drift is handled per section. Bars come from detected downbeats, so 3/4 and changing meters work. The bar after the last downbeat counts too, if the music carries on for a full bar past it.

The 30 dB threshold is `--silence-db` ("Silence dB" in the UI). Demucs leaves 20 to 35 dB of bleed between stems on real records, so at 30 plenty of breaks you can clearly hear will not match. Dropping it to 25 or 20 finds more at the cost of some bleed; the CLEAN column tells you how much.

</details>

<details>
<summary><strong>Export formats &amp; SP-404 mode</strong></summary>

Clips are cut from the original file, not from the separated stems, at the bar lines. Each edge is moved to the quietest point within 2 ms, which gets rid of most clicks; a loud bass note held across the bar line can still leave a faint one.

- **Standard WAV:** source sample rate; 16-bit from 8- and 16-bit sources, 24-bit from everything else (including MP3 and AAC). Lossy files from loud masters that decode past full scale are written as 32-bit float so transients are not clipped.
- **Metadata &amp; cues:** tagged with artist, title with the bar range, album and BPM, plus a comment holding the source path, times and content key. Re-exporting overwrites its file even after the library moves or is retagged. Every clip has a cue point on each beat labelled `beat 1`, `beat 2`, etc. in the WAV `cue ` chunk.
- **Filenames:** `{artist} - {title} - {bars} bars - {bpm} BPM - {mm.ss}.wav`, invalid Windows characters replaced by `_`, capped at 120 characters, collisions become `... (2).wav`.
- **Stem isolation (`--keep`):** `--keep drums` (or `--keep drums,bass`, etc.) re-separates each section with 3 seconds either side and puts the kept stems back at source sample rate. Names get the stems before the bar count (`... - drums - 4 bars - ...`), kept separate from full-mix clips. Pair with `--cascade auto` or `--cascade always` for the multi-model RoFormer/SCNet cascade.

**SP-404 mode:** `--sp404` (SP-404 MKII in the UI) writes 16-bit 48 kHz files named `BRK_0001.WAV`, `BRK_0002.WAV`, etc., plus an `index.csv` mapping each file back to its source. `--sp404 sx` (SP-404 SX / A in the UI) does the same at 44.1 kHz for the SX, A and original 404:

```csv
file,artist,title,bars,bpm,start,end,source,stems
BRK_0001.WAV,Bebop,Fidget Kaos,3,130.0,195.724,201.264,D:\Music\Breaks\SOSLP008\SOSLP008_01_BEBOP_DONT_BELIEVE_THE_HYPE-Fidget_Kaos.mp3,
BRK_0002.WAV,Innyu,For The Hell Of It,3,127.7,305.649,311.300,D:\Music\Breaks\SOSLP008\SOSLP008_02_INNYU_DONT_BELIEVE_THE_HYPE-For_The_Hell_Of_It.mp3,
BRK_0003.WAV,Innyu,For The Hell Of It,2,127.8,11.273,15.062,D:\Music\Breaks\SOSLP008\SOSLP008_02_INNYU_DONT_BELIEVE_THE_HYPE-For_The_Hell_Of_It.mp3,drums
```

Re-exporting into the same SP-404 folder skips existing sections and numbers new ones after the highest number in the folder or CSV, so numbers are never reused. Delete a `BRK_*.WAV` file to re-export it under a new number. Clips that would clip past full scale are turned down to fit. Editing `index.csv` in Excel (including extra columns and semicolon-separated saves) is fine; close it before exporting again. A folder with clips at one sample rate refuses the other so one card never mixes both.

</details>

<details>
<summary><strong>Configuration</strong></summary>

| Setting | Default | Notes |
| --- | --- | --- |
| `--home` or `BREAKDIG_HOME` | `%LOCALAPPDATA%\breakdig` | Index folder: `index.sqlite`, per-track profiles, `index.log`, UI clip cache |
| `BREAKDIG_MODELS` | `%LOCALAPPDATA%\breakdig\models` | Separation models, shared by every index |
| `index --model` | `htdemucs_ft.yaml` | Any `audio-separator` Demucs model (also accepted on `export`, `drill`, and `ui`) |
| `index --cascade` | `off` | `off`, `auto`, or `always` for the Mel-Band RoFormer / SCNet XL cascade (also on `export`, `drill`, and `ui`) |
| `index --shifts` | `1` | Demucs random shifts; `2` is slightly cleaner and twice as slow |
| `index --retry-failed` | off | Try files that failed last time again |
| `index --exclude GLOB` | none | Skip files and folders whose name matches, e.g. `"*.removed.*"` or `stems` (repeatable) |

`--home` goes before or after the command: `breakdig --home D:\breakdig-index find`. For anything except `index`, a `--home` folder with no index in it is an error rather than an empty result, so a typo does not look like an empty index.

</details>

<details>
<summary><strong>Supported files, skipping &amp; limitations</strong></summary>

**Supported formats:** MP3, FLAC, WAV, AIFF, M4A (AAC or ALAC), AAC, OGG Vorbis, Opus, WMA, WavPack, Monkey's Audio, Musepack and MP2. Mono, 8-bit, 24-bit, float and odd sample rates are fine.

- The same audio at two paths or in two formats is only separated once; the copy is recorded as a duplicate and takes over if the original is deleted.
- A lossless copy of a track first indexed from a lossy file takes over from it, so exports come from the better file. An original on an unplugged drive counts as still there.
- Exception: raw `.aac` files (which do not record encoder delay) next to the same track in another format.
- Moved, renamed or retagged files keep their index entry. Trimmed or edited files are analysed again.
- The Recycle Bin, System Volume Information and macOS `._` files are not indexed.
- Skipped, logged, and listed by `breakdig stats --failures`: files that will not decode, DRM-protected iTunes files (`.m4p`), and tracks with fewer than 8 downbeats (`no_grid`; mostly speech, ambient and very short files).
- Vinyl rips with crackle can go through [grooveclean](https://github.com/Booyaka101/grooveclean) first. Leave out its `.removed` difference files with: `breakdig index D:\Rips\cleaned --exclude "*.removed.*"`.
- Files over 20 minutes are separated in 10-minute chunks. A section that crosses a chunk boundary is marked `seam`; `--skip-seams` drops them.

**Limitations:**

- On most commercial records the drums are almost never truly alone for two bars. Expect a handful of hits per album at the default setting; use `--silence-db 25` and `--min-bars 1` for near misses, or `--keep drums` to pull drums out of busier bars.
- Downbeat tracking can be wrong on rubato, very old recordings and music with no clear pulse. Bars far off a track's usual length are ignored rather than exported as nonsense.
- Separation quality is Demucs quality (or RoFormer/SCNet with `--cascade`). Sections are judged on separated stems but cut from the original mix, unless you ask for `--keep`.
- Tested on Windows 11 with Python 3.11. It should run on Linux; macOS will only have the CPU, which is slow.

</details>

<details>
<summary><strong>Development, releasing &amp; more screenshots</strong></summary>

```powershell
py -3.11 -m venv .venv
.venv\Scripts\pip install -e .[test]
.venv\Scripts\python -m pytest -q
```

The `gpu` tests run real Demucs separation and are skipped without CUDA. Set `BREAKDIG_MODELS` to reuse a model folder between runs. CI runs everything else on Windows and Linux with the CPU build of torch.

Releasing:

```powershell
python -m build
python packaging\make_windows_zip.py
twine upload dist\breakdig-0.4.0-py3-none-any.whl dist\breakdig-0.4.0.tar.gz
```

`make_windows_zip.py` writes `dist\breakdig-0.4.0-windows.zip` for the GitHub release. See [CHANGELOG.md](CHANGELOG.md) for release notes.

Additional UI captures: [docs/drums-only.png](docs/drums-only.png), [docs/playing.png](docs/playing.png), and [docs/vocals-only.png](docs/vocals-only.png).

</details>

<details>
<summary><strong>Credits &amp; license</strong></summary>

The demo uses Creative Commons music from the Internet Archive: "Retrovision" (MIXG032, CC BY-NC 3.0) with tracks by Zipp, Dog On Springs, Astat, Fedorov Mark, VAD and Igor Leontyev, and "Dont Believe The Hype" (SOSLP008, CC BY-NC-ND 2.5 IT) with tracks by Bebop and Innyu.

Separation is [Demucs](https://github.com/facebookresearch/demucs) through [audio-separator](https://github.com/nomadkaraoke/python-audio-separator). Downbeats come from [beat_this](https://github.com/CPJKU/beat_this).

Licensed under the [MIT License](LICENSE).

</details>

# AudioDedup.jl

Perceptual audio deduplication for Julia powered by **spectral constellation hashing** (`DSP.jl` + `FFMPEG.jl`) and **vectorized columnar self-joins** (`DuckDB.jl`).

Designed to detect duplicate tracks across differing formats (FLAC, MP3, M4A, OGG, WAV), bitrates, volume levels, and trimmed/padded intros at 100,000+ track scale.

## Features

- **Format-agnostic decoding:** Converts any FFmpeg-supported audio stream to 11,025 Hz mono PCM on the fly.
- **Volume-invariant fingerprinting:** Uses adaptive per-track quantile thresholding on 2D spectrogram local maxima so mastered and quiet versions produce matching constellation hashes.
- **Bounded-memory batch streaming:** Processes large libraries in parallel batches across `Threads.@threads` and streams hashes directly into DuckDB via `DuckDB.Appender`.
- **Incremental resume & checkpointing:** Automatically skips already-indexed file paths and periodically checkpoints DuckDB's WAL to survive interrupted runs.
- **Fast analytical matching:** Filters ubiquitous hashes (`LEFT ANTI JOIN`) and aligns time offsets across millions of fingerprint pairs using DuckDB's parallel join engine.

## Installation

Launch Julia with multiple threads enabled (`julia -t auto`) and install from your local path or repository URL:

```julia
using Pkg
Pkg.add(url="https://github.com")
```

## Quick Start

```julia
using AudioDedup

# 1. Open or create a persistent DuckDB fingerprint index
db = init_db("music_library.duckdb")

# 2. Gather audio files
audio_exts = Set([".mp3", ".flac", ".m4a", ".wav", ".ogg"])
files = [
    joinpath(root, f)
    for (root, _, fs) in walkdir("/path/to/music")
    for f in fs if lowercase(splitext(f)[2]) in audio_exts
]

# 3. Index files in parallel batches (safe to interrupt and re-run)
newly_indexed = index_files!(
    db,
    files;
    batch_size = 256,
    checkpoint_interval = 5_000,
    on_error = :warn
)
println("Indexed \$newly_indexed new tracks.")

# 4. Find duplicate pairs and their relative time offsets
duplicates = find_duplicates(db; min_aligned_hashes = 30)

for m in duplicates
    println("Match (confidence=(round(m.confidence, digits=2)), offset=(round(m.offset_seconds, digits=2))s):")
    println("  A: \$(m.track_a)")
    println("  B: \$(m.track_b)")
end
```

## Tuning Guide

### DSP Parameters (`FingerprintConfig`)
The default `FingerprintConfig()` is tuned for **~3-minute music tracks** (~2,000–3,500 hashes per song, ~40 KB in DuckDB):

| Parameter | Default | Description |
| :--- | :--- | :--- |
| `fs` | `11025` | Target mono sample rate (Hz) after FFmpeg resampling. |
| `nfft` / `noverlap` | `1024` / `512` | STFT window and hop size (~46.4 ms time resolution). |
| `f_rad` / `t_rad` | `8` / `10` | 2D neighborhood radius for spectral peak picking. |
| `quantile_thresh` | `0.85` | Keeps peaks above the 85th percentile of log-spectral power. |
| `dt_min` / `dt_max` | `2` / `65` | Time window (in frames) for pairing anchor peaks (~0.09s to ~3.0s). |
| `fan_out` | `5` | Maximum target peaks paired per anchor peak. |

* **Short clips (5–30s sound effects / samples):** Lower `quantile_thresh` to `0.75` and `t_rad` to `6` to increase hash density, and lower `min_aligned_hashes` in `find_duplicates` to `12–15`.
* **Long recordings (1h+ DJ mixes / podcasts):** Raise `min_aligned_hashes` to `60+` and increase `max_hash_freq` to `1500`.

### Scaling to 100k+ Tracks
Before calling `find_duplicates` on tens of millions of fingerprint rows, configure DuckDB's memory ceiling and disk spill directory:

```julia
using DBInterface
DBInterface.execute(db, """
    SET memory_limit = '8GB';
    SET temp_directory = '/tmp/duckdb_spill';
""")
```

## Running Tests

```julia
using Pkg
Pkg.test("AudioDedup")
```

# AudioDedup.jl

Perceptual audio deduplication for Julia powered by **spectral constellation hashing** (`DSP.jl` + `FFMPEG.jl`) and **vectorized columnar self-joins** (`DuckDB.jl`).

Designed to detect duplicate tracks across differing formats (FLAC, MP3, M4A, OGG, WAV), bitrates, volume levels, and trimmed/padded intros at 100,000+ track scale.

## Features

- **Format-agnostic decoding:** Converts any FFmpeg-supported audio stream to 11,025 Hz mono PCM on the fly.
- **Volume-invariant fingerprinting:** Picks 2D local maxima of the Hann-windowed power spectrogram above a per-track quantile threshold (with a relative silence floor), so mastered and quiet versions produce matching constellation hashes.
- **Bounded-memory streaming pipeline:** Decoding and hashing run on parallel tasks, so one long file never stalls the others; a single writer stores results in columnar batches.
- **Crash-safe incremental resume:** Each batch is written in one transaction, so an interrupted run never leaves a half-indexed track. Re-runs skip indexed paths and files that failed before (recorded in a `failed` table; pass `retry_failed = true` to retry). The WAL is checkpointed periodically.
- **Fast analytical matching:** Filters ubiquitous hashes (`ANTI JOIN`), then finds each pair's best-supported time offset (tolerating ±1 frame of jitter) with DuckDB's parallel join engine, returning one match per pair.
- **Self-describing index:** The `FingerprintConfig` is stored in the database, and indexing or matching with a different configuration raises an error.

## Installation

Launch Julia with multiple threads enabled (`julia -t auto`) and install from your local path or repository URL:

```julia
using Pkg
Pkg.add(url="https://github.com/hellemo/AudioDedup.jl")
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
    on_error = :warn,
    progress = true     # progress bar with throughput and ETA
)
println("Indexed $newly_indexed new tracks.")

# 4. Find duplicate pairs and their relative time offsets
#    (offset_seconds > 0 means the shared audio starts later in track_b)
duplicates = find_duplicates(db; min_aligned_hashes = 30, progress = true)

for m in duplicates
    println("Match (confidence=$(round(m.confidence, digits=2)), offset=$(round(m.offset_seconds, digits=2))s):")
    println("  A: $(m.track_a)")
    println("  B: $(m.track_b)")
end
```

When you're done, close the index with `close_db!(db)`. Unlike `DBInterface.close!`, it also releases the database file right away, which matters if you reopen, move or delete it in the same Julia session (on Windows, an open file can't be).

## Reviewing Duplicate Groups

The same song often appears on several CDs (album, compilation, box set). `duplicate_groups` merges the pairwise matches into groups of mutually duplicate tracks and suggests which copy to keep:

```julia
groups = duplicate_groups(duplicates)   # largest groups first

for g in groups
    println("KEEP    ", g.keep)
    foreach(p -> println("delete? ", p), g.candidates)
end

# One row per file, for review in a spreadsheet (edit the `action` column)
write_duplicate_report("duplicates.csv", groups)
```

The kept copy is chosen by `keep_score`: lossless formats (FLAC/WAV/AIFF/APE/WavPack) first, then Opus/OGG/M4A/AAC, then MP3/WMA, and within a format the largest file (≈ highest bitrate). Ties go to the shortest path. Pass your own ranking (higher wins), e.g. to prefer the original albums over compilations:

```julia
groups = duplicate_groups(duplicates;
    score = p -> (!occursin("Compilations", p), keep_score(p)...))
```

Groups are formed transitively (A~B and B~C puts A, B and C together). Use `min_confidence` (e.g. `0.2`) to drop weak matches, such as a remix that only shares part of the audio, so they don't chain unrelated versions into one group. The CSV report columns are `group, action, path, format, size_bytes, confidence, offset_seconds`, where `confidence` and `offset_seconds` are relative to the kept file.

## Tuning Guide

### DSP Parameters (`FingerprintConfig`)
The default `FingerprintConfig()` is tuned for **~3-minute music tracks**. Arguments are validated when the config is constructed. The config is stored in the index, so `find_duplicates` uses it automatically:

| Parameter | Default | Description |
| :--- | :--- | :--- |
| `fs` | `11025` | Target mono sample rate (Hz) after FFmpeg resampling. |
| `nfft` / `noverlap` | `1024` / `512` | STFT window and hop size (~46.4 ms time resolution). |
| `f_rad` / `t_rad` | `8` / `10` | 2D neighborhood radius for spectral peak picking. |
| `quantile_thresh` | `0.85` | Keeps peaks above the 85th percentile of non-silent spectral power. |
| `dt_min` / `dt_max` | `2` / `65` | Time window (in frames) for pairing anchor peaks (~0.09s to ~3.0s). `dt_max` must be < 4096. |
| `fan_out` | `5` | Maximum target peaks paired per anchor peak. |

* **Short clips (5–30s sound effects / samples):** Lower `quantile_thresh` to `0.75` and `t_rad` to `6` to increase hash density, and lower `min_aligned_hashes` in `find_duplicates` to `12–15`.
* **Long recordings (1h+ DJ mixes / podcasts):** Raise `min_aligned_hashes` to `60+` and increase `max_hash_freq` to `1500`.
* **`max_hash_freq`** defaults to 1% of the number of indexed tracks, clamped to `[20, 500]`. Matching cost grows with the *square* of a hash's frequency, so raising it makes `find_duplicates` much slower (on a 2000-track test library, 20 → ~24M join rows, 500 → ~1.3 billion).
* **`nfft`** may be at most ~2400 so that frequency bins fit the 10-bit hash fields.
* **`max_hash_freq`** may also be given as a fraction in `(0, 1)` of the number of indexed tracks.

### Scaling to 100k+ Tracks
`find_duplicates` processes anchor tracks in chunks of about `chunk_rows` join rows (default 20M), so peak memory stays bounded however large the library gets; lower `chunk_rows` if DuckDB runs out of memory, and pass `progress = true` for a progress bar. You can also cap DuckDB's memory and thread use and set a disk spill directory:

```julia
using DBInterface
DBInterface.execute(db, """
    SET memory_limit = '8GB';
    SET threads = 4;
    SET temp_directory = '/tmp/duckdb_spill';
""")
```

## Running Tests

```julia
using Pkg
Pkg.test("AudioDedup")
```

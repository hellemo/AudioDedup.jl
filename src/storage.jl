# Bumped whenever the hash layout changes; indexes built with another version are rejected.
const HASH_VERSION = 2

# `DBInterface.execute(db, sql)` leaves the prepared statement it creates to the garbage
# collector, and DuckDB.jl frees query results only when collected; either keeps the
# database file open (locked, on Windows) even after `close!(db)`. These helpers close
# both as soon as the result has been read.
function _query(f, db, sql, params = ())
    stmt = DBInterface.prepare(db, sql)
    try
        res = DBInterface.execute(stmt, params)
        try
            return f(res)
        finally
            DBInterface.close!(res)
        end
    finally
        DBInterface.close!(stmt)
    end
end

_exec(db, sql, params = ()) = _query(_ -> nothing, db, sql, params)

"""
    init_db(db_path = ":memory:") -> DuckDB.DB

Open (or create) a DuckDB fingerprint index at `db_path`.
"""
function init_db(db_path::AbstractString = ":memory:")
    db = DBInterface.connect(DuckDB.DB, db_path)
    for sql in (
        """CREATE TABLE IF NOT EXISTS tracks (
               track_id INTEGER PRIMARY KEY,
               path VARCHAR UNIQUE,
               hash_count INTEGER
           )""",
        """CREATE TABLE IF NOT EXISTS fingerprints (
               hash UINTEGER,
               track_id INTEGER,
               offset_t UINTEGER
           )""",
        """CREATE TABLE IF NOT EXISTS failed (
               path VARCHAR PRIMARY KEY,
               error VARCHAR
           )""",
        """CREATE TABLE IF NOT EXISTS config (
               key VARCHAR PRIMARY KEY,
               value VARCHAR
           )""",
    )
        _exec(db, sql)
    end
    return db
end

"""
    close_db!(db)

Close the index and release its database file. Use this instead of `close!(db)` when the
file will be reopened, moved or deleted in the same Julia session (on Windows, an open
file can't be). Statements and results that DuckDB.jl leaves to the garbage collector
(e.g. from your own `DBInterface.execute(db, sql)` calls) keep the file open until they
are collected, so this also runs a full GC.
"""
function close_db!(db::DuckDB.DB)
    DBInterface.close!(db)
    GC.gc(true)
    return nothing
end

_paths(db, sql) = _query(res -> Set{String}(String(row.path) for row in res), db, sql)

"""
    get_indexed_paths(db) -> Set{String}

Paths of all tracks stored in the index.
"""
get_indexed_paths(db::DuckDB.DB) = _paths(db, "SELECT path FROM tracks")

"""
    get_failed_paths(db) -> Set{String}

Paths that could not be decoded in earlier runs. These are skipped by
[`index_files!`](@ref) unless `retry_failed = true`.
"""
get_failed_paths(db::DuckDB.DB) = _paths(db, "SELECT path FROM failed")

# ---------------------------------------------------------------------------------------
# Stored fingerprint configuration
# ---------------------------------------------------------------------------------------

_scalar(db, sql, params = ()) = _query(res -> first(res)[1], db, sql, params)

"""
    stored_config(db) -> Union{FingerprintConfig,Nothing}

The `FingerprintConfig` the index was built with, or `nothing` for an empty index.
"""
function stored_config(db::DuckDB.DB)
    kv = _query(db, "SELECT key, value FROM config") do res
        Dict{String,String}(String(r.key) => String(r.value) for r in res)
    end
    if isempty(kv)
        _scalar(db, "SELECT COUNT(*) FROM tracks") == 0 || error(
            "This index was created by an older AudioDedup version with an incompatible " *
            "hash format; re-index into a new database.")
        return nothing
    end
    version = get(kv, "hash_version", "?")
    version == string(HASH_VERSION) || error(
        "This index uses hash format $version but this AudioDedup version uses " *
        "$HASH_VERSION; re-index into a new database.")
    args = (parse(fieldtype(FingerprintConfig, k), kv[String(k)]) for k in fieldnames(FingerprintConfig))
    return FingerprintConfig(args...)
end

function _check_or_store_config!(db::DuckDB.DB, cfg::FingerprintConfig)
    stored = stored_config(db)
    if stored === nothing
        _exec(db, "BEGIN TRANSACTION")
        try
            _exec(db, "INSERT INTO config VALUES (?, ?)", ("hash_version", string(HASH_VERSION)))
            for k in fieldnames(FingerprintConfig)
                _exec(db, "INSERT INTO config VALUES (?, ?)", (String(k), string(getfield(cfg, k))))
            end
            _exec(db, "COMMIT")
        catch
            _exec(db, "ROLLBACK")
            rethrow()
        end
    elseif stored != cfg
        throw(ArgumentError("cfg differs from the configuration this index was built with:\n" *
                            "  index: $stored\n  given: $cfg"))
    end
    return cfg
end

# ---------------------------------------------------------------------------------------
# Indexing
# ---------------------------------------------------------------------------------------

struct _Failure
    err::Any
end

# Column buffers for one transactional write.
struct _Batch
    track_id::Vector{Int32}
    path::Vector{String}
    hash_count::Vector{Int32}
    fp_hash::Vector{UInt32}
    fp_track::Vector{Int32}
    fp_offset::Vector{UInt32}
    failed_path::Vector{String}
    failed_msg::Vector{String}
end
_Batch() = _Batch(Int32[], String[], Int32[], UInt32[], Int32[], UInt32[], String[], String[])

Base.length(b::_Batch) = length(b.track_id) + length(b.failed_path)

function _push_track!(b::_Batch, id::Int32, path::String, fps::Vector{Fingerprint})
    push!(b.track_id, id)
    push!(b.path, path)
    push!(b.hash_count, Int32(length(fps)))
    for (h, t) in fps
        push!(b.fp_hash, h)
        push!(b.fp_track, id)
        push!(b.fp_offset, t)
    end
    return b
end

function _push_failure!(b::_Batch, path::String, err)
    push!(b.failed_path, path)
    push!(b.failed_msg, sprint(showerror, err))
    return b
end

"""
Write a batch in a single transaction, so an interrupted run never leaves a track
without (all of) its fingerprints. Returns the number of tracks written.
"""
function _commit!(db::DuckDB.DB, b::_Batch)
    length(b) == 0 && return 0
    ntracks = length(b.track_id)
    DuckDB.register_table(db, (hash = b.fp_hash, track_id = b.fp_track, offset_t = b.fp_offset), "_audiodedup_fp")
    DuckDB.register_table(db, (track_id = b.track_id, path = b.path, hash_count = b.hash_count), "_audiodedup_tracks")
    DuckDB.register_table(db, (path = b.failed_path, error = b.failed_msg), "_audiodedup_failed")
    try
        _exec(db, "BEGIN TRANSACTION")
        try
            _exec(db, "INSERT INTO fingerprints SELECT hash, track_id, offset_t FROM _audiodedup_fp")
            _exec(db, "INSERT INTO tracks SELECT track_id, path, hash_count FROM _audiodedup_tracks")
            _exec(db, "DELETE FROM failed WHERE path IN (SELECT path FROM _audiodedup_tracks)")
            _exec(db, "INSERT OR REPLACE INTO failed SELECT path, error FROM _audiodedup_failed")
            _exec(db, "COMMIT")
        catch
            _exec(db, "ROLLBACK")
            rethrow()
        end
    finally
        for name in ("_audiodedup_fp", "_audiodedup_tracks", "_audiodedup_failed")
            DuckDB.unregister_table(db, name)
        end
    end
    foreach(empty!, (b.track_id, b.path, b.hash_count, b.fp_hash, b.fp_track, b.fp_offset,
                     b.failed_path, b.failed_msg))
    return ntracks
end

function _fingerprint_worker(jobs::Channel{String}, results::Channel{Pair{String,Any}},
                             cfg::FingerprintConfig, abort::Threads.Atomic{Bool})
    for path in jobs
        abort[] && return
        res = try
            extract_hashes(load_mono_pcm(path, cfg.fs), cfg)
        catch err
            err isa InterruptException && rethrow()
            _Failure(err)
        end
        try
            put!(results, path => res)
        catch err
            err isa InvalidStateException && return   # writer closed the channel
            rethrow()
        end
    end
end

"""
    index_files!(db, files; cfg = FingerprintConfig(), batch_size = 256,
                 checkpoint_interval = 5_000, normalize_paths = true, on_error = :warn,
                 retry_failed = false, ntasks = Threads.nthreads(), progress = false) -> Int

Fingerprint `files` (any iterable of paths) and add them to the index; returns the
number of newly indexed tracks.

Files are decoded by `ntasks` parallel tasks and written by a single writer in
transactions of `batch_size` files, so the index is consistent at any interruption and a
re-run resumes where it stopped. Paths already in the index are skipped, as are paths
that failed in a previous run unless `retry_failed = true`.

`on_error` is `:warn` (log and record the failure), `:skip` (record silently) or
`:throw` (commit finished work, then rethrow the original exception).

`progress = true` shows a progress bar with throughput and ETA.
"""
function index_files!(
    db::DuckDB.DB,
    files;
    cfg::FingerprintConfig = FingerprintConfig(),
    batch_size::Integer = 256,
    checkpoint_interval::Integer = 5_000,
    normalize_paths::Bool = true,
    on_error::Symbol = :warn,
    retry_failed::Bool = false,
    ntasks::Integer = Threads.nthreads(),
    progress::Bool = false,
)
    on_error in (:warn, :skip, :throw) ||
        throw(ArgumentError("on_error must be :warn, :skip or :throw, got :$on_error"))
    batch_size >= 1 || throw(ArgumentError("batch_size must be ≥ 1, got $batch_size"))
    checkpoint_interval >= 1 ||
        throw(ArgumentError("checkpoint_interval must be ≥ 1, got $checkpoint_interval"))
    ntasks >= 1 || throw(ArgumentError("ntasks must be ≥ 1, got $ntasks"))

    _check_or_store_config!(db, cfg)

    # Skip already-indexed paths (and earlier failures) as well as repeats within `files`.
    skip = get_indexed_paths(db)
    retry_failed || union!(skip, get_failed_paths(db))
    pending = String[]
    for f in files
        p = normalize_paths ? abspath(f) : String(f)
        p in skip && continue
        push!(skip, p)
        push!(pending, p)
    end
    isempty(pending) && return 0

    jobs = Channel{String}(length(pending))
    foreach(p -> put!(jobs, p), pending)
    close(jobs)
    results = Channel{Pair{String,Any}}(2 * ntasks)   # bounds memory held by finished work
    abort = Threads.Atomic{Bool}(false)
    workers = [Threads.@spawn _fingerprint_worker(jobs, results, cfg, abort)
               for _ = 1:min(ntasks, length(pending))]
    closer = Threads.@spawn begin
        for w in workers
            try
                wait(w)
            catch
            end
        end
        close(results)
    end

    next_id = Int32(_scalar(db, "SELECT COALESCE(MAX(track_id), 0) FROM tracks"))
    batch = _Batch()
    indexed = 0
    nfailed = 0
    since_checkpoint = 0
    prog = Progress(length(pending); desc = "Indexing: ", enabled = progress, showspeed = true)
    try
        for (path, res) in results
            if res isa _Failure
                if on_error === :throw
                    indexed += _commit!(db, batch)
                    throw(res.err)
                end
                on_error === :warn && @warn "Skipping unreadable file" filepath = path exception = res.err
                _push_failure!(batch, path, res.err)
                nfailed += 1
            else
                next_id += Int32(1)
                _push_track!(batch, next_id, path, res)
            end
            if length(batch) >= batch_size
                n = _commit!(db, batch)
                indexed += n
                since_checkpoint += n
                if since_checkpoint >= checkpoint_interval
                    _exec(db, "CHECKPOINT")
                    since_checkpoint = 0
                end
            end
            next!(prog; showvalues = ((:failed, nfailed),))
        end
        indexed += _commit!(db, batch)
        finish!(prog)
    finally
        # On error/interrupt: stop workers after their current file and wait for them so
        # no FFmpeg processes outlive this call.
        abort[] = true
        close(results)
        wait(closer)
    end
    return indexed
end

# ---------------------------------------------------------------------------------------
# Matching
# ---------------------------------------------------------------------------------------

# The self-join emits Σ c² rows over hashes occurring c times, so its cost is controlled
# by (1) dropping frequent hashes and (2) processing anchor tracks in chunks so that the
# (pair, offset) aggregation never has to hold the whole join in memory.

const _FP_TABLE = "_audiodedup_match_fp"
const _HITS_TABLE = "_audiodedup_match_hits"
const _BEST_TABLE = "_audiodedup_match_best"

# Hits per (pair, exact offset) for anchor tracks in [lo, hi]. Kept per chunk so the
# aggregation is bounded by the chunk's share of the join.
const _CHUNK_PAIR_DT_SQL = """
CREATE OR REPLACE TEMP TABLE $_HITS_TABLE AS
SELECT a.track_id AS id_a, b.track_id AS id_b,
       CAST(b.offset_t AS BIGINT) - CAST(a.offset_t AS BIGINT) AS dt,
       COUNT(*) AS n
FROM $_FP_TABLE a
JOIN $_FP_TABLE b ON a.hash = b.hash AND a.track_id < b.track_id
WHERE a.track_id BETWEEN ? AND ?
GROUP BY ALL
"""

# Best-supported offset (±1 frame) per pair. A window sum over dt±1 is at most 3·max(n),
# so pairs whose busiest offset has fewer than ⌈min/3⌉ hits are dropped before the window
# (this removes nearly all chance pairs, which spread their few hits over many offsets).
const _CHUNK_BEST_SQL = """
INSERT INTO $_BEST_TABLE
WITH candidate_pairs AS (
    SELECT id_a, id_b FROM $_HITS_TABLE
    GROUP BY ALL HAVING SUM(n) >= ? AND MAX(n) >= ?
),
smoothed AS (
    SELECT p.id_a, p.id_b, p.dt,
           SUM(p.n) OVER w AS hits,
           SUM(p.n * p.dt) OVER w AS weighted_dt
    FROM $_HITS_TABLE p
    SEMI JOIN candidate_pairs c ON p.id_a = c.id_a AND p.id_b = c.id_b
    WINDOW w AS (PARTITION BY p.id_a, p.id_b ORDER BY p.dt
                 RANGE BETWEEN 1 PRECEDING AND 1 FOLLOWING)
)
SELECT id_a, id_b, hits, weighted_dt / hits AS avg_dt
FROM smoothed
WHERE hits >= ?
QUALIFY row_number() OVER (PARTITION BY id_a, id_b ORDER BY hits DESC, abs(dt), dt) = 1
"""

const _MATCHES_SQL = """
-- Orient each pair by path (track ids depend on the order parallel indexing finished).
SELECT LEAST(t1.path, t2.path) AS track_a,
       GREATEST(t1.path, t2.path) AS track_b,
       CASE WHEN t1.path <= t2.path THEN m.avg_dt ELSE -m.avg_dt END AS avg_dt,
       m.hits AS aligned_hits,
       CAST(m.hits AS DOUBLE) / LEAST(t1.hash_count, t2.hash_count) AS confidence
FROM $_BEST_TABLE m
JOIN tracks t1 ON m.id_a = t1.track_id
JOIN tracks t2 ON m.id_b = t2.track_id
ORDER BY m.hits DESC, track_a, track_b
"""

# Default hash-frequency cutoff: 1% of the library, clamped to [20, 500] rows.
_default_freq_limit(ntracks) = clamp(ceil(Int, 0.01 * ntracks), 20, 500)

"""
Split anchor tracks into contiguous id ranges whose estimated join output is about
`target` rows each. A row in a hash shared by `c` rows joins with at most `c - 1` others.
"""
function _anchor_chunks(db::DuckDB.DB, target::Integer)
    work = _query(db, """
        SELECT track_id, SUM(c - 1) AS work
        FROM $_FP_TABLE JOIN (SELECT hash, COUNT(*) AS c FROM $_FP_TABLE GROUP BY hash) USING (hash)
        GROUP BY track_id ORDER BY track_id""") do res
        [(Int(row.track_id), Int(row.work)) for row in res]
    end
    chunks = Tuple{Int,Int,Int}[]   # (lo, hi, estimated rows)
    lo, prev, acc = -1, -1, 0
    for (id, w) in work
        if lo >= 0 && acc + w > target
            push!(chunks, (lo, prev, acc))
            lo, acc = -1, 0
        end
        lo < 0 && (lo = id)
        acc += w
        prev = id
    end
    lo >= 0 && push!(chunks, (lo, prev, acc))
    return chunks
end

"""
    find_duplicates(db; cfg = nothing, min_aligned_hashes = 30, max_hash_freq = nothing,
                    chunk_rows = 20_000_000, progress = false) -> Vector{DuplicateMatch}

Find pairs of indexed tracks sharing at least `min_aligned_hashes` hashes at a consistent
time offset (±1 frame). Returns one match per pair, strongest first, with `track_a`
the alphabetically first path.

Hashes occurring more than `max_hash_freq` times are ignored as uninformative; they
dominate the cost of the self-join, which grows with the square of a hash's frequency.
A value in `(0, 1)` is taken as a fraction of the number of indexed tracks. The default
(`nothing`) is 1% of the library, clamped to `[20, 500]`.

Anchor tracks are processed in chunks producing about `chunk_rows` join rows each, which
bounds peak memory (lower it if DuckDB runs out of memory). `progress = true` shows a
progress bar over the chunks, weighted by their estimated work.

`cfg` defaults to the configuration stored in the index; passing a different one throws.
"""
function find_duplicates(
    db::DuckDB.DB;
    cfg::Union{Nothing,FingerprintConfig} = nothing,
    min_aligned_hashes::Integer = 30,
    max_hash_freq::Union{Nothing,Real} = nothing,
    chunk_rows::Integer = 20_000_000,
    progress::Bool = false,
)
    min_aligned_hashes >= 1 ||
        throw(ArgumentError("min_aligned_hashes must be ≥ 1, got $min_aligned_hashes"))
    max_hash_freq === nothing || max_hash_freq > 0 ||
        throw(ArgumentError("max_hash_freq must be positive, got $max_hash_freq"))
    chunk_rows >= 1 || throw(ArgumentError("chunk_rows must be ≥ 1, got $chunk_rows"))

    stored = stored_config(db)
    stored === nothing && return DuplicateMatch[]
    cfg === nothing || cfg == stored || throw(ArgumentError(
        "cfg differs from the configuration this index was built with:\n" *
        "  index: $stored\n  given: $cfg"))

    ntracks = _scalar(db, "SELECT COUNT(*) FROM tracks")
    freq_limit = if max_hash_freq === nothing
        _default_freq_limit(ntracks)
    elseif max_hash_freq < 1
        max(1, ceil(Int, max_hash_freq * ntracks))
    else
        floor(Int, max_hash_freq)
    end
    min_peak = cld(min_aligned_hashes, 3)

    progress && @info "Preparing fingerprints for matching" tracks = ntracks max_hash_freq = freq_limit
    try
        # Hashes seen once can't match anything; frequent ones are uninformative.
        _exec(db, """
            CREATE OR REPLACE TEMP TABLE $_FP_TABLE AS
            SELECT hash, track_id, offset_t FROM fingerprints
            SEMI JOIN (SELECT hash FROM fingerprints GROUP BY hash
                       HAVING COUNT(*) BETWEEN 2 AND ?) USING (hash)""", (freq_limit,))
        _exec(db, """
            CREATE OR REPLACE TEMP TABLE $_BEST_TABLE
            (id_a INTEGER, id_b INTEGER, hits HUGEINT, avg_dt DOUBLE)""")
        chunks = _anchor_chunks(db, chunk_rows)
        total = sum(last, chunks; init = 0)
        prog = Progress(max(total, 1); desc = "Matching: ", enabled = progress)
        done = 0
        for (i, (lo, hi, est)) in enumerate(chunks)
            _exec(db, _CHUNK_PAIR_DT_SQL, (lo, hi))
            _exec(db, _CHUNK_BEST_SQL, (min_aligned_hashes, min_peak, min_aligned_hashes))
            done += est
            update!(prog, done; showvalues = ((:chunk, "$i/$(length(chunks))"),))
        end
        finish!(prog)

        hop = hop_seconds(stored)
        return _query(db, _MATCHES_SQL) do res
            [DuplicateMatch(row.track_a, row.track_b, row.avg_dt * hop, row.aligned_hits, row.confidence)
             for row in res]
        end
    finally
        for name in (_FP_TABLE, _HITS_TABLE, _BEST_TABLE)
            _exec(db, "DROP TABLE IF EXISTS $name")
        end
    end
end

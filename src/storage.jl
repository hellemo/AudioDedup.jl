# Bumped whenever the hash layout changes; indexes built with another version are rejected.
const HASH_VERSION = 2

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
        DBInterface.execute(db, sql)
    end
    return db
end

_paths(db, sql) = Set{String}(String(row.path) for row in DBInterface.execute(db, sql))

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

_scalar(db, sql, params = ()) = first(DBInterface.execute(db, sql, params))[1]

"""
    stored_config(db) -> Union{FingerprintConfig,Nothing}

The `FingerprintConfig` the index was built with, or `nothing` for an empty index.
"""
function stored_config(db::DuckDB.DB)
    kv = Dict{String,String}(
        String(r.key) => String(r.value) for r in DBInterface.execute(db, "SELECT key, value FROM config")
    )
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
        DBInterface.execute(db, "BEGIN TRANSACTION")
        try
            DBInterface.execute(db, "INSERT INTO config VALUES (?, ?)", ("hash_version", string(HASH_VERSION)))
            for k in fieldnames(FingerprintConfig)
                DBInterface.execute(db, "INSERT INTO config VALUES (?, ?)", (String(k), string(getfield(cfg, k))))
            end
            DBInterface.execute(db, "COMMIT")
        catch
            DBInterface.execute(db, "ROLLBACK")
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
        DBInterface.execute(db, "BEGIN TRANSACTION")
        try
            DBInterface.execute(db, "INSERT INTO fingerprints SELECT hash, track_id, offset_t FROM _audiodedup_fp")
            DBInterface.execute(db, "INSERT INTO tracks SELECT track_id, path, hash_count FROM _audiodedup_tracks")
            DBInterface.execute(db, "DELETE FROM failed WHERE path IN (SELECT path FROM _audiodedup_tracks)")
            DBInterface.execute(db, "INSERT OR REPLACE INTO failed SELECT path, error FROM _audiodedup_failed")
            DBInterface.execute(db, "COMMIT")
        catch
            DBInterface.execute(db, "ROLLBACK")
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
                 retry_failed = false, ntasks = Threads.nthreads()) -> Int

Fingerprint `files` (any iterable of paths) and add them to the index; returns the
number of newly indexed tracks.

Files are decoded by `ntasks` parallel tasks and written by a single writer in
transactions of `batch_size` files, so the index is consistent at any interruption and a
re-run resumes where it stopped. Paths already in the index are skipped, as are paths
that failed in a previous run unless `retry_failed = true`.

`on_error` is `:warn` (log and record the failure), `:skip` (record silently) or
`:throw` (commit finished work, then rethrow the original exception).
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
    since_checkpoint = 0
    try
        for (path, res) in results
            if res isa _Failure
                if on_error === :throw
                    indexed += _commit!(db, batch)
                    throw(res.err)
                end
                on_error === :warn && @warn "Skipping unreadable file" filepath = path exception = res.err
                _push_failure!(batch, path, res.err)
            else
                next_id += Int32(1)
                _push_track!(batch, next_id, path, res)
            end
            if length(batch) >= batch_size
                n = _commit!(db, batch)
                indexed += n
                since_checkpoint += n
                if since_checkpoint >= checkpoint_interval
                    DBInterface.execute(db, "CHECKPOINT")
                    since_checkpoint = 0
                end
            end
        end
        indexed += _commit!(db, batch)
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

const _FIND_DUPLICATES_SQL = """
WITH common_hashes AS (
    SELECT hash FROM fingerprints GROUP BY hash HAVING COUNT(*) > ?
),
filtered_fp AS (
    SELECT f.hash, f.track_id, f.offset_t
    FROM fingerprints f
    ANTI JOIN common_hashes c ON f.hash = c.hash
),
pair_dt AS (   -- hits per pair and exact frame offset
    SELECT a.track_id AS id_a, b.track_id AS id_b,
           CAST(b.offset_t AS BIGINT) - CAST(a.offset_t AS BIGINT) AS dt,
           COUNT(*) AS n
    FROM filtered_fp a
    JOIN filtered_fp b ON a.hash = b.hash AND a.track_id < b.track_id
    GROUP BY ALL
),
candidate_pairs AS (   -- cheap upper bound before the window
    SELECT id_a, id_b FROM pair_dt GROUP BY ALL HAVING SUM(n) >= ?
),
smoothed AS (   -- sum over dt ± 1 frame so jitter at a bin edge doesn't split a match
    SELECT p.id_a, p.id_b, p.dt,
           SUM(p.n) OVER w AS hits,
           SUM(p.n * p.dt) OVER w AS weighted_dt
    FROM pair_dt p
    SEMI JOIN candidate_pairs c ON p.id_a = c.id_a AND p.id_b = c.id_b
    WINDOW w AS (PARTITION BY p.id_a, p.id_b ORDER BY p.dt
                 RANGE BETWEEN 1 PRECEDING AND 1 FOLLOWING)
),
best AS (   -- one row per pair: its best-supported offset
    SELECT id_a, id_b, hits, weighted_dt / hits AS avg_dt
    FROM smoothed
    WHERE hits >= ?
    QUALIFY row_number() OVER (PARTITION BY id_a, id_b ORDER BY hits DESC, abs(dt), dt) = 1
)
SELECT t1.path AS track_a,
       t2.path AS track_b,
       m.avg_dt AS avg_dt,
       m.hits AS aligned_hits,
       CAST(m.hits AS DOUBLE) / LEAST(t1.hash_count, t2.hash_count) AS confidence
FROM best m
JOIN tracks t1 ON m.id_a = t1.track_id
JOIN tracks t2 ON m.id_b = t2.track_id
ORDER BY m.hits DESC, track_a, track_b
"""

"""
    find_duplicates(db; cfg = nothing, min_aligned_hashes = 30, max_hash_freq = 500)
        -> Vector{DuplicateMatch}

Find pairs of indexed tracks sharing at least `min_aligned_hashes` hashes at a consistent
time offset (±1 frame). Returns one match per pair, strongest first.

Hashes occurring more than `max_hash_freq` times are ignored as uninformative (they also
dominate the cost of the self-join). A value in `(0, 1)` is taken as a fraction of the
number of indexed tracks.

`cfg` defaults to the configuration stored in the index; passing a different one throws.
"""
function find_duplicates(
    db::DuckDB.DB;
    cfg::Union{Nothing,FingerprintConfig} = nothing,
    min_aligned_hashes::Integer = 30,
    max_hash_freq::Real = 500,
)
    min_aligned_hashes >= 1 ||
        throw(ArgumentError("min_aligned_hashes must be ≥ 1, got $min_aligned_hashes"))
    max_hash_freq > 0 || throw(ArgumentError("max_hash_freq must be positive, got $max_hash_freq"))

    stored = stored_config(db)
    stored === nothing && return DuplicateMatch[]
    cfg === nothing || cfg == stored || throw(ArgumentError(
        "cfg differs from the configuration this index was built with:\n" *
        "  index: $stored\n  given: $cfg"))

    freq_limit = if max_hash_freq < 1
        max(1, ceil(Int, max_hash_freq * _scalar(db, "SELECT COUNT(*) FROM tracks")))
    else
        floor(Int, max_hash_freq)
    end

    hop = hop_seconds(stored)
    res = DBInterface.execute(db, _FIND_DUPLICATES_SQL, (freq_limit, min_aligned_hashes, min_aligned_hashes))
    return [
        DuplicateMatch(row.track_a, row.track_b, row.avg_dt * hop, row.aligned_hits, row.confidence)
        for row in res
    ]
end

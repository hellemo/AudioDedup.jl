using DuckDB, DBInterface

function init_db(db_path::AbstractString = ":memory:")
    db = DBInterface.connect(DuckDB.DB, db_path)
    DBInterface.execute(
        db,
        """
    CREATE TABLE IF NOT EXISTS tracks (
        track_id INTEGER PRIMARY KEY,
        path VARCHAR UNIQUE,
        hash_count INTEGER
    );
""",
    )
    DBInterface.execute(
        db,
        """
    CREATE TABLE IF NOT EXISTS fingerprints (
        hash UINTEGER,
        track_id INTEGER,
        offset_t UINTEGER
    );
""",
    )
    return db
end


function get_indexed_paths(db::DuckDB.DB)::Set{String}
    res = DBInterface.execute(db, "SELECT path FROM tracks")
    return Set{String}(String(row.path) for row in res)
end

function index_files!(
    db::DuckDB.DB,
    files::AbstractVector{<:AbstractString};
    cfg::FingerprintConfig = FingerprintConfig(),
    batch_size::Int = 256,
    checkpoint_interval::Int = 5_000,
    normalize_paths::Bool = true,
    on_error::Symbol = :warn, # :warn, :skip, or :throw
)
    isempty(files) && return 0

    # 1. Load already-indexed paths into a Set for O(1) incremental filtering
    existing = get_indexed_paths(db)
    seen_in_run = Set{String}()
    pending_files = String[]

    for f in files
        p = normalize_paths ? abspath(String(f)) : String(f)
        if !(p in existing) && !(p in seen_in_run)
            push!(pending_files, p)
            push!(seen_in_run, p)
        end
    end

    isempty(pending_files) && return 0

    res = DBInterface.execute(db, "SELECT COALESCE(MAX(track_id), 0) FROM tracks")
    next_id = Int32(first(res)[1])
    indexed_count = 0
    since_checkpoint = 0

    track_app = DuckDB.Appender(db, "tracks")
    fp_app = DuckDB.Appender(db, "fingerprints")

    try
        for batch in Iterators.partition(pending_files, batch_size)
            n = length(batch)
            batch_results = Vector{Union{Nothing,Vector{Tuple{UInt32,UInt32}}}}(nothing, n)

            # 2. Parallel DSP extraction for current batch
            Threads.@threads for i = 1:n
                filepath = batch[i]
                try
                    pcm = load_mono_pcm(filepath, cfg.fs)
                    batch_results[i] = extract_hashes(pcm, cfg)
                catch err
                    on_error === :throw && rethrow()
                    on_error === :warn &&
                        @warn "Skipping unreadable file" filepath exception = err
                end
            end

            # 3. Sequential flush to DuckDB Appender
            for i = 1:n
                fps = batch_results[i]
                isnothing(fps) && continue

                next_id += Int32(1)
                indexed_count += 1
                since_checkpoint += 1

                DuckDB.append(track_app, next_id)
                DuckDB.append(track_app, batch[i])
                DuckDB.append(track_app, Int32(length(fps)))
                DuckDB.end_row(track_app)

                for (h, t) in fps
                    DuckDB.append(fp_app, h)
                    DuckDB.append(fp_app, next_id)
                    DuckDB.append(fp_app, t)
                    DuckDB.end_row(fp_app)
                end
            end

            empty!(batch_results)

            # 4. Periodic checkpoint so interrupted 100k runs keep progress on disk
            if since_checkpoint >= checkpoint_interval
                DuckDB.close(track_app)
                DuckDB.close(fp_app)
                DBInterface.execute(db, "CHECKPOINT;")

                track_app = DuckDB.Appender(db, "tracks")
                fp_app = DuckDB.Appender(db, "fingerprints")
                since_checkpoint = 0
            end
        end
    finally
        DuckDB.close(track_app)
        DuckDB.close(fp_app)
    end

    return indexed_count
end


function find_duplicates(
    db::DuckDB.DB;
    cfg::FingerprintConfig = FingerprintConfig(),
    min_aligned_hashes::Int = 30,
    max_hash_freq::Int = 500,
)::Vector{DuplicateMatch}
    hop_seconds = (cfg.nfft - cfg.noverlap) / cfg.fs

    query = """
    WITH common_hashes AS (
        SELECT hash
        FROM fingerprints
        GROUP BY hash
        HAVING COUNT(*) > $max_hash_freq
    ),
        filtered_fp AS (
        SELECT f.hash, f.track_id, f.offset_t
        FROM fingerprints f
        ANTI JOIN common_hashes c ON f.hash = c.hash
    ),
        aligned AS (
        SELECT
            a.track_id AS id_a,
            b.track_id AS id_b,
            (CAST(b.offset_t AS BIGINT) - CAST(a.offset_t AS BIGINT)) // 2 AS dt_bin,
            AVG(CAST(b.offset_t AS BIGINT) - CAST(a.offset_t AS BIGINT)) AS avg_dt,
            COUNT(*) AS hits
        FROM filtered_fp a
        JOIN filtered_fp b
          ON a.hash = b.hash
         AND a.track_id < b.track_id
        GROUP BY id_a, id_b, dt_bin
        HAVING COUNT(*) >= $min_aligned_hashes
    )
    SELECT
        t1.path AS track_a,
        t2.path AS track_b,
        m.avg_dt * $hop_seconds AS offset_seconds,
        m.hits AS aligned_hits,
        CAST(m.hits AS DOUBLE) / LEAST(t1.hash_count, t2.hash_count) AS confidence
    FROM aligned m
    JOIN tracks t1 ON m.id_a = t1.track_id
    JOIN tracks t2 ON m.id_b = t2.track_id
    ORDER BY m.hits DESC;
    """

    matches = DuplicateMatch[]
    for row in DBInterface.execute(db, query)
        push!(
            matches,
            DuplicateMatch(
                row.track_a,
                row.track_b,
                row.offset_seconds,
                Int(row.aligned_hits),
                row.confidence,
            ),
        )
    end
    return matches
end

@testsnippet AudioTestHelpers begin
    using Random
    using FFMPEG
    using DBInterface
    using AudioDedup

    uniform(rng, lo, hi) = lo + (hi - lo) * rand(rng)

    function generate_synthetic_track(seed::Int, duration_sec::Real; fs::Int = 11025)
        rng = MersenneTwister(seed)
        n = round(Int, duration_sec * fs)
        t = (0:(n-1)) ./ fs
        sig = zeros(Float32, n)

        for _ = 1:18
            f0 = uniform(rng, 180.0, 4200.0)
            fm = uniform(rng, 0.2, 3.5)
            phase = uniform(rng, 0.0, 2π)
            amp = uniform(rng, 0.05, 0.25)
            @. sig += Float32(amp * sin(2π * f0 * t + 2.5 * sin(2π * fm * t + phase)))
        end

        sig .+= 0.03f0 .* randn(rng, Float32, n)
        return sig
    end

    function write_audio_file(filepath::AbstractString, samples::Vector{Float32}; fs::Int = 11025)
        raw_path = filepath * ".f32"
        write(raw_path, reinterpret(UInt8, samples))
        try
            run(`$(FFMPEG.ffmpeg()) -nostdin -y -v error -f f32le -ac 1 -ar $fs -i $raw_path $filepath`)
        finally
            rm(raw_path; force = true)
        end
    end
end

@testitem "Aqua" begin
    using Aqua, AudioDedup
    Aqua.test_all(AudioDedup)
end

@testitem "FingerprintConfig validation" begin
    using AudioDedup
    @test FingerprintConfig() == FingerprintConfig(nfft = 1024)
    @test_throws ArgumentError FingerprintConfig(noverlap = 1024)
    @test_throws ArgumentError FingerprintConfig(quantile_thresh = 1.0)
    @test_throws ArgumentError FingerprintConfig(dt_min = 10, dt_max = 5)
    @test_throws ArgumentError FingerprintConfig(nfft = 8192, noverlap = 4096)  # hash field overflow
    @test_throws ArgumentError FingerprintConfig(dt_max = 5000)
end

@testitem "Sliding max filter matches brute force" begin
    using AudioDedup: _local_max_filter
    S = rand(Float32, 37, 53)
    fr, tr = 3, 5
    M = _local_max_filter(S, fr, tr)
    ref = [maximum(S[max(1, f - fr):min(end, f + fr), max(1, t - tr):min(end, t + tr)])
           for f in axes(S, 1), t in axes(S, 2)]
    @test M == ref
end

@testitem "Constellation Hash Determinism & Robustness" setup = [AudioTestHelpers] begin
    cfg = FingerprintConfig()
    pcm = generate_synthetic_track(42, 15.0; fs = cfg.fs)

    hashes_orig = extract_hashes(pcm, cfg)
    @test length(hashes_orig) > 100
    @test extract_hashes(pcm, cfg) == hashes_orig
    @test extract_hashes(Float64.(pcm), cfg) isa Vector{Fingerprint}

    # -12 dB is an exact power-of-two scaling: hashes must be bit-identical
    @test extract_hashes(pcm .* 0.25f0, cfg) == hashes_orig

    # A non-power-of-two gain changes rounding; nearly all hashes must survive
    hashes_gain = extract_hashes(pcm .* 0.3f0, cfg)
    @test length(intersect(Set(hashes_gain), Set(hashes_orig))) >= 0.95 * length(hashes_orig)

    # Audio shorter than nfft returns an empty vector cleanly
    @test isempty(extract_hashes(zeros(Float32, 100), cfg))
    @test isempty(extract_hashes(zeros(Float32, 20_000), cfg))   # pure silence
end

@testitem "Offsets beyond 65535 frames" setup = [AudioTestHelpers] begin
    # Small hop so > typemax(UInt16) frames without a 50-minute signal
    cfg = FingerprintConfig(nfft = 64, noverlap = 56, f_rad = 2, t_rad = 4, dt_max = 40)
    pcm = generate_synthetic_track(7, 75_000 * 8 / cfg.fs; fs = cfg.fs)
    hashes = extract_hashes(pcm, cfg)
    @test maximum(last, hashes) > typemax(UInt16)
end

@testitem "Shifted Duplicate & Re-encode Detection" setup = [AudioTestHelpers] begin
    cfg = FingerprintConfig()

    mktempdir() do dir
        base_pcm = generate_synthetic_track(101, 20.0; fs = cfg.fs)

        # Track A: Original WAV
        file_a = joinpath(dir, "song_a.wav")
        write_audio_file(file_a, base_pcm; fs = cfg.fs)

        # Track B: Prepend 3.5 seconds of silence + re-encode as lossy MP3
        pad_samples = round(Int, 3.5 * cfg.fs)
        file_b = joinpath(dir, "song_b_shifted.mp3")
        write_audio_file(file_b, vcat(zeros(Float32, pad_samples), base_pcm); fs = cfg.fs)

        # Track C: Unrelated synthetic song
        file_c = joinpath(dir, "unrelated.wav")
        write_audio_file(file_c, generate_synthetic_track(999, 20.0; fs = cfg.fs); fs = cfg.fs)

        db = init_db(":memory:")
        @test index_files!(db, [file_a, file_b, file_c]; cfg = cfg, progress = true) == 3
        @test stored_config(db) == cfg

        matches = find_duplicates(db; min_aligned_hashes = 20)
        @test length(matches) == 1

        if !isempty(matches)
            m = matches[1]
            @test (m.track_a, m.track_b) == (abspath(file_a), abspath(file_b))
            @test isapprox(m.offset_seconds, 3.5; atol = 0.15)   # B starts later
            @test m.confidence > 0.01
        end

        # Fractional max_hash_freq and explicit (matching) cfg are accepted
        @test length(find_duplicates(db; cfg = cfg, min_aligned_hashes = 20, max_hash_freq = 0.9)) <= 1

        # Chunking doesn't change the result (chunk_rows = 1 puts each track in its own chunk)
        @test find_duplicates(db; min_aligned_hashes = 20, chunk_rows = 1) == matches
        @test find_duplicates(db; min_aligned_hashes = 20, chunk_rows = 1, progress = true) == matches
        @test find_duplicates(db; min_aligned_hashes = 20, max_hash_freq = 500) == matches
        @test_throws ArgumentError find_duplicates(db; chunk_rows = 0)

        # A different config is rejected for both indexing and matching
        other = FingerprintConfig(t_rad = 6)
        @test_throws ArgumentError find_duplicates(db; cfg = other)
        @test_throws ArgumentError index_files!(db, [file_a]; cfg = other)
    end
end

@testitem "Batch Streaming, Checkpointing & Incremental Resume" setup = [AudioTestHelpers] begin
    cfg = FingerprintConfig()

    mktempdir() do dir
        db_path = joinpath(dir, "library.duckdb")
        files = String[]

        for i = 1:6
            p = joinpath(dir, "track_$i.wav")
            write_audio_file(p, generate_synthetic_track(i, 8.0; fs = cfg.fs); fs = cfg.fs)
            push!(files, p)
        end

        bad_file = joinpath(dir, "corrupt.wav")
        write(bad_file, "not valid audio bytes")

        db = init_db(db_path)
        @test_throws ArgumentError index_files!(db, files; on_error = :wran)

        # Index first 3 valid tracks + 1 corrupt file
        opts = (cfg = cfg, batch_size = 2, checkpoint_interval = 2, on_error = :skip)
        @test index_files!(db, [files[1:3]..., bad_file]; opts...) == 3
        @test length(get_indexed_paths(db)) == 3
        @test get_failed_paths(db) == Set([bad_file])

        # Re-run with overlapping paths, a repeated path and the known-bad file:
        # only the 3 net-new tracks are indexed and the bad file is not retried
        @test index_files!(db, [files..., files[1], bad_file]; opts...) == 3
        @test length(get_indexed_paths(db)) == 6

        # Retrying still fails (and is recorded once); :throw surfaces the original error
        @test index_files!(db, [bad_file]; opts..., retry_failed = true) == 0
        @test get_failed_paths(db) == Set([bad_file])
        @test_throws ErrorException index_files!(db, [bad_file]; opts..., on_error = :throw, retry_failed = true)

        # Every track has all its fingerprints, and the index survives a reopen
        DBInterface.close!(db)
        db = init_db(db_path)
        counts = DBInterface.execute(db, """
            SELECT t.hash_count, COUNT(f.hash) AS n
            FROM tracks t LEFT JOIN fingerprints f USING (track_id)
            GROUP BY t.track_id, t.hash_count
        """)
        @test all(r -> r.hash_count == r.n, counts)
        @test length(get_indexed_paths(db)) == 6
    end
end

@testsnippet AudioTestHelpers begin
    using Random
    using FFMPEG
    using AudioDedup

    function generate_synthetic_track(seed::Int, duration_sec::Float64; fs::Int = 11025)
        rng = MersenneTwister(seed)
        n = round(Int, duration_sec * fs)
        t = (0:(n-1)) ./ fs
        sig = zeros(Float32, n)

        for _ = 1:18
            f0 = rand(rng, 180.0:4200.0)
            fm = rand(rng, 0.2:3.5)
            phase = rand(rng, 0.0:2π)
            amp = rand(rng, 0.05:0.25)
            @. sig += Float32(amp * sin(2π * f0 * t + 2.5 * sin(2π * fm * t + phase)))
        end

        sig .+= 0.03f0 .* randn(rng, Float32, n)
        return sig
    end

    function write_audio_file(
        filepath::AbstractString,
        samples::Vector{Float32};
        fs::Int = 11025,
    )
        raw_path = filepath * ".f32"
        write(raw_path, reinterpret(UInt8, samples))
        try
            run(
                `$(FFMPEG.ffmpeg()) -y -v quiet -f f32le -ac 1 -ar $fs -i $raw_path $filepath`,
            )
        finally
            rm(raw_path; force = true)
        end
    end
end

@testitem "Constellation Hash Determinism & Robustness" setup = [AudioTestHelpers] begin
    cfg = FingerprintConfig()
    pcm = generate_synthetic_track(42, 15.0; fs = cfg.fs)

    hashes_orig = extract_hashes(pcm, cfg)
    @test length(hashes_orig) > 100

    # Attenuating by -12 dB yields identical hashes via quantile thresholding
    hashes_quiet = extract_hashes(pcm .* 0.25f0, cfg)
    @test hashes_orig == hashes_quiet

    # Audio shorter than nfft returns an empty vector cleanly
    @test isempty(extract_hashes(zeros(Float32, 100), cfg))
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
        shifted_pcm = vcat(zeros(Float32, pad_samples), base_pcm)
        file_b = joinpath(dir, "song_b_shifted.mp3")
        write_audio_file(file_b, shifted_pcm; fs = cfg.fs)

        # Track C: Unrelated synthetic song
        other_pcm = generate_synthetic_track(999, 20.0; fs = cfg.fs)
        file_c = joinpath(dir, "unrelated.wav")
        write_audio_file(file_c, other_pcm; fs = cfg.fs)

        db = init_db(":memory:")
        added = index_files!(db, [file_a, file_b, file_c]; cfg = cfg)
        @test added == 3

        matches = find_duplicates(db; cfg = cfg, min_aligned_hashes = 20)
        @test length(matches) == 1

        if !isempty(matches)
            m = matches[1]
            @test Set([m.track_a, m.track_b]) == Set([abspath(file_a), abspath(file_b)])
            @test isapprox(abs(m.offset_seconds), 3.5; atol = 0.15)
            @test m.confidence > 0.01
        end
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

        # Index first 3 valid tracks + 1 corrupt file
        added_1 = index_files!(
            db,
            [files[1:3]..., bad_file];
            cfg = cfg,
            batch_size = 2,
            checkpoint_interval = 2,
            on_error = :skip,
        )
        @test added_1 == 3
        @test length(get_indexed_paths(db)) == 3

        # Re-run with overlapping paths + duplicate path in input; only 3 net-new tracks index
        added_2 = index_files!(
            db,
            [files..., files[1]];
            cfg = cfg,
            batch_size = 2,
            checkpoint_interval = 2,
            on_error = :skip,
        )
        @test added_2 == 3
        @test length(get_indexed_paths(db)) == 6
    end
end

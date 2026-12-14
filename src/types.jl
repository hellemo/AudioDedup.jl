"""
    Fingerprint

A single constellation hash: `(hash, offset)`, where `offset` is the STFT frame index
of the anchor peak.
"""
const Fingerprint = Tuple{UInt32,UInt32}

# Bit layout of a hash: | f_anchor (10) | f_target (10) | dt (12) |
const HASH_F_BITS = 10
const HASH_DT_BITS = 12

"""
    FingerprintConfig(; fs=11025, nfft=1024, noverlap=512, f_rad=8, t_rad=10,
                        quantile_thresh=0.85, dt_min=2, dt_max=65, fan_out=5)

Parameters for spectrogram peak picking and constellation hashing. The defaults are
tuned for ~3-minute music tracks (~21.5 frames/s, ~0.46 s temporal neighborhood,
~3 s pairing window). Arguments are validated on construction.
"""
Base.@kwdef struct FingerprintConfig
    fs::Int = 11025
    nfft::Int = 1024
    noverlap::Int = 512
    f_rad::Int = 8
    t_rad::Int = 10
    quantile_thresh::Float64 = 0.85
    dt_min::Int = 2
    dt_max::Int = 65
    fan_out::Int = 5

    function FingerprintConfig(fs, nfft, noverlap, f_rad, t_rad, quantile_thresh,
                               dt_min, dt_max, fan_out)
        fs > 0 || throw(ArgumentError("fs must be positive, got $fs"))
        nfft > 0 || throw(ArgumentError("nfft must be positive, got $nfft"))
        0 <= noverlap < nfft ||
            throw(ArgumentError("noverlap must satisfy 0 ≤ noverlap < nfft, got $noverlap"))
        f_rad >= 1 || throw(ArgumentError("f_rad must be ≥ 1, got $f_rad"))
        t_rad >= 1 || throw(ArgumentError("t_rad must be ≥ 1, got $t_rad"))
        0 < quantile_thresh < 1 ||
            throw(ArgumentError("quantile_thresh must be in (0, 1), got $quantile_thresh"))
        1 <= dt_min <= dt_max ||
            throw(ArgumentError("need 1 ≤ dt_min ≤ dt_max, got dt_min=$dt_min, dt_max=$dt_max"))
        fan_out >= 1 || throw(ArgumentError("fan_out must be ≥ 1, got $fan_out"))
        max_f = max_freq_bin(nfft)
        max_f < (1 << HASH_F_BITS) || throw(ArgumentError(
            "nfft=$nfft gives $max_f usable frequency bins, which does not fit the " *
            "$HASH_F_BITS-bit hash field (max nfft ≈ 2400)"))
        dt_max < (1 << HASH_DT_BITS) ||
            throw(ArgumentError("dt_max must be < $(1 << HASH_DT_BITS), got $dt_max"))
        return new(fs, nfft, noverlap, f_rad, t_rad, quantile_thresh, dt_min, dt_max, fan_out)
    end
end

# Highest frequency bin used for peaks: 85% of Nyquist.
max_freq_bin(nfft::Integer) = floor(Int, (nfft ÷ 2 + 1) * 0.85)

hop_seconds(cfg::FingerprintConfig) = (cfg.nfft - cfg.noverlap) / cfg.fs

"""
    DuplicateMatch

A detected duplicate pair (`track_a` sorts before `track_b`). `offset_seconds` is the time shift of `track_b` relative to
`track_a`: positive means the shared content starts later in `track_b`.
`confidence` is `aligned_hits / min(hash_count_a, hash_count_b)`.
"""
struct DuplicateMatch
    track_a::String
    track_b::String
    offset_seconds::Float64
    aligned_hits::Int
    confidence::Float64
end

struct FingerprintConfig
    fs::Int
    nfft::Int
    noverlap::Int
    f_rad::Int
    t_rad::Int
    quantile_thresh::Float64
    dt_min::Int
    dt_max::Int
    fan_out::Int
end

# Tuned defaults for ~3-minute music tracks (~21.5 frames/sec)
function FingerprintConfig(;
    fs::Int = 11025,
    nfft::Int = 1024,
    noverlap::Int = 512,
    f_rad::Int = 8,
    t_rad::Int = 10,          # ~0.46s temporal neighborhood
    quantile_thresh::Float64 = 0.85, # Keep top 15% energy peaks per track
    dt_min::Int = 2,
    dt_max::Int = 65,         # ~3.0s target pairing window
    fan_out::Int = 5,
)
    return FingerprintConfig(
        fs,
        nfft,
        noverlap,
        f_rad,
        t_rad,
        quantile_thresh,
        dt_min,
        dt_max,
        fan_out,
    )
end

struct DuplicateMatch
    track_a::String
    track_b::String
    offset_seconds::Float64
    aligned_hits::Int
    confidence::Float64
end

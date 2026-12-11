# Spectrogram cells more than this far below the track's loudest cell count as silence.
# Relative (not absolute), so the peak threshold is invariant to overall gain.
const SILENCE_DB = 80

"""
    load_mono_pcm(filepath, fs) -> Vector{Float32}

Decode the first audio stream of `filepath` with FFmpeg and resample it to mono
`Float32` PCM at `fs` Hz. Throws an `ErrorException` containing FFmpeg's error output
if decoding fails.
"""
function load_mono_pcm(filepath::AbstractString, fs::Integer)
    # `file:` stops paths starting with '-' or containing a protocol ("http:") from
    # being interpreted by FFmpeg; -nostdin keeps FFmpeg from consuming/blocking on stdin.
    cmd = `$(FFMPEG.ffmpeg()) -nostdin -v error -i file:$filepath -map 0:a:0
           -f f32le -ac 1 -ar $fs -`
    errbuf = IOBuffer()
    raw = try
        read(pipeline(cmd; stderr = errbuf))
    catch err
        err isa ProcessFailedException || rethrow()
        msg = strip(String(take!(errbuf)))
        error("FFmpeg failed to decode $(repr(filepath)): ", isempty(msg) ? "unknown error" : msg)
    end
    n = length(raw) ÷ sizeof(Float32)
    samples = Vector{Float32}(undef, n)
    GC.@preserve raw samples unsafe_copyto!(pointer(samples), Ptr{Float32}(pointer(raw)), n)
    return samples
end

"""
    _sliding_max!(y, x, r, dq)

Write the centered running maximum of `x` with radius `r` (window clipped at the
boundaries) into `y`, in O(length(x)) using a monotone deque. `dq` is scratch space of
length ≥ `length(x)`. Both `x` and `y` must use 1-based indexing.
"""
function _sliding_max!(y::AbstractVector, x::AbstractVector, r::Int, dq::Vector{Int})
    n = length(x)
    head, tail, j = 1, 0, 1
    @inbounds for i = 1:n
        while j <= min(n, i + r)
            v = x[j]
            while tail >= head && x[dq[tail]] <= v
                tail -= 1
            end
            tail += 1
            dq[tail] = j
            j += 1
        end
        while dq[head] < i - r
            head += 1
        end
        y[i] = x[dq[head]]
    end
    return y
end

"""
    _local_max_filter(S, f_rad, t_rad) -> Matrix

2-D maximum filter over a `(2f_rad+1) × (2t_rad+1)` rectangle, computed separably.
"""
function _local_max_filter(S::AbstractMatrix{T}, f_rad::Int, t_rad::Int) where {T}
    nf, nt = size(S)
    tmp = Matrix{T}(undef, nf, nt)
    out = Matrix{T}(undef, nf, nt)
    dq = Vector{Int}(undef, max(nf, nt))
    for t = 1:nt                          # along frequency (contiguous columns)
        _sliding_max!(view(tmp, :, t), view(S, :, t), f_rad, dq)
    end
    row_in = Vector{T}(undef, nt)
    row_out = Vector{T}(undef, nt)
    for f = 1:nf                          # along time (copy strided rows once)
        copyto!(row_in, view(tmp, f, :))
        _sliding_max!(row_out, row_in, t_rad, dq)
        out[f, :] = row_out
    end
    return out
end

"""
    extract_hashes(samples, cfg::FingerprintConfig) -> Vector{Fingerprint}

Compute constellation hashes for mono PCM `samples` sampled at `cfg.fs`. Peaks are local
maxima of the power spectrogram above a per-track quantile threshold (so the result
is invariant to overall gain); each anchor peak is paired with up to `cfg.fan_out` later
peaks between `cfg.dt_min` and `cfg.dt_max` frames away.
"""
function extract_hashes(samples::AbstractVector{<:Real}, cfg::FingerprintConfig)
    hashes = Fingerprint[]
    length(samples) < cfg.nfft && return hashes

    spec = spectrogram(samples, cfg.nfft, cfg.noverlap; fs = cfg.fs, window = hanning)
    # Peaks and the quantile threshold are invariant under monotone transforms, so work on
    # raw power: no log/floor that would break gain invariance, and gains are exact up to
    # floating-point rounding (bit-exact for power-of-two gains).
    S = power(spec)
    T = eltype(S)
    n_times = size(S, 2)

    # Ignore the top of the band, where lossy codecs low-pass and alias.
    max_f = min(max_freq_bin(cfg.nfft), size(S, 1))
    (n_times <= 2 * cfg.t_rad || max_f <= 2 * cfg.f_rad) && return hashes
    Sv = @view S[1:max_f, :]

    # Threshold on non-silent cells only, so leading/trailing silence doesn't shift it.
    floor_power = maximum(Sv) * T(10)^(-SILENCE_DB / 10)
    active = filter(>(floor_power), vec(Sv))
    isempty(active) && return hashes
    thresh = quantile!(active, cfg.quantile_thresh)

    M = _local_max_filter(Sv, cfg.f_rad, cfg.t_rad)

    # Peaks as (frame, bin), ordered by frame — required by the pairing loop below.
    peaks = Tuple{Int,Int}[]
    for t = (1+cfg.t_rad):(n_times-cfg.t_rad), f = (1+cfg.f_rad):(max_f-cfg.f_rad)
        v = Sv[f, t]
        (v > thresh && v == M[f, t]) && push!(peaks, (t, f))
    end

    sizehint!(hashes, length(peaks) * cfg.fan_out)
    for i in eachindex(peaks)
        t1, f1 = peaks[i]
        paired = 0
        for j = (i+1):lastindex(peaks)
            t2, f2 = peaks[j]
            dt = t2 - t1
            dt < cfg.dt_min && continue
            dt > cfg.dt_max && break
            push!(hashes, (pack_hash(f1, f2, dt), UInt32(t1)))
            paired += 1
            paired >= cfg.fan_out && break
        end
    end
    return hashes
end

# Field widths are guaranteed by FingerprintConfig's validation.
@inline pack_hash(f1::Integer, f2::Integer, dt::Integer) =
    (UInt32(f1) << (HASH_F_BITS + HASH_DT_BITS)) | (UInt32(f2) << HASH_DT_BITS) | UInt32(dt)

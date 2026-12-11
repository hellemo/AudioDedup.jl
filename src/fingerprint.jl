using FFMPEG, DSP, Statistics

function load_mono_pcm(filepath::AbstractString, fs::Int)::Vector{Float32}
    cmd = `$(FFMPEG.ffmpeg()) -v quiet -i $filepath -f f32le -ac 1 -ar $fs -`
    raw_bytes = read(cmd)
    return reinterpret(Float32, raw_bytes)
end

function extract_hashes(
    samples::AbstractVector{Float32},
    cfg::FingerprintConfig,
)::Vector{Tuple{UInt32,UInt32}}
    length(samples) < cfg.nfft && return Tuple{UInt32,UInt32}[]

    spec = spectrogram(samples, cfg.nfft, cfg.noverlap; fs = cfg.fs)
    S = log10.(power(spec) .+ 1.0f-10)
    n_freqs, n_times = size(S)

    # Cap at 85% of Nyquist to avoid lossy codec (MP3/AAC) steep low-pass filter artifacts
    max_f = floor(Int, n_freqs * 0.85)
    (n_times <= 2 * cfg.t_rad || max_f <= 2 * cfg.f_rad) && return Tuple{UInt32,UInt32}[]

    # Compute threshold on non-silent frames only so leading/trailing silence doesn't shift peaks
    active_vals = filter(x -> x > -9.5f0, vec(@view S[1:max_f, :]))
    isempty(active_vals) && return Tuple{UInt32,UInt32}[]
    thresh = quantile(active_vals, cfg.quantile_thresh)

    peaks = Tuple{UInt16,UInt16}[]
    sizehint!(peaks, n_times * 2)

    for t = (1+cfg.t_rad):(n_times-cfg.t_rad)
        for f = (1+cfg.f_rad):(max_f-cfg.f_rad)
            val = S[f, t]
            val <= thresh && continue
            patch = @view S[(f-cfg.f_rad):(f+cfg.f_rad), (t-cfg.t_rad):(t+cfg.t_rad)]
            if val == maximum(patch)
                push!(peaks, (UInt16(t), UInt16(f)))
            end
        end
    end

    hashes = Tuple{UInt32,UInt32}[]
    sizehint!(hashes, length(peaks) * cfg.fan_out)

    for i in eachindex(peaks)
        t1, f1 = peaks[i]
        paired = 0
        for j = (i+1):length(peaks)
            t2, f2 = peaks[j]
            dt = Int(t2) - Int(t1)
            dt < cfg.dt_min && continue
            dt > cfg.dt_max && break

            # Quantize by 1 bit (>> 1) so ±1 bin/frame jitter from MP3/AAC encoding
            # or arbitrary sub-hop trimming still maps to the identical hash
            qf1 = UInt32(f1 >> 1)
            qf2 = UInt32(f2 >> 1)
            qdt = UInt32(dt >> 1)
            h = ((qf1 & 0x3FF) << 22) | ((qf2 & 0x3FF) << 12) | (qdt & 0xFFF)
            push!(hashes, (h, UInt32(t1)))

            paired += 1
            paired >= cfg.fan_out && break
        end
    end

    return hashes
end

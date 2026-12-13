module AudioDedup

using DBInterface
using DSP: spectrogram, power, hanning
using DuckDB
using FFMPEG
using ProgressMeter: Progress, next!, update!, finish!
using Statistics: quantile!

export FingerprintConfig, DuplicateMatch, Fingerprint
export load_mono_pcm, extract_hashes
export init_db, get_indexed_paths, get_failed_paths, stored_config
export index_files!, find_duplicates

include("types.jl")
include("fingerprint.jl")
include("storage.jl")

end

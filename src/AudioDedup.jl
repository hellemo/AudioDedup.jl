module AudioDedup

using DBInterface
using DSP: spectrogram, power, hanning
using DuckDB
using FFMPEG
using ProgressMeter: Progress, next!, update!, finish!
using Statistics: quantile!

export FingerprintConfig, DuplicateMatch, Fingerprint
export load_mono_pcm, extract_hashes
export init_db, close_db!, get_indexed_paths, get_failed_paths, stored_config
export index_files!, find_duplicates
export DuplicateGroup, duplicate_groups, keep_score, write_duplicate_report

include("types.jl")
include("fingerprint.jl")
include("storage.jl")
include("groups.jl")

end

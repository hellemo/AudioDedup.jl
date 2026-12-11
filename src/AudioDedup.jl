module AudioDedup

export FingerprintConfig, DuplicateMatch
export load_mono_pcm, extract_hashes
export init_db, get_indexed_paths, index_files!, find_duplicates

include("types.jl")
include("fingerprint.jl")
include("storage.jl")

end

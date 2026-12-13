"""
    DuplicateGroup

A set of tracks that are all duplicates of each other (directly or through other
members). `keep` is the suggested copy to keep and `candidates` are the others, best
first, as candidates for deletion. `matches` holds the pairwise matches within the group.
"""
struct DuplicateGroup
    keep::String
    candidates::Vector{String}
    matches::Vector{DuplicateMatch}
end

Base.length(g::DuplicateGroup) = 1 + length(g.candidates)
members(g::DuplicateGroup) = [g.keep; g.candidates]

# Lossless first, then common lossy codecs. Unknown extensions rank lowest.
const FORMAT_RANK = Dict(
    ".flac" => 4, ".wav" => 4, ".aiff" => 4, ".aif" => 4, ".ape" => 4, ".wv" => 4,
    ".opus" => 2, ".ogg" => 2, ".m4a" => 2, ".aac" => 2,
    ".mp3" => 1, ".wma" => 1,
)

"""
    keep_score(path) -> Tuple

Default ranking used to pick the copy to keep: lossless formats first (FLAC/WAV/AIFF/…),
then Opus/OGG/M4A/AAC, then MP3/WMA; within a format the larger file (≈ higher bitrate)
wins. Files that can't be found on disk get size 0. Higher is better.
"""
function keep_score(path::AbstractString)
    rank = get(FORMAT_RANK, lowercase(splitext(path)[2]), 0)
    size = try
        filesize(path)
    catch
        0
    end
    return (rank, size)
end

"""
    duplicate_groups(matches; min_confidence = 0.0, score = keep_score) -> Vector{DuplicateGroup}

Combine pairwise `matches` (from [`find_duplicates`](@ref)) into groups of mutually
duplicate tracks, e.g. the same song ripped from several CDs. In each group the track
with the highest `score(path)` is suggested as `keep` (ties go to the shortest, then
alphabetically first path); the rest are `candidates` for deletion.

Matches with `confidence < min_confidence` are ignored. Raising it avoids chaining
tracks that only share a part (e.g. a live version and its sampled intro) into one group.

Groups are returned largest first. See [`write_duplicate_report`](@ref) to export them
for review.
"""
function duplicate_groups(
    matches::AbstractVector{DuplicateMatch};
    min_confidence::Real = 0.0,
    score = keep_score,
)
    kept = [m for m in matches if m.confidence >= min_confidence]

    # Union-find over paths.
    index = Dict{String,Int}()
    paths = String[]
    id(p) = get!(() -> (push!(paths, p); length(paths)), index, p)
    parent = Int[]
    function root(i)
        while parent[i] != i
            parent[i] = parent[parent[i]]
            i = parent[i]
        end
        return i
    end
    for m in kept
        a, b = id(m.track_a), id(m.track_b)
        while length(parent) < length(paths)
            push!(parent, length(parent) + 1)
        end
        ra, rb = root(a), root(b)
        ra != rb && (parent[max(ra, rb)] = min(ra, rb))
    end

    comps = Dict{Int,Vector{String}}()
    for (i, p) in enumerate(paths)
        push!(get!(Vector{String}, comps, root(i)), p)
    end
    comp_matches = Dict{Int,Vector{DuplicateMatch}}()
    for m in kept
        push!(get!(Vector{DuplicateMatch}, comp_matches, root(index[m.track_a])), m)
    end

    groups = DuplicateGroup[]
    for (r, ps) in comps
        scores = Dict(p => score(p) for p in ps)
        sort!(ps)   # alphabetical tie-break; the stable sort below keeps it
        sort!(ps; by = p -> (scores[p], -length(p)), rev = true, alg = Base.Sort.DEFAULT_STABLE)
        push!(groups, DuplicateGroup(ps[1], ps[2:end], comp_matches[r]))
    end
    sort!(groups; by = g -> (-length(g), g.keep))
    return groups
end

_csv(x) = string(x)
_csv(::Nothing) = ""
_csv(s::AbstractString) = '"' * replace(s, '"' => "\"\"") * '"'

"""
    write_duplicate_report(io_or_path, groups)

Write `groups` (from [`duplicate_groups`](@ref)) as CSV with one row per file:

`group, action, path, format, size_bytes, confidence, offset_seconds`

`action` is `keep` or `delete?`. `confidence` and `offset_seconds` describe the file's
direct match with the group's kept file (offset > 0: the audio starts later in this file)
and are empty for the kept file itself, or when the file only matched another candidate.
Edit the `action` column in a spreadsheet to review the suggestions.
"""
function write_duplicate_report(io::IO, groups::AbstractVector{DuplicateGroup})
    println(io, "group,action,path,format,size_bytes,confidence,offset_seconds")
    for (gi, g) in enumerate(groups)
        for p in members(g)
            conf = offset = nothing
            if p != g.keep
                i = findfirst(m -> (m.track_a, m.track_b) in ((g.keep, p), (p, g.keep)), g.matches)
                if i !== nothing
                    m = g.matches[i]
                    conf = round(m.confidence; digits = 3)
                    offset = round(m.track_a == g.keep ? m.offset_seconds : -m.offset_seconds; digits = 2) + 0.0  # no "-0.0"
                end
            end
            size = try
                filesize(p)
            catch
                nothing
            end
            println(io, join((gi, p == g.keep ? "keep" : "delete?", _csv(p),
                              lstrip(lowercase(splitext(p)[2]), '.'), _csv(size), _csv(conf),
                              _csv(offset)), ','))
        end
    end
    return nothing
end

write_duplicate_report(path::AbstractString, groups::AbstractVector{DuplicateGroup}) =
    open(io -> write_duplicate_report(io, groups), path, "w")

# Tahoe-100M single cells, read in place from the raw parquet shards (cfg raw_dir): cell index, per-cell log1p CP10k and
# top-k tokens, the in-memory cell sample, the training stream

default_sc_path() = joinpath(PKG_DIR, "data", "tahoe_sc.jld2")
shard_dir(raw_dir::AbstractString) = joinpath(raw_dir, "data")
list_shards(raw_dir::AbstractString) = sort(filter(f -> endswith(f, ".parquet"), readdir(shard_dir(raw_dir))))

# pyarrow.parquet, its thread pools capped to the job's cpus (default = every core of the node)
const PARQUET = Ref{Any}(nothing)
function parquet()
    if isnothing(PARQUET[])
        pyarrow = PyCall.pyimport("pyarrow")
        n_threads = something(
            tryparse(Int, get(ENV, "LANES_CPUS", "")),
            tryparse(Int, get(ENV, "SLURM_CPUS_PER_TASK", "")),
            4,
        )
        pyarrow.set_cpu_count(n_threads)
        pyarrow.set_io_thread_count(n_threads)
        # malloc returns freed shard buffers; the default pool (mimalloc) kept them (308 shards: 37 GB vs 9 GB peak)
        pyarrow.set_memory_pool(pyarrow.system_memory_pool())
        PARQUET[] = PyCall.pyimport("pyarrow.parquet")
    end
    return PARQUET[]
end

# Julia copy of a 1-d numpy array, straight from its buffer (PyCall's own conversion of these read-only arrays goes
# element by element: 6-9 s per column of a shard)
function np_vector(::Type{T}, arr::PyCall.PyObject) where T
    string(arr.dtype.name) == lowercase(string(T)) || error("numpy dtype $(arr.dtype.name), expected $T")
    n = convert(Int, arr.size)
    out = Vector{T}(undef, n)
    if n > 0
        unsafe_copyto!(pointer(out), Ptr{T}(convert(UInt, arr.__array_interface__["data"][1])), n)
    end
    return out
end
np_vector(::Type{T}, col, field::Symbol) where T = np_vector(T, PyCall.pycall(getproperty(col, field).to_numpy, PyCall.PyObject))

# one shard: flat gene tokens and counts, per-cell offsets (cell i = entries off[i]+1 : off[i+1])
function read_shard(path::AbstractString)
    table = parquet().read_table(path, columns=["genes", "expressions"])
    gene_col = table.column("genes").combine_chunks()
    expr_col = table.column("expressions").combine_chunks()
    return (
        genes = np_vector(Int64, gene_col, :values),
        off = Int64.(np_vector(Int32, gene_col, :offsets)),
        expr = np_vector(Float32, expr_col, :values),
    )
end

# the cells locs (1-based within the shard, sorted) of one shard: whole shard, or only the row groups that hold them when
# that is under half of the shard; returns the shard columns and each wanted cell's row in them (rows[l] for cell l, 0 = not read)
function read_shard_cells(path::AbstractString, locs::AbstractVector{<:Integer}, n_cells::Int)
    file = parquet().ParquetFile(path)
    file_meta = file.metadata
    n_groups = convert(Int, file_meta.num_row_groups)
    group_sizes = [convert(Int, file_meta.row_group(i).num_rows) for i in 0:n_groups-1]
    group_starts = cumsum([0; group_sizes[1:end-1]])
    sum(group_sizes) == n_cells ||
        error("shard $(basename(path)) has $(sum(group_sizes)) cells, the index $n_cells: rebuild it with scripts/prepare_cells.jl")
    needed = sort(unique(searchsortedlast.(Ref(group_starts), locs .- 1)))
    if 2 * length(needed) >= n_groups
        shard = read_shard(path)
        return shard, collect(1:n_cells)
    end
    table = file.read_row_groups(needed .- 1, columns=["genes", "expressions"])
    gene_col = table.column("genes").combine_chunks()
    expr_col = table.column("expressions").combine_chunks()
    shard = (
        genes = np_vector(Int64, gene_col, :values),
        off = Int64.(np_vector(Int32, gene_col, :offsets)),
        expr = np_vector(Float32, expr_col, :values),
    )
    rows = zeros(Int, n_cells)
    n_read = 0
    for group in needed
        rows[group_starts[group]+1:group_starts[group]+group_sizes[group]] .= n_read .+ (1:group_sizes[group])
        n_read += group_sizes[group]
    end
    length(shard.off) - 1 == n_read ||
        error("row groups of $(basename(path)) gave $(length(shard.off) - 1) cells, expected $n_read")
    return shard, rows
end

# well (sample) and cell line of every cell of a shard, as codes into the shard's own value lists
function read_shard_meta(path::AbstractString)
    table = parquet().read_table(path, columns=["sample", "cell_line_id"])
    # 1-based dictionary codes of a column and its value list
    function codes(name)
        col = table.column(name).combine_chunks().dictionary_encode()
        return (
            convert(Vector{Int32}, col.indices.to_numpy()) .+ Int32(1),
            convert(Vector{String}, col.dictionary.to_pylist()),
        )
    end
    return (well = codes("sample"), line = codes("cell_line_id"))
end

# index of every cell in shard order: well and cell-line codes (wells = the given names first, e.g. the pseudobulk
# table's, then any other)
function build_cell_index(raw_dir::AbstractString; wells::Vector{String} = String[], every::Int = 400)
    files = list_shards(raw_dir)
    wells = copy(wells)
    well_id = Dict(w => i for (i, w) in enumerate(wells))
    lines = String[]
    line_id = Dict{String,Int}()
    well = UInt16[]
    line = UInt8[]
    off = Int[0]
    t0 = time()
    for (s, file) in enumerate(files)
        meta = read_shard_meta(joinpath(shard_dir(raw_dir), file))
        # global code of each of the shard's wells and lines (new names are appended)
        well_codes = [get!(() -> (push!(wells, w); length(wells)), well_id, w) for w in meta.well[2]]
        line_codes = [get!(() -> (push!(lines, l); length(lines)), line_id, l) for l in meta.line[2]]
        append!(well, UInt16.(well_codes[meta.well[1]]))
        append!(line, UInt8.(line_codes[meta.line[1]]))
        push!(off, length(well))
        if s % every == 0
            @printf("  indexed %d / %d shards, %d cells, %.0f s\n", s, length(files), length(well), time() - t0)
            flush(stdout)
        end
    end
    return (shards = files, off = off, well = well, line = line, wells = wells, lines = lines)
end

# vocabulary token + 1 -> gene row (0 = not one of the protein-coding rows)
function token_rows(tokens::AbstractVector{<:Integer})
    rows = zeros(Int32, maximum(tokens) + 2)
    for (i, token) in enumerate(tokens)
        rows[token+1] = i
    end
    return rows
end

# work buffers of one cell
struct CellBuf
    g::Vector{Int32}      # gene rows
    x::Vector{Float32}    # values
    key::Vector{Float32}  # sort keys
    p::Vector{Int}        # order
end
CellBuf(num_genes::Int) = CellBuf(
    Vector{Int32}(undef, num_genes),
    Vector{Float32}(undef, num_genes),
    Vector{Float32}(undef, num_genes),
    Vector{Int}(undef, num_genes),
)

# detected protein-coding genes of cell i: rows buf.g, values buf.x = log1p(10000 count / coding total) (as the pseudobulks
# and the old cell_to_dense_flat!); returns their number and the coding total
function cell_values!(buf::CellBuf, shard::NamedTuple, i::Int, tokrow::Vector{Int32})
    n_detected = 0
    total = 0f0
    vocab_size = length(tokrow)
    @inbounds for j in shard.off[i]+1:shard.off[i+1]
        value = shard.expr[j]
        value > 0f0 || continue   # the first entry of a cell is a negative marker
        token = shard.genes[j]
        (0 <= token < vocab_size) || continue
        row = tokrow[token+1]
        row == 0 && continue
        n_detected += 1
        buf.g[n_detected] = row
        buf.x[n_detected] = value
        total += value
    end
    scale = 10000f0 / total
    @inbounds for k in 1:n_detected
        buf.x[k] = log1p(scale * buf.x[k])
    end
    return n_detected, total
end

# top-K tokens of the buffered cell into column j: by x / key (key = train medians, or ones for the raw rule), ties to the
# lower gene row; slots past the detected genes are padding (gene 1, value 0); returns the real token count (>= 1)
function topk_cell!(ids::Matrix{Int32}, x::Matrix{Float32}, j::Int, buf::CellBuf, n::Int, key::Vector{Float32})
    K = size(ids, 1)
    n_kept = min(K, n)
    rows = buf.g
    ratio = buf.key
    @inbounds for q in 1:n
        ratio[q] = buf.x[q] / key[rows[q]]
        buf.p[q] = q
    end
    perm = view(buf.p, 1:n)
    by_ratio = (a, c) -> @inbounds(ratio[a] > ratio[c] || (ratio[a] == ratio[c] && rows[a] < rows[c]))
    if n_kept != 0
        if n_kept < n
            partialsort!(perm, 1:n_kept; lt = by_ratio)
        else
            sort!(perm; lt = by_ratio)
        end
    end
    @inbounds for slot in 1:n_kept
        ids[slot, j] = rows[perm[slot]]
        x[slot, j] = buf.x[perm[slot]]
    end
    @inbounds for slot in n_kept+1:K
        ids[slot, j] = Int32(1)
        x[slot, j] = 0f0
    end
    return Int32(max(n_kept, 1))
end

# columns cols of the outputs from one read shard: panel values (X rows = panel_pos of each gene), top-K tokens, detected
# genes and coding UMIs; the cells are cells[j] - base within the shard (rows maps them to the rows read)
function fill_cells!(X, ids, x, len, ndet, umis, shard::NamedTuple, cols, cells, base::Int, tokrow::Vector{Int32},
                     panel_pos::Vector{Int32}, key::Vector{Float32}, buf::CellBuf; rows = nothing)
    K = size(ids, 1)
    n_panel = size(X, 1)
    for j in cols
        loc = Int(cells[j]) - base
        n_detected, total = cell_values!(buf, shard, isnothing(rows) ? loc : rows[loc], tokrow)
        ndet[j] = n_detected
        umis[j] = total
        if n_panel > 0
            @inbounds for q in 1:n_panel
                X[q, j] = 0f0
            end
            @inbounds for k in 1:n_detected
                q = panel_pos[buf.g[k]]
                q > 0 && (X[q, j] = buf.x[k])
            end
        end
        if K > 0
            len[j] = topk_cell!(ids, x, j, buf, n_detected, key)
        end
    end
end

# histogram of the nonzero values per gene (as the old compute_medians.jl) and the median read from it
const CELL_BINS = 2000
const CELL_BIN_W = 10f0 / CELL_BINS
function hist_medians(hist::Matrix{Int32}, n_nonzero::Vector{Int})
    medians = ones(Float32, length(n_nonzero))
    for g in eachindex(n_nonzero)
        n_nonzero[g] == 0 && continue
        half = n_nonzero[g] / 2
        n_below = 0
        for bin in 1:size(hist, 1)
            bin_count = hist[bin, g]
            if n_below + bin_count >= half
                # linear interpolation inside the bin that holds the middle value
                medians[g] = Float32((bin - 1 + (bin_count == 0 ? 0.0 : (half - n_below) / bin_count)) * CELL_BIN_W)
                break
            end
            n_below += bin_count
        end
    end
    return medians
end

# adds the cells of one shard to the accumulators acc: histograms and nonzero counts of all cells and of the train cells,
# sums of x and x^2 of the train cells; returns the number of train cells
function stats_shard!(acc::NamedTuple, shard::NamedTuple, wells::AbstractVector{UInt16}, train_well::AbstractVector{Bool},
                      tokrow::Vector{Int32}, buf::CellBuf)
    n_train = 0
    for i in 1:length(shard.off)-1
        n_detected, _ = cell_values!(buf, shard, i, tokrow)
        is_train = train_well[wells[i]]
        n_train += is_train
        @inbounds for k in 1:n_detected
            row = buf.g[k]
            value = buf.x[k]
            bin = clamp(ceil(Int, value / CELL_BIN_W), 1, CELL_BINS)
            acc.h_all[bin, row] += Int32(1)
            acc.nz_all[row] += 1
            is_train || continue
            acc.h_tr[bin, row] += Int32(1)
            acc.nz_tr[row] += 1
            acc.s1[row] += value
            acc.s2[row] += Float64(value)^2
        end
    end
    return n_train
end

# per-gene statistics of log1p CP10k over the cells of the given shards: train cells (mean, sd, variance, detection,
# nonzero median) and all cells (nonzero median, comparable to the old sc_gene_medians.jld2)
function cell_stats(raw_dir::AbstractString, cell_index::NamedTuple, tokrow::Vector{Int32}, num_genes::Int,
                    train_well::AbstractVector{Bool}, shards::AbstractVector{<:Integer}; every::Int = 10)
    acc = (
        h_all = zeros(Int32, CELL_BINS, num_genes),
        h_tr = zeros(Int32, CELL_BINS, num_genes),
        nz_all = zeros(Int, num_genes),
        nz_tr = zeros(Int, num_genes),
        s1 = zeros(Float64, num_genes),
        s2 = zeros(Float64, num_genes),
    )
    buf = CellBuf(num_genes)
    n_train = 0
    n_all = 0
    t0 = time()
    for (n_done, s) in enumerate(shards)
        shard = read_shard(joinpath(shard_dir(raw_dir), cell_index.shards[s]))
        n_cells = length(shard.off) - 1
        n_cells == cell_index.off[s+1] - cell_index.off[s] ||
            error("shard $(cell_index.shards[s]) has $n_cells cells, the index $(cell_index.off[s+1] - cell_index.off[s])")
        n_train += stats_shard!(acc, shard, view(cell_index.well, cell_index.off[s]+1:cell_index.off[s+1]), train_well, tokrow, buf)
        n_all += n_cells
        if n_done % every == 0
            @printf("  stats %d / %d shards, %d train cells of %d, %.0f s\n", n_done, length(shards), n_train, n_all, time() - t0)
            flush(stdout)
        end
    end
    # train mean and variance: (sum x^2 - n mu^2) / (n - 1)
    mu = acc.s1 ./ n_train
    variance = max.(acc.s2 .- n_train .* mu .^ 2, 0.0) ./ (n_train - 1)
    return (
        medians = hist_medians(acc.h_tr, acc.nz_tr),
        medians_all = hist_medians(acc.h_all, acc.nz_all),
        mean = Float32.(mu),
        sd = Float32.(sqrt.(variance)),
        var = variance,
        det = Float32.(acc.nz_tr ./ n_train),
        n_train = n_train,
        n_all = n_all,
    )
end

# hvg moments of the train cells of the given shards: per gene, raw-count sum / sum of squares and CP10k (linear) sum /
# sum of squares; returns the number of train cells
function hvg_moments_shard!(acc, shard::NamedTuple, wells::AbstractVector{UInt16}, train_well::AbstractVector{Bool},
                            tokrow::Vector{Int32}, buf::CellBuf)
    vocab_size = length(tokrow)
    n_train = 0
    for i in 1:length(shard.off)-1
        train_well[wells[i]] || continue
        n_detected = 0
        total = 0f0
        @inbounds for j in shard.off[i]+1:shard.off[i+1]
            value = shard.expr[j]
            value > 0f0 || continue
            token = shard.genes[j]
            (0 <= token < vocab_size) || continue
            row = tokrow[token+1]
            row == 0 && continue
            n_detected += 1
            buf.g[n_detected] = row
            buf.x[n_detected] = value
            total += value
        end
        n_train += 1
        total > 0 || continue
        @inbounds for k in 1:n_detected
            gene_row = buf.g[k]
            raw_count = Float64(buf.x[k])
            cp10k = 10000.0 * raw_count / total
            acc.c1[gene_row] += raw_count
            acc.c2[gene_row] += raw_count * raw_count
            acc.e1[gene_row] += cp10k
            acc.e2[gene_row] += cp10k * cp10k
        end
    end
    return n_train
end

# seurat_v3 second pass: per gene, sum / sum of squares of the counts clipped at mean + sd_fit * sqrt(n) (nonzero counts only)
function v3_shard!(acc, shard::NamedTuple, wells::AbstractVector{UInt16}, train_well::AbstractVector{Bool},
                   tokrow::Vector{Int32}, clip::Vector{Float64})
    vocab_size = length(tokrow)
    for i in 1:length(shard.off)-1
        train_well[wells[i]] || continue
        @inbounds for j in shard.off[i]+1:shard.off[i+1]
            value = shard.expr[j]
            value > 0f0 || continue
            token = shard.genes[j]
            (0 <= token < vocab_size) || continue
            row = tokrow[token+1]
            row == 0 && continue
            clipped = min(Float64(value), clip[row])
            acc.x1[row] += clipped
            acc.x2[row] += clipped * clipped
        end
    end
end

# hvg panels of the train cells, as scanpy highly_variable_genes: seurat (normalised dispersion of CP10k in 20 mean bins;
# the rule of the pseudobulk hvg panel, without its detection filter, which no gene passes on cells) and seurat_v3 (raw
# counts: variance of counts standardised by a loess fit of log variance on log mean, clipped at sqrt(n))
function cell_hvg(raw_dir::AbstractString, cell_index::NamedTuple, tokrow::Vector{Int32}, num_genes::Int,
                  train_well::AbstractVector{Bool}, shards::AbstractVector{<:Integer}, n_hvg::Int)
    acc = (c1 = zeros(num_genes), c2 = zeros(num_genes), e1 = zeros(num_genes), e2 = zeros(num_genes))
    buf = CellBuf(num_genes)
    n = 0
    t0 = time()
    # shard s and the well codes of its cells
    function shard_wells(s)
        shard = read_shard(joinpath(shard_dir(raw_dir), cell_index.shards[s]))
        return (shard, view(cell_index.well, cell_index.off[s]+1:cell_index.off[s+1]))
    end
    for s in shards
        shard, wells = shard_wells(s)
        n += hvg_moments_shard!(acc, shard, wells, train_well, tokrow, buf)
    end
    # seurat: CP10k mean and variance
    cp10k_mean = acc.e1 ./ n
    cp10k_var = max.((acc.e2 .- n .* cp10k_mean .^ 2) ./ (n - 1), 0.0)
    seurat = top_genes(seurat_dispersion(cp10k_mean, cp10k_var), n_hvg)
    # seurat_v3: count mean and variance, the loess sd fit and the clip level mean + sd_fit * sqrt(n)
    count_mean = acc.c1 ./ n
    count_var = max.((acc.c2 .- n .* count_mean .^ 2) ./ (n - 1), 0.0)
    varying = findall(>(0), count_var)
    sd_fit = zeros(num_genes)
    sd_fit[varying] = sqrt.(10 .^ loess_fit(log10.(count_mean[varying]), log10.(count_var[varying]); span = 0.3))
    clip = count_mean .+ sd_fit .* sqrt(n)
    clipped = (x1 = zeros(num_genes), x2 = zeros(num_genes))
    for s in shards
        shard, wells = shard_wells(s)
        v3_shard!(clipped, shard, wells, train_well, tokrow, clip)
    end
    # standardised variance: sum over all n cells of (clipped count - mean)^2 (zeros included) / ((n - 1) sd_fit^2)
    norm_var = fill(-Inf, num_genes)
    norm_var[varying] = (n .* count_mean[varying] .^ 2 .+ clipped.x2[varying] .- 2 .* count_mean[varying] .* clipped.x1[varying]) ./
                        ((n - 1) .* sd_fit[varying] .^ 2)
    v3 = top_genes(norm_var, n_hvg)
    @printf("  hvg on %d train cells of %d shards: two passes in %.0f s\n", n, length(shards), time() - t0)
    return (seurat = seurat, seurat_v3 = v3, n = n)
end

# per well of the index: split side (1..5 = SPLIT_SIDES, 0 = a well outside the pseudobulk table) and the well's plate,
# drug, dose, group, moa, position, block
function well_table(meta::NamedTuple, splits::NamedTuple, wells::Vector{String})
    n_samples = length(meta.well)
    sample_side = zeros(UInt8, n_samples)
    for (k, side) in enumerate(SPLIT_SIDES)
        sample_side[getfield(splits, side)] .= k
    end
    # first pseudobulk row of each well
    first_row = Dict{String,Int}()
    for i in n_samples:-1:1
        first_row[meta.well[i]] = i
    end
    # a per-sample column as a per-well column (fallback for wells outside the table)
    per_well(column, fallback) = [haskey(first_row, w) ? column[first_row[w]] : fallback for w in wells]
    return per_well(sample_side, UInt8(0)), (
        plate = per_well(meta.plate, ""),
        drug = per_well(meta.drug, ""),
        dose = per_well(meta.dose, ""),
        group = per_well(meta.group, ""),
        moa = per_well(meta.moa, ""),
        pos = per_well(meta.pos, -1),
        block = per_well(meta.block, -1),
    )
end

# everything needed to read cells: the index, the pseudobulk table's split and well annotations, the train-cell gene
# statistics and panels, the class lists
struct CellSource
    raw_dir::String
    shards::Vector{String}
    off::Vector{Int}                       # cells of shard s = off[s]+1 : off[s+1] (global cell ids)
    well::Vector{UInt16}                   # per cell: code into wells
    line::Vector{UInt8}                    # per cell: code into lines
    wells::Vector{String}
    lines::Vector{String}
    side::Vector{UInt8}                    # per well: split side
    wmeta::NamedTuple                      # per well: plate, drug, dose, group, moa, pos, block
    plates::Vector{String}
    shard_plate::Vector{Int}               # per shard: the plate (code into plates) of most of its cells
    tokrow::Vector{Int32}
    genes::NamedTuple                      # symbol, ensembl, token of the 19020 gene rows (the pseudobulk rows)
    medians::Vector{Float32}               # all genes, train cells of the statistics shards
    gene_mean::Vector{Float32}
    gene_sd::Vector{Float32}
    panels::NamedTuple
    classes::Dict{String,Vector{String}}   # level => class names (pseudobulk classes first, in the pseudobulk order)
    in_pb::BitMatrix                       # wells x lines: the (well, cell line) pairs that are a pseudobulk of the table
    path::String
end

const CELL_SOURCES = Dict{Tuple{String,String,String},CellSource}()

# cell source of a config: sc_path (scripts/prepare_cells.jl), raw_dir (the shards) and data_path (the pseudobulk file:
# split, well annotations, classes); cached per process
function cell_source(cfg::AbstractDict)
    path = String(get(cfg, "sc_path", default_sc_path()))
    raw = String(cfg["raw_dir"])
    pb_path = String(cfg["data_path"])
    haskey(CELL_SOURCES, (path, raw, pb_path)) && return CELL_SOURCES[(path, raw, pb_path)]
    isfile(path) || error("no cell index $path: build it with scripts/prepare_cells.jl")
    isdir(shard_dir(raw)) || error("no shard directory $(shard_dir(raw)) (cfg raw_dir)")
    meta, splits, genes = jldopen(pb_path, "r") do file
        (file["meta"], file["split"], file["genes"])
    end
    file = load(path)
    file["tokens"] == genes.token || error("$path and $pb_path have different gene rows")
    file["shards"] == list_shards(raw) ||
        error("$path indexes other shard files than $(shard_dir(raw)) holds: rebuild it with scripts/prepare_cells.jl")
    side, well_meta = well_table(meta, splits, file["wells"])
    side == file["well_side"] ||
        error("$path was built with another split than $pb_path has: rebuild it with scripts/prepare_cells.jl")
    # plate of each well (0 = none), then the plate of most of the cells of each shard
    plates = sort(unique(filter(!isempty, well_meta.plate)))
    plate_id = Dict(p => i for (i, p) in enumerate(plates))
    well_plate = [get(plate_id, p, 0) for p in well_meta.plate]
    off = file["off"]
    well = file["well"]
    plate_count = zeros(Int, length(plates))
    shard_plate = zeros(Int, length(off) - 1)
    for s in eachindex(shard_plate)
        fill!(plate_count, 0)
        @inbounds for c in off[s]+1:off[s+1]
            p = well_plate[well[c]]
            p > 0 && (plate_count[p] += 1)
        end
        shard_plate[s] = argmax(plate_count)
    end
    lines = file["lines"]
    lvl1_classes = class_names(meta, splits, "lvl1")
    # lvl1: the pseudobulk classes, then the cell lines only the cells have
    classes = Dict(
        "lvl1" => vcat(lvl1_classes, sort(setdiff(lines, lvl1_classes))),
        "lvl2" => class_names(meta, splits, "lvl2"),
    )
    sd = copy(file["gene_sd"])
    sd[sd .== 0] .= 1f0
    well_id = Dict(w => i for (i, w) in enumerate(file["wells"]))
    line_id = Dict(l => i for (i, l) in enumerate(lines))
    in_pb = falses(length(well_id), length(line_id))
    for (w, l) in zip(meta.well, meta.cell_line)
        haskey(well_id, w) && haskey(line_id, l) && (in_pb[well_id[w], line_id[l]] = true)
    end
    src = CellSource(
        raw, file["shards"], off, well, file["line"], file["wells"], lines, side, well_meta, plates, shard_plate,
        token_rows(genes.token), genes, file["medians"], file["gene_mean"], sd, file["panels"], classes, in_pb, path,
    )
    @printf("cells: %d in %d shards (%s) | train %d val %d test %d ood %d reloc %d wells | classes lvl1 %d lvl2 %d\n",
            length(well), length(src.shards), shard_dir(raw), (count(==(UInt8(k)), side) for k in 1:5)...,
            length(classes["lvl1"]), length(classes["lvl2"]))
    flush(stdout)
    return CELL_SOURCES[(path, raw, pb_path)] = src
end

# log1p CP10k of the given cells (global ids, any order, repeats allowed): the panel rows (P x n; none without a panel)
# and the top-K tokens (rule median: by x / train median, raw: by x), padded past the detected genes
function read_cells(src::CellSource, cells::AbstractVector{<:Integer}; panel::Union{Nothing,AbstractVector{<:Integer}} = nothing,
                    K::Int = 0, rule::AbstractString = "median")
    n = length(cells)
    num_genes = length(src.medians)
    check_topk_rule(rule)
    X = Matrix{Float32}(undef, isnothing(panel) ? 0 : length(panel), n)
    ids = Matrix{Int32}(undef, K, n)
    x = Matrix{Float32}(undef, K, n)
    len = zeros(Int32, n)
    ndet = zeros(Int32, n)
    umis = zeros(Float32, n)
    # row of each gene in X (0 = not in the panel)
    panel_pos = zeros(Int32, num_genes)
    isnothing(panel) || (panel_pos[panel] .= 1:length(panel))
    key = rule == "median" ? src.medians : ones(Float32, num_genes)
    # cells in id order, one shard at a time: positions from:to of perm are the wanted cells of shard s
    perm = sortperm(cells)
    buf = CellBuf(num_genes)
    from = 1
    while from <= n
        s = searchsortedlast(src.off, cells[perm[from]] - 1)
        shard_end = src.off[s+1]
        to = from
        while to < n && cells[perm[to+1]] <= shard_end
            to += 1
        end
        locs = unique(Int.(cells[view(perm, from:to)]) .- src.off[s])
        shard, rows = read_shard_cells(joinpath(shard_dir(src.raw_dir), src.shards[s]), locs, shard_end - src.off[s])
        fill_cells!(X, ids, x, len, ndet, umis, shard, view(perm, from:to), cells, src.off[s], src.tokrow, panel_pos, key, buf; rows)
        from = to + 1
    end
    try
        PyCall.pyimport("pyarrow").default_memory_pool().release_unused()
    catch
    end
    return (X = X, ids = ids, x = x, len = len, ndet = ndet, umis = umis)
end

# the fixed cell sample of a config: per plate, seeded shards are taken until every train / val / test / reloc well of the
# plate has cells (at least sc_shards of them); from their cells, up to sc_train_cells / sc_val_cells / sc_test_cells /
# sc_reloc_cells per split side, shared equally among the side's wells, in random order (ood wells: none);
# sc_test_per_pb > 0 (default 50) replaces the test side: every test pseudobulk with sc_test_per_pb of its cells (all its
# cells if fewer), from every shard
function sample_cells(src::CellSource, cfg::AbstractDict)
    rng = MersenneTwister(Int(get(cfg, "sc_sample_seed", 42)))
    per_plate = Int(cfg["sc_shards"])
    picks = Int[]
    shard_wells(s) = Set(view(src.well, src.off[s]+1:src.off[s+1]))
    for p in eachindex(src.plates)
        plate_shards = shuffle(rng, findall(==(p), src.shard_plate))
        plate_wells = map(shard_wells, plate_shards)
        # train / val / test / reloc wells of the plate without cells yet
        need = Set(w for v in plate_wells for w in v if src.side[w] in (1, 2, 3, 5))
        for (q, s) in enumerate(plate_shards)
            q > per_plate && isempty(need) && break
            (q <= per_plate || !isdisjoint(plate_wells[q], need)) || continue
            push!(picks, s)
            setdiff!(need, plate_wells[q])
        end
    end
    # cells of the picked shards by split side and well
    by_side = [Dict{UInt16,Vector{Int}}() for _ in 1:5]
    for s in sort(picks), c in src.off[s]+1:src.off[s+1]
        w = src.well[c]
        k = src.side[w]
        k > 0 && push!(get!(by_side[k], w, Int[]), c)
    end
    cap = (Int(cfg["sc_train_cells"]), Int(cfg["sc_val_cells"]), Int(cfg["sc_test_cells"]), 0, Int(cfg["sc_reloc_cells"]))
    # per side: q cells of each well, then up to the cap of the side
    selected = Vector{Int}[]
    for (side_wells, side_cap) in zip(by_side, cap)
        q = isempty(side_wells) ? 0 : cld(side_cap, length(side_wells))
        v = Int[]
        for w in sort(collect(keys(side_wells)))
            append!(v, shuffle(rng, side_wells[w])[1:min(q, length(side_wells[w]))])
        end
        push!(selected, shuffle(rng, v)[1:min(side_cap, length(v))])
    end
    n_per_pb = Int(get(cfg, "sc_test_per_pb", 50))
    if n_per_pb > 0
        selected[3] = test_per_pb(src, n_per_pb, MersenneTwister(Int(get(cfg, "sc_sample_seed", 42)) + 7))
        @printf("test sample: %d cells, %d of each test pseudobulk (all of them if fewer)\n", length(selected[3]), n_per_pb)
    end
    cells = reduce(vcat, selected)
    ends = cumsum(length.(selected))
    side_range(k) = collect(ends[k]-length(selected[k])+1:ends[k])   # positions of side k in cells
    @printf("cell sample: %d shards | wells with cells: train %d val %d test %d reloc %d\n", length(picks),
            (length(by_side[k]) for k in (1, 2, 3, 5))...)
    return cells, (train = side_range(1), val = side_range(2), test = side_range(3), ood = side_range(4), reloc = side_range(5))
end

# n cells of every test pseudobulk (a (well, cell line) of a test well that is a pseudobulk of the table), all of them if
# fewer; random order
function test_per_pb(src::CellSource, n::Int, rng::AbstractRNG)
    n_lines = length(src.lines)
    pb_key(c) = (Int(src.well[c]) - 1) * n_lines + Int(src.line[c])   # one key per (well, cell line)
    pb_keys = Int[]
    pb_cells = Int[]
    @inbounds for c in eachindex(src.well)
        w = src.well[c]
        (src.side[w] == 3 && src.in_pb[w, src.line[c]]) || continue
        push!(pb_keys, pb_key(c))
        push!(pb_cells, c)
    end
    perm = sortperm(pb_keys)
    pb_keys = pb_keys[perm]
    pb_cells = pb_cells[perm]
    out = Int[]
    i = 1
    # each run i:j of equal keys is one pseudobulk
    while i <= length(pb_keys)
        j = i
        while j < length(pb_keys) && pb_keys[j+1] == pb_keys[i]
            j += 1
        end
        pb = view(pb_cells, i:j)
        append!(out, length(pb) <= n ? pb : pb[randperm(rng, length(pb))[1:n]])
        i = j + 1
    end
    return shuffle(rng, out)
end

# cells as TahoeData columns: panel values, top-k tokens (with their real lengths) and per-cell meta (the well's
# annotations, the global cell id, detected genes, coding UMIs)
function materialize(src::CellSource, cells::Vector{Int}, splits::NamedTuple, panel::AbstractString, rule::AbstractString, K::Int)
    haskey(src.panels, Symbol(panel)) ||
        error("panel must be one of $(join(keys(src.panels), ", ")) for dataset = sc, got $panel")
    rows = src.panels[Symbol(panel)]
    t0 = time()
    loaded = read_cells(src, cells; panel = rows, K, rule)
    well_code = src.well[cells]
    well_meta = src.wmeta
    meta = (
        cell_line = src.lines[src.line[cells]],
        well = src.wells[well_code],
        plate = well_meta.plate[well_code],
        drug = well_meta.drug[well_code],
        dose = well_meta.dose[well_code],
        group = well_meta.group[well_code],
        moa = well_meta.moa[well_code],
        pos = well_meta.pos[well_code],
        block = well_meta.block[well_code],
        cell = cells,
        in_pb = Bool[src.in_pb[src.well[c], src.line[c]] for c in cells],
        n_det = loaded.ndet,
        umis = loaded.umis,
    )
    full = (symbol = src.genes.symbol, medians = src.medians, gene_mean = src.gene_mean, gene_sd = src.gene_sd)
    @printf("cell sample: train %d val %d test %d reloc %d cells | panel %s, top-%d (%s) | \
             detected genes median %d, cells under %d: %.1f %% | %.0f s\n",
            length(splits.train), length(splits.val), length(splits.test), length(splits.reloc), panel, K, rule,
            median(loaded.ndet), K, 100 * mean(loaded.ndet .< K), time() - t0)
    flush(stdout)
    return TahoeData(
        loaded.X, meta, map(v -> v[rows], src.genes), src.medians[rows], src.gene_mean[rows], src.gene_sd[rows],
        splits, rows, rows, String(panel), src.panels, full,
        (ids = loaded.ids, x = loaded.x, rule = String(rule), len = loaded.len),
        src.path, src,
    )
end

# data of a single-cell config: the cell sample with its panel and top-k tokens (given data reused when its panel,
# topk_rule and top_k fit, else its cells are read again)
function cell_data(cfg::AbstractDict, data = nothing; genes::AbstractString = "panel", topk::Bool = true)
    genes == "all" && error("genes = all is not built for dataset = sc (use panel or topk)")
    panel = String(get(cfg, "panel", "hvg"))
    rule = topk_rule(cfg)
    K = Int(get(cfg, "top_k", 1024))
    if !isnothing(data)
        is_sc(data) || error("config dataset = sc but the data given holds pseudobulks")
        if data.panel_name == panel && loaded_topk_rule(data) == rule && size(data.topk.ids, 1) >= K
            return data
        end
        return materialize(data.cells, data.meta.cell, data.split, panel, rule, K)
    end
    src = cell_source(cfg)
    cells, splits = sample_cells(src, cfg)
    return materialize(src, cells, splits, panel, rule, K)
end

# pseudobulk of each column: an id per (well, cell line) among cols, 0 for cells whose (well, cell line) is no pseudobulk
# of the table
function pb_groups(tahoe::TahoeData, cols::AbstractVector{<:Integer})
    group_id = Dict{Tuple{String,String},Int}()
    return [
        tahoe.meta.in_pb[i] ? get!(group_id, (tahoe.meta.well[i], tahoe.meta.cell_line[i]), length(group_id) + 1) : 0
        for i in cols
    ]
end

# training batches drawn from every train cell: pools of sc_pool_shards shards per plate, sc_pool_cells cells per pool
# (uniform, or class-balanced: uniform class of the pool, then a uniform cell of it); sc_prefetch = n > 0 reads the next n
# pools in n worker processes while the current one trains (same pools, same order as n = 0)
mutable struct CellStream
    src::CellSource
    panel::Union{Nothing,Vector{Int}}
    K::Int
    rule::String
    shuf::Bool
    cls::Union{Nothing,Vector{Int32}}      # class of a well (lvl2) or a cell line (lvl1), 0 = none; nothing = unlabelled (pretraining)
    by_line::Bool
    balanced::Bool
    rng::MersenneTwister
    order::Vector{Vector{Int}}             # per plate: its shards, shuffled
    at::Vector{Int}
    per_plate::Int
    pool_cells::Int
    X::Any                                 # raw input of the current pool
    y::Vector{Int}
    cells::Vector{Int}                     # its cells (global ids)
    pos::Int
    pools::Int
    load_s::Float64                        # time training waited for pools
    ahead::Vector{Any}                     # prefetch queue: (worker, future, cells, labels, train cells, shards)
end

# stream of a single-cell config (nothing for pseudobulks or sc_stream = false: training then uses the in-memory train
# cells); level = nothing for unlabelled batches
function cell_stream(tahoe::TahoeData, cfg::AbstractDict; level::Union{Nothing,AbstractString} = nothing, seed::Integer = 1,
                     tokens::AbstractString = token_set(cfg), balanced::Bool = false)
    (is_sc(tahoe) && get(cfg, "sc_stream", true) == true) || return nothing
    src = tahoe.cells
    cls = nothing
    if !isnothing(level)
        class_id = Dict(n => Int32(i) for (i, n) in enumerate(src.classes[level]))
        cls = if level == "lvl1"
            Int32[get(class_id, l, Int32(0)) for l in src.lines]
        else
            Int32[get(class_id, drug, Int32(0)) for drug in src.wmeta.drug]
        end
    end
    rng = MersenneTwister(seed)
    order = [shuffle(rng, findall(==(p), src.shard_plate)) for p in eachindex(src.plates)]
    feed = CellStream(
        src,
        tokens == "topk" ? nothing : tahoe.panel,              # panel
        tokens == "topk" ? Int(get(cfg, "top_k", 1024)) : 0,   # K
        topk_rule(cfg),                                        # rule
        get(cfg, "rank_shuffle", false) == true,               # shuf
        cls,
        level == "lvl1",                                       # by_line
        balanced,
        rng,
        order,
        ones(Int, length(order)),                              # at
        Int(cfg["sc_pool_shards"]),                            # per_plate
        Int(cfg["sc_pool_cells"]),                             # pool_cells
        nothing, Int[], Int[], 1, 0, 0.0, Any[],               # X, y, cells, pos, pools, load_s, ahead
    )
    # the first pools start reading now
    for worker in prefetch_workers(src, Int(get(cfg, "sc_prefetch", 0)))
        dispatch_pool!(feed, worker)
    end
    return feed
end

# cells and labels of the next pool (advances the stream's shard order and rng only)
function plan_pool!(feed::CellStream)
    src = feed.src
    candidates = Int[]
    pool_labels = Int32[]
    n_shards = 0
    for p in eachindex(feed.order), _ in 1:min(feed.per_plate, length(feed.order[p]))
        # a plate whose shards were all used starts over in a new order
        if feed.at[p] > length(feed.order[p])
            shuffle!(feed.rng, feed.order[p])
            feed.at[p] = 1
        end
        s = feed.order[p][feed.at[p]]
        feed.at[p] += 1
        n_shards += 1
        for c in src.off[s]+1:src.off[s+1]
            w = src.well[c]
            src.side[w] == 1 || continue
            if isnothing(feed.cls)
                push!(candidates, c)
            else
                label = feed.by_line ? feed.cls[src.line[c]] : feed.cls[w]
                if label > 0
                    push!(candidates, c)
                    push!(pool_labels, label)
                end
            end
        end
    end
    isempty(candidates) && error("cell stream: no training cells in a pool of $n_shards shards")
    if feed.balanced
        by_class = Dict{Int32,Vector{Int}}()
        for (i, label) in enumerate(pool_labels)
            push!(get!(by_class, label, Int[]), i)
        end
        pool_classes = sort(collect(keys(by_class)))
        pick = [rand(feed.rng, by_class[rand(feed.rng, pool_classes)]) for _ in 1:feed.pool_cells]
    else
        pick = randperm(feed.rng, length(candidates))[1:min(feed.pool_cells, length(candidates))]
    end
    return candidates[pick], (isnothing(feed.cls) ? Int[] : Int.(pool_labels[pick])), length(candidates), n_shards
end

# raw input of a pool (panel matrix or top-k tokens)
function load_pool(src::CellSource, cells::Vector{Int}, panel, K::Int, rule::String, rank_shuffle::Bool)
    loaded = read_cells(src, cells; panel, K, rule)
    if K > 0 && rank_shuffle
        shuffle_tokens!(loaded.ids, loaded.x, loaded.len, cells)
    end
    return K > 0 ? TopkInput(loaded.ids, loaded.x, loaded.len) : loaded.X
end

# prefetch workers: processes kept for the session (no GPU), each holding a copy of the cell source
const PREFETCH_PIDS = Int[]
const WORKER_SRC = Ref{Any}(nothing)

function worker_source!(src)
    WORKER_SRC[] = src
    GC.gc()
    return nothing
end

worker_pool(cells, panel, K, rule, rank_shuffle) = load_pool(WORKER_SRC[], cells, panel, K, rule, rank_shuffle)

function prefetch_workers(src::CellSource, n::Int)
    n <= 0 && return Int[]
    while length(PREFETCH_PIDS) < n
        worker = Distributed.addprocs(1; exeflags = ["--threads=1,0", "--project=$(Base.active_project())"],
                                      env = ["CUDA_VISIBLE_DEVICES" => ""])
        Distributed.remotecall_eval(Main, worker, :(using TahoeFM))
        append!(PREFETCH_PIDS, worker)
    end
    pids = PREFETCH_PIDS[1:n]
    @sync for worker in pids
        @async Distributed.remotecall_fetch(worker_source!, worker, src)
    end
    return pids
end

# plans the next pool and starts reading it on the given worker
function dispatch_pool!(feed::CellStream, worker::Int)
    cells, y, n_train, n_shards = plan_pool!(feed)
    push!(feed.ahead, (
        worker,
        Distributed.remotecall(worker_pool, worker, cells, feed.panel, feed.K, feed.rule, feed.shuf),
        cells, y, n_train, n_shards,
    ))
end

# next pool of the stream: read here, or taken from the prefetch queue
function next_pool!(feed::CellStream)
    t0 = time()
    # free the last pool and the shard buffers before reading the next (peak RSS reached 64 GB without)
    feed.X = nothing
    GC.gc()
    if isempty(feed.ahead)
        cells, y, n_train, n_shards = plan_pool!(feed)
        X = load_pool(feed.src, cells, feed.panel, feed.K, feed.rule, feed.shuf)
    else
        worker, future, cells, y, n_train, n_shards = popfirst!(feed.ahead)
        X = fetch(future)
        X isa Distributed.RemoteException && throw(X)
        dispatch_pool!(feed, worker)   # the worker reads the pool after the queued ones while this one trains
    end
    feed.X = X
    feed.y = y
    feed.cells = cells
    feed.pos = 1
    feed.pools += 1
    feed.load_s += time() - t0
    if feed.pools == 1 || feed.pools % 10 == 0
        @printf("cell stream pool %d: %d cells of %d train cells in %d shards%s, %.0f s (%.0f s waited in all%s)\n",
                feed.pools, length(cells), n_train, n_shards,
                isnothing(feed.cls) ? "" : ", $(length(unique(feed.y))) classes", time() - t0, feed.load_s,
                isempty(feed.ahead) ? "" : ", $(length(feed.ahead)) read ahead")
        flush(stdout)
    end
    return feed
end

# next batch_size cells of the stream: raw input (panel matrix or top-k tokens) and class ids (empty when unlabelled)
function next_batch!(feed::CellStream, batch_size::Int)
    if isnothing(feed.X) || feed.pos + batch_size - 1 > size(feed.X, 2)
        next_pool!(feed)
    end
    size(feed.X, 2) >= batch_size ||
        error("cell stream: a pool of $(size(feed.X, 2)) cells is smaller than the batch ($batch_size)")
    cols = feed.pos:feed.pos+batch_size-1
    feed.pos += batch_size
    return feed.X[:, cols], (isempty(feed.y) ? feed.y : feed.y[cols])
end

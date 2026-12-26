# builds data/lvl3_cells_<index>.jld2 for the single-cell lvl3 arm: the reference line's cells of every reference column of a lvl3 index, as top-k tokens (16-bit); genes=panel: the hvg panel values of the cells in that file
using Pkg; Pkg.activate(joinpath(dirname(@__DIR__), "env", Sys.ARCH == :aarch64 ? "aarch64" : "x86_64"); io=devnull)
using TahoeFM, JLD2, Random, Printf, Statistics
const M = TahoeFM

cfg = M.cli_config(ARGS)
index_path = cfg["lvl3_path"]
cap = Int(get(cfg, "cap", 2000))
K = Int(cfg["top_k"])
chunk_size = Int(get(cfg, "chunk", 200_000))
seed = Int(get(cfg, "seed", 42))
index = load(index_path)
out_path = get(cfg, "out", M.default_lvl3_cells_path(index["ref"], index["source"]))
meta = jldopen(f -> f["meta"], cfg["data_path"], "r")
length(meta.well) == index["n_pb"] || error("lvl3 index $index_path was built on another pseudobulk table than $(cfg["data_path"])")
cell_src = M.cell_source(cfg)
t_start = time()

# hvg panel (log1p CP10k, 32-bit) of exactly the cells of the top-k file
if get(cfg, "genes", "topk") == "panel"
    tokens = jldopen(M.default_lvl3_cells_path(index["ref"], index["source"]), "r") do f
        (cells = f["cell"], cols = f["cols"], ptr = f["ptr"], test_cols = f["test_cols"], index = f["index"], n_pb = f["n_pb"])
    end
    tokens.n_pb == index["n_pb"] || error("the top-k cell file was built on another pseudobulk table")
    panel_out = get(cfg, "out", M.default_lvl3_cells_path(index["ref"], index["source"]; genes = "panel"))
    panel = cell_src.panels.hvg
    X = Matrix{Float32}(undef, length(panel), length(tokens.cells))
    read_order = sortperm(tokens.cells)
    for (chunk_idx, positions) in enumerate(Iterators.partition(read_order, chunk_size))
        X[:, positions] = M.read_cells(cell_src, tokens.cells[positions]; panel).X
        @printf("  chunk %d / %d read | %.0f s\n", chunk_idx, cld(length(read_order), chunk_size), time() - t_start)
        flush(stdout)
    end
    jldsave(panel_out; tokens.index, ref = index["ref"], tokens.n_pb, tokens.cols, tokens.ptr, cell = tokens.cells, tokens.test_cols,
            panel, X, medians = cell_src.medians[panel])
    @printf("wrote %s | %d cells x %d hvg genes | %.0f s\n", panel_out, size(X, 2), size(X, 1), time() - t_start)
    exit()
end
ref_line = findfirst(==(index["ref"]), cell_src.lines)
well_id = Dict(w => UInt16(i) for (i, w) in enumerate(cell_src.wells))
cols = sort(unique(reduce(vcat, index["well_src"])))

# test: the first n_cols columns
if haskey(cfg, "n_cols")
    cols = cols[1:cfg["n_cols"]]
end

# test drugs keep every cell (scored on all of them); other columns up to cap random cells (cap 0 = all)
test_set = Set(c for w in eachindex(index["wells"]) if all(==(Int8(3)), index["split"][index["well_drug"][w], :])
               for c in index["well_src"][w])

# reference-line cells of each column's well
cells_by_well = Dict(well_id[meta.well[c]] => Int[] for c in cols)
@inbounds for c in eachindex(cell_src.well)
    w = cell_src.well[c]
    if cell_src.line[c] == ref_line && haskey(cells_by_well, w)
        push!(cells_by_well[w], c)
    end
end

rng = MersenneTwister(seed)
col_cells = [begin
                 shuffled = shuffle(rng, cells_by_well[well_id[meta.well[c]]])
                 c in test_set || cap <= 0 ? shuffled : shuffled[1:min(cap, length(shuffled))]
             end for c in cols]
any(isempty, col_cells) && error("$(count(isempty, col_cells)) reference columns have no cell in the shards")
cells = reduce(vcat, col_cells)
n_cells = length(cells)
ptr = cumsum([1; length.(col_cells)])
@printf("%s: %d reference columns (%d of test drugs, every cell; others up to %d) | %d cells | top-%d | %.0f s\n",
        basename(index_path), length(cols), length(test_set), cap, n_cells, K, time() - t_start)
flush(stdout)

ids = Matrix{Int16}(undef, K, n_cells)
x = Matrix{Float16}(undef, K, n_cells)
len = Vector{Int16}(undef, n_cells)
ndet = Vector{Int32}(undef, n_cells)

length(cell_src.medians) <= typemax(Int16) || error("gene rows do not fit Int16")
# read in shard order, chunk by chunk
read_order = sortperm(cells)
for (chunk_idx, positions) in enumerate(Iterators.partition(read_order, chunk_size))
    chunk_data = M.read_cells(cell_src, cells[positions]; K, rule = "median")
    ids[:, positions] = Int16.(chunk_data.ids)
    x[:, positions] = Float16.(chunk_data.x)
    len[positions] = Int16.(chunk_data.len)
    ndet[positions] = chunk_data.ndet
    @printf("  chunk %d / %d read | %.0f s\n", chunk_idx, cld(n_cells, chunk_size), time() - t_start)
    flush(stdout)
end

jldsave(out_path; index = basename(index_path), ref = index["ref"], n_pb = index["n_pb"], cols, ptr, cell = cells,
        test_cols = sort(collect(test_set)), cap, K, rule = "median", seed,
        ids, x, len, ndet, medians = cell_src.medians, gene_mean = cell_src.gene_mean, gene_sd = cell_src.gene_sd)
@printf("wrote %s | detected genes median %d, cells under %d: %.1f %% | %.0f s\n",
        out_path, median(ndet), K, 100 * mean(ndet .< K), time() - t_start)

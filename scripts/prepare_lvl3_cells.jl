# builds data/lvl3_cells_<index>.jld2 for the single-cell lvl3 arm: the reference line's cells of every reference column of a lvl3 index, as top-k tokens (16-bit)
using Pkg; Pkg.activate(joinpath(dirname(@__DIR__), "env", Sys.ARCH == :aarch64 ? "aarch64" : "x86_64"); io=devnull)
using TahoeFM, JLD2, Random, Printf, Statistics
const M = TahoeFM

cfg = M.cli_config(ARGS)
path = cfg["lvl3_path"]; cap = Int(get(cfg, "cap", 2000)); K = Int(cfg["top_k"]); chunk = Int(get(cfg, "chunk", 200_000)); seed = Int(get(cfg, "seed", 42))
ix = load(path); out = get(cfg, "out", M.default_lvl3_cells_path(ix["ref"], ix["source"])); meta = jldopen(f -> f["meta"], cfg["data_path"], "r")
length(meta.well) == ix["n_pb"] || error("lvl3 index $path was built on another pseudobulk table than $(cfg["data_path"])")
src = M.cell_source(cfg); t0 = time()
li = findfirst(==(ix["ref"]), src.lines); wid = Dict(w => UInt16(i) for (i, w) in enumerate(src.wells))
cols = sort(unique(reduce(vcat, ix["well_src"])))
haskey(cfg, "n_cols") && (cols = cols[1:cfg["n_cols"]])   # smoke test: the first n_cols columns
# test drugs keep every cell (scored on all of them); other columns up to cap random cells (cap 0 = all)
test = Set(c for w in eachindex(ix["wells"]) if all(==(Int8(3)), ix["split"][ix["well_drug"][w], :]) for c in ix["well_src"][w])
byw = Dict(wid[meta.well[c]] => Int[] for c in cols)
@inbounds for c in eachindex(src.well); w = src.well[c]; (src.line[c] == li && haskey(byw, w)) && push!(byw[w], c); end
rng = MersenneTwister(seed)
sel = [(v = shuffle(rng, byw[wid[meta.well[c]]]); c in test || cap <= 0 ? v : v[1:min(cap, length(v))]) for c in cols]
any(isempty, sel) && error("$(count(isempty, sel)) reference columns have no cell in the shards")
cells = reduce(vcat, sel); N = length(cells); ptr = cumsum([1; length.(sel)])
@printf("%s: %d reference columns (%d of test drugs, every cell; others up to %d) | %d cells | top-%d | %.0f s\n", basename(path), length(cols), length(test), cap, N, K, time() - t0); flush(stdout)

ids = Matrix{Int16}(undef, K, N); x = Matrix{Float16}(undef, K, N); len = Vector{Int16}(undef, N); ndet = Vector{Int32}(undef, N)
length(src.medians) <= typemax(Int16) || error("gene rows do not fit Int16")
o = sortperm(cells)   # read in shard order, chunk by chunk
for (b, r) in enumerate(Iterators.partition(o, chunk))
    rc = M.read_cells(src, cells[r]; K, rule = "median")
    ids[:, r] = Int16.(rc.ids); x[:, r] = Float16.(rc.x); len[r] = Int16.(rc.len); ndet[r] = rc.ndet
    @printf("  chunk %d / %d read | %.0f s\n", b, cld(N, chunk), time() - t0); flush(stdout)
end
jldsave(out; index = basename(path), ref = ix["ref"], n_pb = ix["n_pb"], cols, ptr, cell = cells, test_cols = sort(collect(test)), cap, K, rule = "median", seed,
        ids, x, len, ndet, medians = src.medians, gene_mean = src.gene_mean, gene_sd = src.gene_sd)
@printf("wrote %s | detected genes median %d, cells under %d: %.1f %% | %.0f s\n", out, median(ndet), K, 100 * mean(ndet .< K), time() - t0)

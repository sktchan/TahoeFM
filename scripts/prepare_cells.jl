# builds data/tahoe_sc.jld2 for dataset = sc: the index of every cell of the raw parquet shards (read in place, no expression copied), train-cell gene statistics and the gene panel

using Pkg
Pkg.activate(joinpath(dirname(@__DIR__), "env", Sys.ARCH == :aarch64 ? "aarch64" : "x86_64"); io=devnull)
using JLD2, Printf, Random, Statistics, StatsBase, TahoeFM
const M = TahoeFM

# key=value arguments
opts = Dict(String(k) => String(v) for (k, v) in (split(a, "="; limit=2) for a in ARGS))
isempty(setdiff(keys(opts), ("raw_dir", "pb", "out", "n_hvg", "stat_shards", "seed"))) ||
    error("arguments: raw_dir= pb= out= n_hvg= stat_shards= seed=, got $(collect(keys(opts)))")
raw_dir = get(opts, "raw_dir", M.RAW_DIR)
pb_path = get(opts, "pb", M.default_data_path())
out_path = get(opts, "out", M.default_sc_path())
n_hvg = parse(Int, get(opts, "n_hvg", "1024"))
n_stat_shards = parse(Int, get(opts, "stat_shards", "100"))
seed = parse(Int, get(opts, "seed", "42"))
t_start = time()
since_start() = round(time() - t_start, digits=1)
println("raw_dir $raw_dir | pseudobulk file $pb_path | out $out_path | n_hvg $n_hvg | stat_shards $n_stat_shards | seed $seed")

# split, well annotations and gene rows come from the pseudobulk file
meta, splits, genes, pb_panels = jldopen(f -> (f["meta"], f["split"], f["genes"], f["panels"]), pb_path, "r")
num_genes = length(genes.token)
token_row = M.token_rows(genes.token)

cell_index = M.build_cell_index(raw_dir; wells = unique(meta.well))
side, well_meta = M.well_table(meta, splits, cell_index.wells)
# cells per split side (index 1 = wells outside the table) and per (well, cell line)
function cell_counts(well::Vector{UInt16}, line::Vector{UInt8}, side::Vector{UInt8}, n_wells::Int, n_lines::Int)
    side_counts = zeros(Int, 6)
    well_line_cells = zeros(Int, n_wells, n_lines)
    @inbounds for cell in eachindex(well)
        side_counts[side[well[cell]] + 1] += 1
        well_line_cells[well[cell], line[cell]] += 1
    end
    return side_counts, well_line_cells
end
n_cells = length(cell_index.well)
side_counts, well_line_cells = cell_counts(cell_index.well, cell_index.line, side, length(cell_index.wells), length(cell_index.lines))
println("index ($(since_start()) s): $n_cells cells in $(length(cell_index.shards)) shards, \
         $(length(cell_index.wells)) wells, $(length(cell_index.lines)) cell lines")
println("  cells by the split side of their well: ",
        join(["$s $(side_counts[k + 1]) ($(round(100side_counts[k + 1] / n_cells, digits=1)) %)" for (k, s) in enumerate(M.SPLIT_SIDES)], ", "),
        " | in wells outside the pseudobulk table: $(side_counts[1])")
# pseudobulk membership: every pseudobulk's cells are in the shards;
# cells of (well, cell line) pairs without a pseudobulk are kept (as the old single-cell code)
well_id = Dict(w => i for (i, w) in enumerate(cell_index.wells))
line_id = Dict(l => i for (i, l) in enumerate(cell_index.lines))
in_pb = falses(size(well_line_cells))
for i in eachindex(meta.well)
    if haskey(line_id, meta.cell_line[i])
        in_pb[well_id[meta.well[i]], line_id[meta.cell_line[i]]] = true
    end
end
if haskey(meta, :total_cells)
    println("  pseudobulks whose cell count matches the shards: \
             $(count(i -> haskey(line_id, meta.cell_line[i]) &&
                          well_line_cells[well_id[meta.well[i]], line_id[meta.cell_line[i]]] == meta.total_cells[i],
                     eachindex(meta.well))) \
             of $(length(meta.well))")
end
println("  cells outside every pseudobulk: $(sum(well_line_cells[.!in_pb])) in $(count(>(0), well_line_cells[.!in_pb])) \
         (well, cell line) pairs (kept) | cell lines not in the pseudobulk table: $(setdiff(cell_index.lines, unique(meta.cell_line)))")

# statistics shards: the old compute_medians.jl sample (shuffle of the sorted shard list with MersenneTwister(seed))
stat_shards = shuffle(MersenneTwister(seed), collect(1:length(cell_index.shards)))[1:min(n_stat_shards, length(cell_index.shards))]
stats = M.cell_stats(raw_dir, cell_index, token_row, num_genes, side .== 1, sort(stat_shards))
gene_sd = copy(stats.sd)
n_sd0 = count(==(0f0), gene_sd)
gene_sd[gene_sd .== 0] .= 1f0
println("train statistics ($(since_start()) s): $(stats.n_train) train cells of $(stats.n_all) in $(length(stat_shards)) shards | \
         genes never detected in a train cell $(count(==(0f0), stats.det)) (median 1), sd 0: $n_sd0 (sd 1)")
# panels: hvg = the pseudobulk file's hvg genes (the same expression genes on both datasets);
# var = the old compute_hvg.jl rule, the n_hvg genes with the highest variance of log1p CP10k over train cells;
# seurat / seurat_v3 = scanpy highly_variable_genes on the train cells (src/data/cells.jl cell_hvg)
var_genes = sort(sortperm(stats.var; rev=true)[1:n_hvg])
scanpy_hvg = M.cell_hvg(raw_dir, cell_index, token_row, num_genes, side .== 1, sort(stat_shards), n_hvg)
panels = (hvg = pb_panels.hvg, var = var_genes, seurat = scanpy_hvg.seurat, seurat_v3 = scanpy_hvg.seurat_v3)
for k in (:seurat, :seurat_v3)
    println("  panel $k (scanpy highly_variable_genes flavor $k on train cells): \
             detection over train cells median $(round(median(stats.det[panels[k]]), digits=3)), \
             shared with the pseudobulk hvg $(length(intersect(panels[k], pb_panels.hvg)))")
end
println("  panel hvg = the pseudobulk hvg genes: detection over train cells median $(round(median(stats.det[pb_panels.hvg]), digits=3)), \
         min $(round(minimum(stats.det[pb_panels.hvg]), digits=4))")
println("  panel var: top $n_hvg variance genes, \
         variance $(round(maximum(stats.var[var_genes]), digits=4)) to $(round(minimum(stats.var[var_genes]), digits=4)) | \
         detection of the panel genes: median $(round(median(stats.det[var_genes]), digits=3)), \
         min $(round(minimum(stats.det[var_genes]), digits=4)) | \
         shared with the pseudobulk hvg panel: $(length(intersect(var_genes, pb_panels.hvg)))")

# against the old single-cell files, when present (read only)
old_medians_path = joinpath(raw_dir, "sc_gene_medians.jld2")
old_hvg_path = joinpath(dirname(raw_dir), "hvg_indices.jld2")
if isfile(old_medians_path)
    old_medians = load(old_medians_path)
    same_shards = Set(old_medians["scan_shards"]) == Set(cell_index.shards[stat_shards])
    k = old_medians["n_nonzero"] .> 0
    println("  old sc_gene_medians.jld2: same shards $same_shards, cells $(old_medians["n_cells_scanned"]) vs $(stats.n_all) | \
             all-cell medians max |diff| $(maximum(abs.(old_medians["medians"][k] .- stats.medians_all[k]))) | \
             train-cell medians vs old: max |diff| $(round(maximum(abs.(old_medians["medians"][k] .- stats.medians[k])), digits=4)), \
             r $(round(cor(old_medians["medians"][k], stats.medians[k]), digits=6))")
end
if isfile(old_hvg_path)
    println("  old hvg_indices.jld2 (other shards, all cells): \
             $(length(intersect(load(old_hvg_path, "hvg_idx"), var_genes))) of $n_hvg genes shared")
end

mkpath(dirname(out_path))
tmp_path = out_path * ".tmp"
jldopen(tmp_path, "w") do file
    for (k, v) in pairs((shards = cell_index.shards, off = cell_index.off, well = cell_index.well, line = cell_index.line,
                         wells = cell_index.wells, lines = cell_index.lines, well_side = side, tokens = genes.token,
                         medians = stats.medians, gene_mean = stats.mean, gene_sd = gene_sd, gene_det = stats.det,
                         gene_var = Float32.(stats.var), medians_all = stats.medians_all, panels = panels,
                         stat_shards = cell_index.shards[sort(stat_shards)], n_stat_train = stats.n_train, n_stat_all = stats.n_all,
                         n_hvg = n_hvg, seed = seed, raw_dir = raw_dir, pb = pb_path))
        file[String(k)] = v
    end
end
mv(tmp_path, out_path; force=true)
println("wrote $out_path ($(round(filesize(out_path) / 2^20, digits=1)) MiB) in $(since_start()) s")

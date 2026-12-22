# builds data/tahoe_pb.jld2 from the raw Tahoe pseudobulk files in raw_dir (log1p CP10k, 19020 protein-coding genes): split v2, train stats, named gene panels, top-k tokens

using Pkg
Pkg.activate(joinpath(dirname(@__DIR__), "env", Sys.ARCH == :aarch64 ? "aarch64" : "x86_64"); io=devnull)
using DataFrames, JLD2, PyCall, Random, Statistics, StatsBase, TahoeFM
const M = TahoeFM

# key=value arguments
opts = Dict(String(k) => String(v) for (k, v) in (split(a, "="; limit=2) for a in ARGS))
isempty(setdiff(keys(opts), ("raw_dir", "out", "n_hvg", "top_k", "holdout", "ood", "landmarks"))) ||
    error("arguments: raw_dir= out= n_hvg= top_k= holdout= ood= landmarks=, got $(collect(keys(opts)))")
raw_dir = get(opts, "raw_dir", M.RAW_DIR)
out_path = get(opts, "out", joinpath(dirname(@__DIR__), "data", "tahoe_pb.jld2"))
n_hvg = parse(Int, get(opts, "n_hvg", "1024"))
top_k = parse(Int, get(opts, "top_k", "1024"))
# holdout = "all" (default: every eligible drug loses one dose, half of the drugs to val, half to test)
# or the share of the remaining treated drug|dose groups sent to EACH of val and test
holdout = get(opts, "holdout", "all") == "all" ? "all" : parse(Float64, opts["holdout"])
ood_frac = parse(Float64, get(opts, "ood", "0.1"))
# LINCS landmark gene list (key genes of the LincsFM prepared file, read only); "none" skips the landmark panels
landmarks = get(opts, "landmarks", "/home/golem/scratch/chans/thesis/lincs/data/lincs.jld2")
const SPLIT_SEED = 42
raw_path = joinpath(raw_dir, "filtered_pseudobulks_alpha_10000.jld2")
hgnc_path = joinpath(raw_dir, "protein-coding_gene.txt")
vocab_path = joinpath(raw_dir, "metadata", "gene_vocabulary.jsonl")

# gene rows = Tahoe vocabulary genes whose symbol is an HGNC protein-coding symbol, in token order (as the pseudobulk builder)
function coding_genes(hgnc_path::AbstractString, vocab_path::AbstractString)
    lines = readlines(hgnc_path)
    symbol_col = findfirst(==("symbol"), split(lines[1], '\t'))
    coding_symbols = Set(split(line, '\t')[symbol_col] for line in lines[2:end])
    # one vocabulary line: {"ensembl_id":"...","token_id":<n>,"gene_symbol":"..."}
    pattern = r"\"ensembl_id\":\"([^\"]*)\",\"token_id\":(\d+),\"gene_symbol\":\"([^\"]*)\""
    rows = [(parse(Int, m[2]), String(m[1]), String(m[3]))
            for m in (match(pattern, line) for line in eachline(vocab_path))
            if m !== nothing && m[3] in coding_symbols]
    sort!(rows, by=first)
    return (symbol = last.(rows), ensembl = [row[2] for row in rows], token = first.(rows))
end

# string columns of a parquet file through pandas (needs pandas + pyarrow in the PyCall python); missing -> ""
function parquet_columns(path::AbstractString, cols)
    table = pyimport("pandas").read_parquet(path)
    return [String[x === nothing ? "" : string(x)
                   for x in table.__getitem__(col).astype("object").where(table.__getitem__(col).notna(), nothing).tolist()]
            for col in cols]
end

# LINCS landmark genes as rows of the gene matrix: by symbol, else through the Entrez id and its current HGNC symbol
function landmark_rows(file::AbstractString, hgnc_path::AbstractString, symbols::Vector{String})
    lincs_genes = jldopen(f -> f["genes"], file, "r")
    row_of = Dict(s => i for (i, s) in enumerate(symbols))
    lines = readlines(hgnc_path)
    header = split(lines[1], '\t')
    symbol_col = findfirst(==("symbol"), header)
    entrez_col = findfirst(==("entrez_id"), header)
    entrez_symbol = Dict{String,String}()
    for line in lines[2:end]
        fields = split(line, '\t')
        if length(fields) >= max(symbol_col, entrez_col) && fields[entrez_col] != ""
            entrez_symbol[String(fields[entrez_col])] = String(fields[symbol_col])
        end
    end
    by_symbol = [get(row_of, s, 0) for s in lincs_genes.symbol]
    rows = [by_symbol[i] > 0 ? by_symbol[i] : get(row_of, get(entrez_symbol, string(lincs_genes.id[i]), ""), 0)
            for i in eachindex(by_symbol)]
    return sort(unique(filter(>(0), rows))), count(>(0), by_symbol), String.(lincs_genes.symbol[rows .== 0])
end

t_start = time()
since_start() = round(time() - t_start, digits=1)
println("raw_dir $raw_dir | out $out_path | n_hvg $n_hvg | top_k $top_k | holdout $holdout | ood $ood_frac | \
         seed $SPLIT_SEED | $(Threads.nthreads()) threads")
df = load(raw_path, "df")
str(v) = String.(string.(v))
meta = (cell_line = str(df.cell_line),
        well = str(df.sample),
        plate = str(df.plate),
        drug = str(df.drug),
        dose = str(df.dose),
        total_cells = Vector{Int}(df.total_cells),
        total_umis = Vector{Float32}(df.total_umis))
all(df.qc_pass) && all(str(df.time) .== "24 h") || error("unexpected qc_pass / time values")
X = reduce(hcat, df.expr)::Matrix{Float32}
df = nothing
GC.gc()
num_genes, N = size(X)
println("pseudobulks: $num_genes genes x $N samples ($(since_start()) s)")

genes = coding_genes(hgnc_path, vocab_path)
length(genes.symbol) == num_genes || error("$(length(genes.symbol)) coding genes in the vocabulary, X has $num_genes rows")
println("genes: $num_genes from $(basename(vocab_path)) & $(basename(hgnc_path)), tokens $(extrema(genes.token))")

# plate position = sample number minus the first sample number of the plate (96 consecutive ids per plate);
# block from the plate; moa-fine class of the drug
sample_wells, sample_plates = parquet_columns(joinpath(raw_dir, "metadata", "sample_metadata.parquet"), ("sample", "plate"))
sample_number(well_id) = parse(Int, replace(well_id, "smp_" => ""))
first_sample = Dict{String,Int}()
for (w, p) in zip(sample_wells, sample_plates)
    first_sample[p] = min(get(first_sample, p, typemax(Int)), sample_number(w))
end

well_plate = Dict(zip(sample_wells, sample_plates))
all(well_plate[w] == p for (w, p) in zip(meta.well, meta.plate)) || error("a pseudobulk well is on another plate in sample_metadata")
pos = [sample_number(meta.well[i]) - first_sample[meta.plate[i]] for i in 1:N]
all(in(0:95), pos) && all(==(96), values(countmap(sample_plates))) || error("plate positions outside 0:95 or a plate without 96 samples")
block = [M.PLATE_BLOCK[p] for p in meta.plate]
table_drugs, table_moas = parquet_columns(joinpath(raw_dir, "metadata", "drug_metadata.parquet"), ("drug", "moa-fine"))
moa_of = Dict(strip(d) => m for (d, m) in zip(table_drugs, table_moas))

# finalise the pandas objects on the main thread (a PyCall finalizer run from a worker thread segfaults)
GC.gc()
GC.gc()

dmso = meta.drug .== "DMSO"
moa = String[get(moa_of, strip(d), "") for d in meta.drug]
# group = drug|dose for treated samples (all wells / plates of a drug-dose together), plate|well for DMSO
group = [dmso[i] ? meta.plate[i] * "|" * meta.well[i] : meta.drug[i] * "|" * meta.dose[i] for i in 1:N]
meta = merge(meta, (group = group, moa = moa, pos = pos, block = block))
drugs = sort(unique(meta.drug[.!dmso]))
println("meta: $(length(drugs)) drugs, $(count(d -> get(moa_of, strip(d), "") == "", drugs)) without a drug_metadata row, \
         moa-fine \"unclear\" for $(count(d -> get(moa_of, strip(d), "") == "unclear", drugs)), \
         $(length(unique(moa[.!dmso])) - 1) named classes")

# structure the split relies on: one drug|dose and one position per well;
# plates of a block share their drugs, plates of different blocks do not
well_keys = Dict{String,Set{Tuple{String,Int}}}()
for i in 1:N
    push!(get!(well_keys, meta.well[i], Set{Tuple{String,Int}}()), (group[i], pos[i]))
end
all(length(v) == 1 for v in values(well_keys)) || error("a well holds more than one drug|dose or position")
plate_drugs = Dict(p => Set(meta.drug[(meta.plate .== p) .& .!dmso]) for p in unique(meta.plate))
block_plates = sort([p for p in keys(plate_drugs) if M.PLATE_BLOCK[p] > 0])
# (same block?, number of shared drugs) for every pair of block plates
overlaps = [(M.PLATE_BLOCK[a] == M.PLATE_BLOCK[b], length(intersect(plate_drugs[a], plate_drugs[b])))
            for a in block_plates for b in block_plates if a < b]
within_min = minimum(last(o) for o in overlaps if first(o))
across_max = maximum(last(o) for o in overlaps if !first(o))
within_min > across_max || error("plate blocks do not match the drug layout: within-block overlap $within_min, across $across_max")
println("layout: $(length(well_keys)) wells, one drug|dose and position each; \
         drugs shared by two plates of a block >= $within_min, of different blocks <= $across_max")

# split v2
split_result = M.split_v2(meta; seed = SPLIT_SEED, ood_frac, holdout)
splits = split_result.split
side = zeros(Int, N)
for (k, side_name) in enumerate(M.SPLIT_SIDES)
    side[getfield(splits, side_name)] .= k
end
all(>(0), side) || error("split does not cover every sample")
println("split v2: control-like drugs $(split_result.ctrl_drugs) | \
         drugs confined to $(M.RESERVED_PLATE): $(length(split_result.confined_drugs)) | \
         ood drugs $(length(split_result.ood_drugs)): $(join(split_result.ood_drugs, "; "))")
doses = sort(unique(meta.dose[.!dmso]); by = M.dose_value)
for (k, side_name) in enumerate(M.SPLIT_SIDES)
    in_side = side .== k
    treated = in_side .& .!dmso
    treated_groups = unique(group[treated])
    println("  $side_name: PBs $(count(in_side)) ($(round(100count(in_side) / N, digits=1)) %) | \
             treated groups $(length(treated_groups)) drugs $(length(unique(meta.drug[treated]))) \
             wells $(length(unique(meta.well[in_side]))) | \
             DMSO wells $(length(unique(meta.well[in_side .& dmso]))) PBs $(count(in_side .& dmso)) | groups by dose ",
            join(["$d $(count(g -> endswith(g, "|" * d), treated_groups))" for d in doses], ", "),
            " | PBs by dose ", join(["$d $(count(treated .& (meta.dose .== d)))" for d in doses], ", "),
            " | plates $(length(unique(meta.plate[in_side]))) cell lines $(length(unique(meta.cell_line[in_side])))")
end
# values of a column on each of the 5 split sides
side_sets(col) = [Set(col[side .== k]) for k in 1:5]
side_wells = side_sets(meta.well)
side_groups = side_sets(group)
side_drugs = side_sets(meta.drug)
sum(length(intersect(side_wells[a], side_wells[b])) for a in 1:5 for b in a+1:5) == 0 ||
    error("a well is on two sides of the split")
sum(length(intersect(side_groups[a], side_groups[b])) for a in 1:4 for b in a+1:4) == 0 ||
    error("a group straddles train / val / test / ood")
isempty(intersect(setdiff(side_drugs[2], ["DMSO"]), side_drugs[3])) &&
    isempty(intersect(side_drugs[4], union(side_drugs[1], side_drugs[2], side_drugs[3], side_drugs[5]))) ||
    error("val and test share a drug, or an ood drug is elsewhere")
# dose groups of each non-ood drug: in train, and over train / val / test
train_doses = Dict(d => length(unique(meta.dose[(meta.drug .== d) .& (side .== 1)])) for d in drugs if !(d in side_drugs[4]))
avail_doses = Dict(d => length(unique(meta.dose[(meta.drug .== d) .& (side .<= 3)])) for d in keys(train_doses))
all(train_doses[d] >= min(2, avail_doses[d]) for d in keys(train_doses)) || error("a drug keeps fewer than 2 doses in train")
println("  non-ood drugs by dose groups in train: ", sort(collect(countmap(collect(values(train_doses))))),
        " | drugs with 2 dose groups off $(M.RESERVED_PLATE) (never lose one): $(count(==(2), values(avail_doses)))")
println("  DMSO wells out of train: ",
        sort([(meta.plate[i], meta.well[i], String(M.SPLIT_SIDES[side[i]]))
              for i in unique(i -> meta.well[i], findall(dmso .& (side .∈ Ref((2, 3)))))]))

# per-gene stats on the train split: RTF medians, ETF mean / sd (guards: median 1 if never nonzero, sd 1 if 0)
stats = M.gene_stats(X, splits.train)
medians, gene_mean, gene_sd = stats.medians, stats.mean, stats.sd
cell_line_ids = begin
    cell_lines = sort(unique(meta.cell_line))
    line_id = Dict(c => i for (i, c) in enumerate(cell_lines))
    [line_id[c] for c in meta.cell_line]
end
moments = M.train_moments(X, splits.train; cls = cell_line_ids)
println("train stats ($(since_start()) s): $(count(==(0), moments.det)) genes never nonzero (median set to 1), \
         $(count(==(0f0), gene_sd)) genes with sd 0 (sd set to 1), \
         $(count(>=(0.9), moments.det)) genes detected in >= 90 % of train PBs")
gene_sd[gene_sd .== 0] .= 1f0

# named panels, all from the train moments
panels = M.gene_panels(moments, n_hvg)
if landmarks != "none"
    landmark_genes, n_by_symbol, not_found = landmark_rows(landmarks, hgnc_path, genes.symbol)
    landmark_set = Set(landmark_genes)
    # padded to n_hvg genes with the top within-cell-line-variance genes
    pad = [g for g in sortperm(moments.var_within; rev=true, alg=MergeSort)
           if !(g in landmark_set)][1:max(0, n_hvg - length(landmark_genes))]
    panels = merge(panels, (landmark = landmark_genes, landmark_pad = sort(vcat(landmark_genes, pad))))
    println("landmark: $(length(landmark_genes)) LINCS landmark genes ($n_by_symbol by symbol, \
             $(length(landmark_genes) - n_by_symbol) more through Entrez), not in the matrix: $not_found; \
             landmark_pad adds the $(length(pad)) top within-cell-line-variance genes")
end
train_sd = sqrt.(moments.var)
train_sample = splits.train[1:5:end]
for (k, p) in pairs(panels)
    zero_counts = [count(==(0f0), view(X, p, j)) for j in train_sample]
    println("  panel $k: $(length(p)) genes | \
             train zero fraction $(round(sum(zero_counts) / (length(p) * length(train_sample)), digits=4)) \
             (per PB median $(median(zero_counts)), max $(maximum(zero_counts))) | \
             min train sd $(round(minimum(train_sd[p]), digits=4)) | min detection $(round(minimum(moments.det[p]), digits=3))")
end
println("  panel overlaps: ",
        join(["$a&$b $(length(intersect(panels[a], panels[b])))" for a in keys(panels) for b in keys(panels) if a < b], ", "))
sd_sorted = sort(train_sd, rev=true)
println("  var panel boundary: sd rank $n_hvg = $(sd_sorted[n_hvg]), rank $(n_hvg + 1) = $(sd_sorted[n_hvg + 1])")

# top-k tokens: per PB the top_k genes by x / median over all genes, rank order; no padding
n_nonzero = [count(>(0f0), view(X, :, j)) for j in 1:N]
println("nonzero genes per PB: min $(minimum(n_nonzero)), median $(median(n_nonzero)), max $(maximum(n_nonzero)) (top_k $top_k)")
minimum(n_nonzero) >= top_k ||
    error("a pseudobulk has $(minimum(n_nonzero)) nonzero genes < top_k = $top_k: padding is not implemented")
topk_gene_ids = M.topk_genes(X, medians, top_k)
topk_vals = M.topk_values(X, topk_gene_ids)
println("top-k tokens ($(since_start()) s): $(length(unique(topk_gene_ids))) distinct genes, \
         value at rank $top_k >= $(minimum(view(topk_vals, top_k, :)))")
# topk_rule = "raw": per PB the top_k genes by raw x, descending x, ties to the lower gene index
raw_topk_ids = M.topk_genes_raw(X, top_k)
raw_topk_vals = M.topk_values(X, raw_topk_ids)
println("raw top-k tokens ($(since_start()) s): $(length(unique(raw_topk_ids))) distinct genes, \
         value at rank $top_k >= $(minimum(view(raw_topk_vals, top_k, :)))")

mkpath(dirname(out_path))
tmp_path = out_path * ".tmp"
jldopen(tmp_path, "w") do file
    file["X"] = X
    for (k, p) in pairs(panels)
        file["X_panel/$k"] = X[p, :]
    end
    for (k, v) in pairs((; meta, genes, medians, gene_mean, gene_sd, gene_det = Float32.(moments.det), split = splits,
                         ood_drugs = split_result.ood_drugs, panels, topk_ids = topk_gene_ids, topk_x = topk_vals,
                         topk_raw_ids = raw_topk_ids, topk_raw_x = raw_topk_vals, top_k, n_hvg,
                         holdout = string(holdout), ood_frac, split_seed = SPLIT_SEED, split_version = 2, source = raw_path))
        file[String(k)] = v
    end
end
mv(tmp_path, out_path; force=true)
println("wrote $out_path ($(round(filesize(out_path) / 2^30, digits=2)) GiB) in $(since_start()) s")

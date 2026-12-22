# prepared Tahoe pseudobulk data (scripts/prepare_data.jl), gene sets, labels and splits

struct TahoeData
    X::Matrix{Float32}        # genes x samples for the loaded gene set (a named panel or all genes), log1p CP10k as stored
    meta::NamedTuple          # per-sample vectors (cell_line, well, plate, drug, dose, group, moa, pos, block, total_cells, total_umis)
    genes::NamedTuple         # symbol, ensembl, token of the rows of X
    medians::Vector{Float32}  # per-gene median of nonzero values, canonical train split (RTF ranking); 1 if never nonzero
    gene_mean::Vector{Float32} # per-gene mean, canonical train split (ETF standardization)
    gene_sd::Vector{Float32}   # per-gene sd, canonical train split; 1 where the train sd is 0
    split::NamedTuple         # canonical train / val / test / ood / reloc sample indices (split v2, seed 42)
    gene_idx::Vector{Int}     # rows of X in the full 19020-gene matrix
    panel::Vector{Int}        # the selected panel (full-matrix rows, sorted)
    panel_name::String        # its name in panels
    panels::NamedTuple        # every stored panel (var, hvg, disp, scran, landmark, landmark_pad), all from the train split
    full::NamedTuple          # all-gene symbol, medians, gene_mean, gene_sd (what top-k token ids index)
    topk::NamedTuple          # ids (K x N Int32, rank order), x (their values) and rule (topk_rule); empty unless loaded with topk = true
    path::String              # the prepared file, for the accessors that read on demand
    cells::Any                # single cells: the CellSource the columns were read from (src/data/cells.jl); nothing for pseudobulks
end
TahoeData(X, meta, genes, medians, gene_mean, gene_sd, split, gene_idx, panel, panel_name, panels, full, topk, path) =
    TahoeData(X, meta, genes, medians, gene_mean, gene_sd, split, gene_idx, panel, panel_name, panels, full, topk, path, nothing)

is_sc(_) = false
is_sc(tahoe::TahoeData) = !isnothing(tahoe.cells)
dataset_name(tahoe::TahoeData) = is_sc(tahoe) ? "sc" : "pb"

default_data_path() = joinpath(PKG_DIR, "data", "tahoe_pb.jld2")

# the raw Tahoe-100M files (pseudobulk table, single-cell parquet shards, vocabulary, metadata): read in place, never copied
const RAW_DIR = get(ENV, "TAHOE_RAW_DIR", "/home/golem/scratch/chans/transformers/data/tahoe")

# top-k selection rules: median = by x / train median (Geneformer, the default), raw = by raw x; the prepared-file keys of each
const TOPK_RULES = ("median", "raw")

function check_topk_rule(rule::AbstractString)
    rule in TOPK_RULES || error("topk_rule must be $(join(TOPK_RULES, " or ")), got $rule")
    String(rule)
end

function topk_keys(rule::AbstractString)
    if check_topk_rule(rule) == "median"
        ("topk_ids", "topk_x")
    else
        ("topk_$(rule)_ids", "topk_$(rule)_x")
    end
end

# genes = "panel" (the named panel, for transformers and panel baselines) or "all" (every gene, for all-gene baselines);
# topk = true also loads the top-k tokens of topk_rule
function load_data(path::AbstractString = default_data_path(); genes::AbstractString = "panel", panel::AbstractString = "hvg",
                   topk::Bool = false, topk_rule::AbstractString = "median")
    genes in ("panel", "all") || error("genes must be panel or all, got $genes")
    ids_key, values_key = topk_keys(topk_rule)
    return jldopen(path, "r") do file
        panels = file["panels"]
        haskey(panels, Symbol(panel)) || error("panel must be one of $(join(keys(panels), ", ")), got $panel")
        panel_rows = panels[Symbol(panel)]
        medians = file["medians"]
        gene_mean = file["gene_mean"]
        gene_sd = file["gene_sd"]
        gene_info = file["genes"]
        gene_idx = genes == "panel" ? panel_rows : collect(1:length(medians))
        X = genes == "panel" ? file["X_panel/$panel"] : file["X"]
        if topk && !haskey(file, ids_key)
            error("$path has no $ids_key (topk_rule = $topk_rule): rebuild it with scripts/prepare_data.jl")
        end
        topk_tokens = if topk
            (ids = file[ids_key], x = file[values_key], rule = String(topk_rule))
        else
            (ids = Matrix{Int32}(undef, 0, 0), x = Matrix{Float32}(undef, 0, 0), rule = "")
        end
        TahoeData(
            X, file["meta"], map(v -> v[gene_idx], gene_info),
            medians[gene_idx], gene_mean[gene_idx], gene_sd[gene_idx],
            file["split"], gene_idx, panel_rows, String(panel), panels,
            (symbol = gene_info.symbol, medians = medians, gene_mean = gene_mean, gene_sd = gene_sd),
            topk_tokens, String(path),
        )
    end
end

is_all(tahoe::TahoeData) = length(tahoe.gene_idx) == length(tahoe.full.medians)

# a panel view of the data: the subset of all-gene data, else a load of that panel from the prepared file
function panel_data(tahoe::TahoeData; panel::AbstractString = tahoe.panel_name)
    !is_all(tahoe) && panel == tahoe.panel_name && return tahoe
    if !is_all(tahoe)
        return load_data(tahoe.path; panel, topk = !isempty(tahoe.topk.ids), topk_rule = loaded_topk_rule(tahoe))
    end
    rows = tahoe.panels[Symbol(panel)]
    return TahoeData(
        tahoe.X[rows, :], tahoe.meta, map(v -> v[rows], tahoe.genes),
        tahoe.medians[rows], tahoe.gene_mean[rows], tahoe.gene_sd[rows],
        tahoe.split, rows, rows, String(panel), tahoe.panels, tahoe.full, tahoe.topk, tahoe.path,
    )
end

# panel x samples matrix of the selected panel
panel_matrix(tahoe::TahoeData) = is_all(tahoe) ? tahoe.X[tahoe.panel, :] : tahoe.X

# all genes x samples (read from the prepared file unless the data was loaded with genes = "all")
all_matrix(tahoe::TahoeData) = is_all(tahoe) ? tahoe.X : jldopen(file -> file["X"], tahoe.path, "r")

# rule of the loaded top-k tokens ("median" for data built without one)
function loaded_topk_rule(tahoe)
    rule = get(tahoe.topk, :rule, "median")
    isempty(rule) ? "median" : String(rule)
end

# top-k token gene ids (K x N, rows in rank order, ids index the full gene set) and the values of those genes,
# for topk_rule rule (default: the loaded one)
function topk_ids(tahoe::TahoeData, rule::AbstractString = loaded_topk_rule(tahoe))
    if !isempty(tahoe.topk.ids) && loaded_topk_rule(tahoe) == rule
        tahoe.topk.ids
    else
        jldopen(file -> file[topk_keys(rule)[1]], tahoe.path, "r")
    end
end

function topk_values(tahoe::TahoeData, rule::AbstractString = loaded_topk_rule(tahoe))
    if !isempty(tahoe.topk.x) && loaded_topk_rule(tahoe) == rule
        tahoe.topk.x
    else
        jldopen(file -> file[topk_keys(rule)[2]], tahoe.path, "r")
    end
end

# per-gene median of nonzero values, mean and sd over the given columns
function gene_stats(X::AbstractMatrix, cols::AbstractVector{<:Integer})
    num_genes = size(X, 1)
    medians = Vector{Float32}(undef, num_genes)
    means = similar(medians)
    sds = similar(medians)
    nonzero = Vector{Float32}(undef, length(cols))   # buffer: the gene's nonzero values
    for g in 1:num_genes
        n = 0
        for j in cols
            v = X[g, j]
            if v > 0
                n += 1
                nonzero[n] = v
            end
        end
        medians[g] = n == 0 ? 1f0 : Float32(median!(view(nonzero, 1:n)))
        row = view(X, g, cols)
        means[g] = Float32(mean(row))
        sds[g] = Float32(std(row))
    end
    return (medians = medians, mean = means, sd = sds)
end

n_genes(tahoe::TahoeData) = size(tahoe.X, 1)

# one mean / sd over all genes and train samples, from the per-gene stats (sd^2 = mean of sd_g^2 + mean_g^2, minus mean^2)
function global_stats(tahoe::TahoeData)
    overall_mean = mean(tahoe.gene_mean)
    (overall_mean, sqrt(mean(tahoe.gene_sd .^ 2 .+ tahoe.gene_mean .^ 2) - overall_mean^2))
end

# ETF input scaling with the train stats: raw, gene (per-gene z) or global (one mean / sd), clipped +-10
function etf_scale(X::AbstractMatrix, tahoe::TahoeData, how::AbstractString)
    how == "raw" && return Matrix{Float32}(X)
    mu, sd = if how == "gene"
        (tahoe.gene_mean, tahoe.gene_sd)
    elseif how == "global"
        Float32.(global_stats(tahoe))
    else
        error("etf_scale must be raw, gene or global, got $how")
    end
    return clamp.((X .- mu) ./ sd, -10f0, 10f0)
end

# samples of the canonical train / val / test split (ood drugs and the reserved plate-13 wells excluded); reloc = true
# adds the plate-13 wells
function keep_mask(tahoe::TahoeData; reloc::Bool = false)
    keep = falses(size(tahoe.X, 2))
    for samples in (tahoe.split.train, tahoe.split.val, tahoe.split.test)
        keep[samples] .= true
    end
    if reloc
        keep[tahoe.split.reloc] .= true
    end
    keep
end

function reloc_mask(tahoe::TahoeData)
    mask = falses(size(tahoe.X, 2))
    mask[tahoe.split.reloc] .= true
    mask
end

# canonical split for pretraining: train / val / test only (ood and reloc are never pretrained on)
pretrain_split(tahoe::TahoeData) = (train = tahoe.split.train, val = tahoe.split.val, test = tahoe.split.test)

# lvl1 = cell line; lvl2 = drug (doses merged), DMSO excluded, drugs with >= min_n non-ood samples (reloc wells counted).
# returns sample idx (train / val / test, plus the reloc wells of these classes if reloc = true), class ids, class names
function labels(tahoe::TahoeData, level::AbstractString; min_n::Integer = 100, reloc::Bool = false)
    is_sc(tahoe) && return cell_labels(tahoe, level; reloc)
    keep = keep_mask(tahoe; reloc)
    if level == "lvl1"
        idx = findall(keep)
        sample_class = tahoe.meta.cell_line[idx]
    elseif level == "lvl2"
        drug_counts = countmap(tahoe.meta.drug[keep_mask(tahoe; reloc = true) .& (tahoe.meta.drug .!= "DMSO")])
        valid = Set(drug for (drug, n) in drug_counts if n >= min_n)
        idx = findall(i -> keep[i] && tahoe.meta.drug[i] in valid, eachindex(keep))
        sample_class = tahoe.meta.drug[idx]
    else
        error("level must be lvl1 or lvl2, got $level")
    end
    # first-appearance order over train / val / test, so class ids do not depend on reloc
    classes = unique(sample_class[.!reloc_mask(tahoe)[idx]])
    class_id = Dict(n => i for (i, n) in enumerate(classes))
    return idx, Int[class_id[label] for label in sample_class], classes
end

# canonical split mapped to positions within idx (train, val, test, and reloc as an extra evaluation set:
# empty unless idx holds reloc wells)
function finetune_split(tahoe::TahoeData, idx::AbstractVector{<:Integer})
    pos = Dict(s => j for (j, s) in enumerate(idx))
    positions(samples) = [pos[s] for s in samples if haskey(pos, s)]
    return (
        train = positions(tahoe.split.train),
        val = positions(tahoe.split.val),
        test = positions(tahoe.split.test),
        reloc = positions(tahoe.split.reloc),
    )
end

# class names of a level from the pseudobulk table alone (meta, split): the names labels() gives, in the same order
function class_names(meta::NamedTuple, splits::NamedTuple, level::AbstractString; min_n::Integer = 100)
    n_samples = length(meta.drug)
    keep = falses(n_samples)
    for samples in (splits.train, splits.val, splits.test)
        keep[samples] .= true
    end
    level == "lvl1" && return unique(meta.cell_line[keep])
    level == "lvl2" || error("level must be lvl1 or lvl2, got $level")
    keep_reloc = copy(keep)
    keep_reloc[splits.reloc] .= true
    valid = Set(drug_name for (drug_name, n) in countmap(meta.drug[keep_reloc .& (meta.drug .!= "DMSO")]) if n >= min_n)
    return unique(drug for drug in meta.drug[keep] if drug in valid)
end

# single cells: classes come from the pseudobulk table (same ids as the pseudobulk runs; lvl1 adds the cell lines that only
# the cells have), every cell of a class is kept
function cell_labels(tahoe::TahoeData, level::AbstractString; reloc::Bool = false)
    haskey(tahoe.cells.classes, level) || error("level must be lvl1 or lvl2, got $level")
    classes = tahoe.cells.classes[level]
    class_id = Dict(n => i for (i, n) in enumerate(classes))
    keep = keep_mask(tahoe; reloc)
    sample_class = level == "lvl1" ? tahoe.meta.cell_line : tahoe.meta.drug
    idx = findall(i -> keep[i] && haskey(class_id, sample_class[i]), eachindex(keep))
    return idx, Int[class_id[sample_class[i]] for i in idx], classes
end

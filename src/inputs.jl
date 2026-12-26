# inputs: ETF = expression values, RTF = rank of each gene by x / gene median (rank 1 = highest);
# token sets: panel (all panel genes in gene order) or topk (each sample's top-k genes in rank order)

abstract type Input end
struct ETF <: Input end
struct RTF <: Input end

function parse_input(input::AbstractString)
    if input == "etf"
        ETF()
    elseif input == "rtf"
        RTF()
    else
        error("input must be etf or rtf, got $input")
    end
end

input_name(::ETF) = "etf"
input_name(::RTF) = "rtf"

# rank of gene g in sample j (gene order); ties keep gene order, as sortperm in the original rank_genes
function gene_ranks(X::AbstractMatrix{<:Real}, medians::AbstractVector{<:Real})
    num_genes, num_samples = size(X)
    ranks = Matrix{Int32}(undef, num_genes, num_samples)
    scaled = Vector{Float32}(undef, num_genes)
    perm = Vector{Int}(undef, num_genes)   # genes from highest to lowest scaled value
    @inbounds for j in 1:num_samples
        @. scaled = X[:, j] / medians
        sortperm!(perm, scaled, rev=true)
        for r in 1:num_genes
            ranks[perm[r], j] = Int32(r)
        end
    end
    return ranks
end

# model input for one set of columns
encode_input(::ETF, X, medians) = Matrix{Float32}(X)
encode_input(::RTF, X, medians) = gene_ranks(X, medians)

# model input of raw columns X: ETF scaled by cfg etf_scale, RTF gene ranks
function model_input(input::Input, X, tahoe, cfg::AbstractDict)
    if input isa RTF
        gene_ranks(X, tahoe.medians)
    else
        etf_scale(X, tahoe, get(cfg, "etf_scale", "raw"))
    end
end

# rank baseline features as the original rmlp/rlog: (n_detected + 1 - rank) / n_genes for detected genes (x > 0), else 0
function rank_features(R::AbstractMatrix{<:Integer}, X::AbstractMatrix{<:Real})
    num_genes = size(R, 1)
    n_detected = vec(sum(X .> 0, dims=1))   # detected genes per sample
    return Float32.(ifelse.(
        (R .<= n_detected') .& (X .> 0),
        (n_detected' .+ 1 .- R) ./ num_genes,
        0,
    ))
end

# rank features of raw panel values, any float type
function panel_rank_features(X::AbstractMatrix{<:Real}, medians)
    values = Float32.(X)
    return rank_features(gene_ranks(values, medians), values)
end

# topk tokens of a set of samples: gene ids (K x B, rows of the all-gene table, rank order) and the value channel input
# (raw values, ETF values or RTF rank positions); len = real tokens per sample when the tail of a column is padding
# (single cells with fewer than K detected genes; pad slots hold gene 1, value 0), nothing = no padding
struct TopkInput{I<:AbstractMatrix{<:Integer},V<:AbstractMatrix,L}
    ids::I
    v::V
    len::L
end
TopkInput(ids, v) = TopkInput(ids, v, nothing)
Base.size(x::TopkInput, i...) = size(x.ids, i...)
function Base.getindex(x::TopkInput, ::Colon, cols)
    TopkInput(x.ids[:, cols], x.v[:, cols], isnothing(x.len) ? nothing : x.len[cols])
end
dev(x::TopkInput) = TopkInput(dev(x.ids), dev(x.v), x.len)

# padding helpers: real tokens per sample (nothing = every slot is real), the real-slot matrix (K x B Bool),
# the values of the real tokens
pad_len(x) = nothing
pad_len(x::TopkInput) = isnothing(x.len) || all(==(size(x, 1)), x.len) ? nothing : x.len

function pad_mask(x)
    len = pad_len(x)
    isnothing(len) ? nothing : (1:size(x, 1)) .<= permutedims(len)
end

function real_values(x)
    mask = pad_mask(x)
    isnothing(mask) ? token_values(x) : Array(token_values(x))[mask]
end

_like(x::TopkInput, a) = x.ids isa CuArray ? cu(a) : a

# attention mask (K x 1 x 1 x B Bool, true = a real key) and mean-pool weights (1 x K x B, 1 / len on real tokens)
# on the input's device; nothing without padding
attn_mask(x) = nothing
function attn_mask(x::TopkInput)
    Flux.ChainRulesCore.ignore_derivatives() do
        mask = pad_mask(x)
        isnothing(mask) ? nothing : _like(x, reshape(Array(mask), size(mask, 1), 1, 1, size(mask, 2)))
    end
end

pool_weights(x) = nothing
function pool_weights(x::TopkInput)
    Flux.ChainRulesCore.ignore_derivatives() do
        mask = pad_mask(x)
        isnothing(mask) ? nothing : _like(x, reshape(Float32.(mask) ./ Float32.(permutedims(x.len)), 1, size(mask)...))
    end
end

const RANK_SHUFFLE_SEED = 100_000   # per-sample permutations of the rank controls: Xoshiro(RANK_SHUFFLE_SEED + sample index)

# primary token set of an input: etf -> panel (hvg), rtf -> topk (Geneformer); the other two cells are the later 2x2 controls
primary_tokens(input::AbstractString) = input == "rtf" ? "topk" : "panel"

# token set of a transformer config: tokens = panel | topk; default the input's primary set
function token_set(cfg::AbstractDict)
    kind = get(cfg, "tokens", primary_tokens(get(cfg, "input", "etf")))
    kind in ("panel", "topk") || error("tokens must be panel or topk, got $kind")
    return kind
end

# top-k selection rule of a config: median (x / train median, Geneformer; default) or raw (raw x); only for top-k tokens / features
topk_rule(cfg::AbstractDict) = check_topk_rule(get(cfg, "topk_rule", "median"))

# token-set label of result rows: topkraw for top-k tokens / features with topk_rule = raw
token_label(kind::AbstractString, cfg::AbstractDict) = kind == "topk" && topk_rule(cfg) == "raw" ? "topkraw" : String(kind)

# arm name: input, plus the token set when it is not the input's primary one (topkraw for topk_rule = raw),
# plus _shuf for the rank-shuffle control
function arm_name(cfg::AbstractDict)
    input = cfg["input"]
    kind = token_set(cfg)
    raw = kind == "topk" && topk_rule(cfg) == "raw"
    return input *
           (kind == primary_tokens(input) && !raw ? "" : "_" * kind * (raw ? "raw" : "")) *
           (get(cfg, "rank_shuffle", false) == true ? "_shuf" : "")
end

# gene table rows and value table rows (RTF) of the encoder: panel G and G; topk all genes and K
function token_dims(tahoe, cfg::AbstractDict)
    if token_set(cfg) == "topk"
        (length(tahoe.full.medians), Int(get(cfg, "top_k", 1024)))
    else
        (n_genes(tahoe), n_genes(tahoe))
    end
end

# data for a config: given data reused (switched to the config's panel, top-k tokens of the config's topk_rule added when
# needed), else loaded; genes = all for all-gene baselines
function cfg_data(cfg::AbstractDict, data = nothing; genes::AbstractString = "panel", topk::Bool = token_set(cfg) == "topk")
    dataset = get(cfg, "dataset", "pb")
    dataset == "sc" && return cell_data(cfg, data; genes, topk)
    dataset == "pb" || error("dataset must be pb or sc, got $dataset")
    isnothing(data) || !is_sc(data) || error("config dataset = pb but the data given holds single cells")
    panel = get(cfg, "panel", "hvg")
    rule = topk_rule(cfg)
    topk || rule == "median" || error("topk_rule = $rule applies to top-k tokens / features only")
    isnothing(data) && return load_data(cfg["data_path"]; genes, panel, topk, topk_rule = rule)
    tahoe = if genes == "all"
        if is_all(data)
            data
        else
            load_data(data.path; genes = "all", panel, topk = !isempty(data.topk.ids), topk_rule = loaded_topk_rule(data))
        end
    else
        panel_data(data; panel)
    end
    topk_tokens = if topk && (isempty(tahoe.topk.ids) || loaded_topk_rule(tahoe) != rule)
        (ids = topk_ids(tahoe, rule), x = topk_values(tahoe, rule), rule = rule)
    else
        tahoe.topk
    end
    # a reload keeps the given data's split (callers may pass a subset split)
    if topk_tokens !== tahoe.topk || tahoe.split !== data.split
        tahoe = TahoeData(
            tahoe.X, tahoe.meta, tahoe.genes, tahoe.medians, tahoe.gene_mean, tahoe.gene_sd, data.split, tahoe.gene_idx,
            tahoe.panel, tahoe.panel_name, tahoe.panels, tahoe.full, topk_tokens, tahoe.path,
        )
    end
    return tahoe
end

# raw input of samples cols: panel genes x samples (log1p values), or their top-k tokens (ids, values);
# rank_shuffle permutes each sample's tokens once (seeded by the sample index)
function raw_input(tahoe, cols, cfg::AbstractDict)
    rank_shuffle = get(cfg, "rank_shuffle", false) == true
    if token_set(cfg) == "panel"
        rank_shuffle && error("rank_shuffle needs tokens = topk")
        return tahoe.X[:, cols]
    end
    rank_shuffle && cfg["input"] != "rtf" && error("rank_shuffle is a control for input = rtf")
    top_k = Int(get(cfg, "top_k", 1024))
    isempty(tahoe.topk.ids) && error("top-k tokens not loaded (load_data(...; topk = true) or cfg_data)")
    loaded_topk_rule(tahoe) == topk_rule(cfg) ||
        error("top-k tokens loaded with topk_rule = $(loaded_topk_rule(tahoe)), config asks $(topk_rule(cfg))")
    size(tahoe.topk.ids, 1) >= top_k || error("top_k $top_k > stored top-k $(size(tahoe.topk.ids, 1))")
    ids = tahoe.topk.ids[1:top_k, cols]
    vals = tahoe.topk.x[1:top_k, cols]
    len = topk_len(tahoe, cols, top_k)
    rank_shuffle && shuffle_tokens!(ids, vals, len, is_sc(tahoe) ? tahoe.meta.cell[cols] : cols)
    return TopkInput(ids, vals, len)
end

# real top-k tokens of samples cols at top_k (single cells with fewer detected genes are padded); nothing = no padding stored
function topk_len(tahoe, cols, top_k::Integer)
    len = get(tahoe.topk, :len, nothing)
    isnothing(len) ? nothing : min.(len[cols], Int32(top_k))
end

# rank-shuffle control: each sample's real tokens permuted once, seeded by the sample id
function shuffle_tokens!(token_ids::AbstractMatrix, token_vals::AbstractMatrix, len, sample_ids)
    for (j, s) in enumerate(sample_ids)
        n_real = isnothing(len) ? size(token_ids, 1) : Int(len[j])
        perm = randperm(Xoshiro(RANK_SHUFFLE_SEED + s), n_real)
        token_ids[1:n_real, j] = token_ids[perm, j]
        token_vals[1:n_real, j] = token_vals[perm, j]
    end
    return token_ids, token_vals
end

# topk model input: ETF values (raw, or z of each token's own gene), RTF the rank positions 1..K
function model_input(::ETF, X::TopkInput, tahoe, cfg::AbstractDict)
    TopkInput(X.ids, topk_scale(X, tahoe, get(cfg, "etf_scale", "raw")), X.len)
end
function model_input(::RTF, X::TopkInput, tahoe, cfg::AbstractDict)
    TopkInput(X.ids, repeat(Int32.(1:size(X, 1)), 1, size(X, 2)), X.len)
end

function topk_scale(X::TopkInput, tahoe, how::AbstractString)
    how == "raw" && return Matrix{Float32}(X.v)
    how == "gene" || error("etf_scale for topk tokens must be raw or gene, got $how")
    return clamp.((X.v .- tahoe.full.gene_mean[X.ids]) ./ tahoe.full.gene_sd[X.ids], -10f0, 10f0)
end

# token helpers: number of tokens, the values fed to the ETF value channel, each token's rank (topk: its slot)
# and gene (panel: nothing = token t is gene t)
n_tokens(X) = size(X, 1)
token_values(X::AbstractMatrix) = X
token_values(X::TopkInput) = X.v
token_ranks(X::AbstractMatrix, tahoe) = gene_ranks(X, tahoe.medians)
token_ranks(X::TopkInput, tahoe) = repeat(Int32.(1:size(X, 1)), 1, size(X, 2))
token_genes(X::AbstractMatrix) = nothing
token_genes(X::TopkInput) = X.ids

# topk rank baseline features F (genes x samples): (K + 1 - r) / K for the sample's gene at rank r, 0 elsewhere;
# set = 1 for every top-k gene; shuffle = the graded values permuted inside the set
function topk_features(ids::AbstractMatrix{<:Integer}, num_genes::Integer, cols::AbstractVector{<:Integer};
                       feat::AbstractString = "graded", len = nothing)
    feat in ("graded", "set", "shuffle") || error("rank_feat must be graded, set or shuffle, got $feat")
    top_k, n_samples = size(ids)
    F = zeros(Float32, num_genes, n_samples)
    for j in 1:n_samples
        n_real = isnothing(len) ? top_k : Int(len[j])   # padded samples: only their real tokens
        perm = feat == "shuffle" ? randperm(Xoshiro(RANK_SHUFFLE_SEED + cols[j]), n_real) : (1:n_real)
        for r in 1:n_real
            F[ids[perm[r], j], j] = feat == "set" ? 1f0 : Float32((top_k + 1 - r) / top_k)
        end
    end
    return F
end

# topk expression baseline features F (genes x samples): each top-k token's value at its gene row, 0 elsewhere
function topk_value_features(ids::AbstractMatrix{<:Integer}, x::AbstractMatrix{<:Real}, num_genes::Integer; len = nothing)
    F = zeros(Float32, num_genes, size(ids, 2))
    for j in axes(ids, 2), r in 1:(isnothing(len) ? size(ids, 1) : Int(len[j]))
        F[ids[r, j], j] = x[r, j]
    end
    return F
end

# panel / all-gene rank controls on rank features F of raw X: graded = F, set = detected-gene indicator,
# shuffle = F permuted among each sample's detected genes
function rank_control(F::AbstractMatrix, X::AbstractMatrix, cols::AbstractVector{<:Integer}, feat::AbstractString)
    feat == "graded" && return F
    feat == "set" && return Float32.(X .> 0)
    feat == "shuffle" || error("rank_feat must be graded, set or shuffle, got $feat")
    shuffled = copy(F)
    for j in axes(F, 2)
        detected = findall(>(0), view(X, :, j))
        perm = randperm(Xoshiro(RANK_SHUFFLE_SEED + cols[j]), length(detected))
        shuffled[detected, j] = F[detected[perm], j]
    end
    return shuffled
end

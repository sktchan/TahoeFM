# encoder shared by ETF and RTF: token = value channel (ETF Dense(1 => D), RTF rank table) + gene embedding; a mask vector
# replaces a hidden channel; panel or topk tokens

struct Encoder{V,E,M<:AbstractVector,O<:Flux.Dropout,T<:Flux.Chain,F}
    value::V
    gene::E
    mask::M
    dropout::O
    layers::T
    final::F     # LayerNorm on the last layer output (norm = pre_final), else nothing
end
Flux.@layer Encoder

# n_genes = gene table rows (panel G, topk all genes); n_ranks = RTF rank table rows (panel G, topk K)
function Encoder(input::Input; n_genes::Int, n_ranks::Int = n_genes, embed_dim::Int = 128, hidden_dim::Int = 128,
                 n_heads::Int = 2, n_layers::Int = 2, drop_prob::Float64 = 0.1, norm::AbstractString = "pre")
    norm in ("pre", "pre_final", "post") || error("norm must be pre, pre_final or post, got $norm")
    # value channel: ETF projects each expression value to embed_dim, RTF looks up each rank in a table
    value = if input isa ETF
        Flux.Dense(1 => embed_dim)
    else
        Flux.Embedding(n_ranks => embed_dim)
    end
    layers = Flux.Chain([
        Transf(embed_dim, hidden_dim; n_heads, dropout_prob=drop_prob, post=(norm == "post"))
        for _ in 1:n_layers
    ]...)
    # mask scale as the original models: ETF mask_emb 0.02 randn, RTF spare embedding row randn
    mask = input isa ETF ? randn(Float32, embed_dim) .* 0.02f0 : randn(Float32, embed_dim)
    return Encoder(
        value, Flux.Embedding(n_genes => embed_dim), mask, Flux.Dropout(drop_prob), layers,
        norm == "pre_final" ? Flux.LayerNorm(embed_dim) : nothing,
    )
end

embed_dim(enc::Encoder) = length(enc.mask)
n_genes(enc::Encoder) = size(enc.gene.weight, 2)

# gene ids 1:G (the rows of x), on the device of x
_gids(x) = Flux.ChainRulesCore.ignore_derivatives(
    () -> x isa CuArray ? cu(Int32.(1:size(x, 1))) : Int32.(1:size(x, 1))
)
# hide mask (G x B) as 1 x G x B on the device of x, to broadcast over the embedding dim
_hide3(x, hide) = Flux.ChainRulesCore.ignore_derivatives(
    () -> reshape(x isa CuArray ? CuArray(hide) : Array(hide), 1, size(hide)...)
)

value_channel(enc::Encoder, x::AbstractMatrix{<:AbstractFloat}) = enc.value(reshape(x, 1, size(x)...))
value_channel(enc::Encoder, r::AbstractMatrix{<:Integer}) = enc.value(r)
gene_channel(enc::Encoder, x) = enc.gene(_gids(x))
# topk tokens: gene channel from each token's gene id, value channel from its value / rank position
value_channel(enc::Encoder, x::TopkInput) = value_channel(enc, x.v)
gene_channel(enc::Encoder, x::TopkInput) = enc.gene(x.ids)
_hide3(x::TopkInput, hide) = _hide3(x.ids, hide)

tokens(enc::Encoder, x) = value_channel(enc, x) .+ gene_channel(enc, x)

# hide = Bool G x B (true = hidden); :value hides the value and keeps the gene, :gene hides the gene and keeps the value
function tokens(enc::Encoder, x, hide::AbstractMatrix{Bool}, what::Symbol = :value)
    if what == :value
        ifelse.(_hide3(x, hide), enc.mask, value_channel(enc, x)) .+ gene_channel(enc, x)
    else
        value_channel(enc, x) .+ ifelse.(_hide3(x, hide), enc.mask, gene_channel(enc, x))
    end
end

# dropout + blocks (+ final LayerNorm); returns all block outputs when states = true (last = encoder output); mask =
# attention mask of padded tokens
function run_layers(enc::Encoder, h0; states::Bool = false, mask = nothing)
    h = enc.dropout(h0)
    outputs = states ? [h0] : nothing
    for layer in enc.layers.layers
        h = layer(h, mask)
        states && push!(outputs, h)
    end
    if !isnothing(enc.final)
        h = enc.final(h)
        states && (outputs[end] = h)
    end
    return states ? outputs : h
end

encode(enc::Encoder, x) = run_layers(enc, tokens(enc, x); mask = attn_mask(x))
encode(enc::Encoder, x, hide, what::Symbol = :value) = run_layers(enc, tokens(enc, x, hide, what); mask = attn_mask(x))
# every block output (h0..hL) of the unmasked input
token_layers(enc::Encoder, x) = run_layers(enc, tokens(enc, x); states = true, mask = attn_mask(x))
# mean-pooled encoder output (real tokens only)
pooled(enc::Encoder, x) = meanpool(encode(enc, x), pool_weights(x))

# inits (cpu, before moving to the gpu); dedicated rngs so ETF and RTF get the same vectors at the same seed

# mask vector 0.02 randn
function init_mask!(enc::Encoder; seed::Int = 1)
    enc.mask .= randn(MersenneTwister(seed + 2001), Float32, length(enc.mask)) .* 0.02f0
    return enc
end

# RTF rank table linear in rank: table[:, r] = w * z_r, z_r = -(r - (G+1)/2) / sd(1:G), rank 1 largest (D x G table)
function rank_init_lin!(enc::Encoder; seed::Int = 1)
    D, G = size(enc.value.weight)
    w = vec(Flux.glorot_uniform(MersenneTwister(seed + 2002), D, 1))
    enc.value.weight .= w * Float32.(-((1:G) .- (G + 1) / 2) ./ std(1:G))'
    return enc
end

# tok_norm: gene table and mask at norm ~1, ETF value projection acts on globally standardised x
function tok_norm!(enc::Encoder; x_mean::Real = 0, x_sd::Real = 1)
    enc.gene.weight .*= 1f0 / sqrt(Float32(size(enc.gene.weight, 1)))
    enc.mask ./= sqrt(sum(abs2, enc.mask))
    if enc.value isa Flux.Dense
        enc.value.weight ./= Float32(x_sd)
        enc.value.bias .-= vec(enc.value.weight) .* Float32(x_mean)
    end
    return enc
end

# init schemes: :default (original models) or :tok_norm (erecon, lrecon)
function init_encoder!(enc::Encoder, scheme::Symbol; seed::Int = 1, x_mean::Real = 0, x_sd::Real = 1)
    scheme == :default && return enc
    scheme == :tok_norm || error("unknown init scheme $scheme")
    init_mask!(enc; seed)
    enc.value isa Flux.Embedding && rank_init_lin!(enc; seed)
    return tok_norm!(enc; x_mean, x_sd)
end

# mean column norms of the gene and value channels and the mask (init health)
function channel_norms(enc::Encoder, x)
    mean_col_norm(A) = mean(sqrt.(vec(sum(abs2, reshape(Array(A), size(A, 1), :), dims=1))))
    return (
        gene = mean_col_norm(gene_channel(enc, x)),
        value = mean_col_norm(value_channel(enc, x)),
        mask = sqrt(sum(abs2, Array(enc.mask))),
    )
end

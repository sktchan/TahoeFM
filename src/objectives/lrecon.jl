# lrecon: hide values of a fraction of genes; predict an EMA teacher's normalized, layer-averaged states of those tokens
# (cosine loss)

struct LRecon <: Objective
    mask_ratio::Float64
    tau::Float32
    centre::Base.RefValue{Any}   # topk: running per-gene means of the teacher states (GeneCentre), set by pretrain; panel: unused
    topk_norm::Symbol            # topk target: :gene (gene centre, default) or :slot (panel norm per rank slot; the reviewed
                                 # shortcut, ablation only)
end
function LRecon(mask_ratio::Real, tau::Real; topk_norm = :gene)
    Symbol(topk_norm) in (:gene, :slot) || error("lrecon_topk_norm must be gene or slot, got $topk_norm")
    return LRecon(Float64(mask_ratio), Float32(tau), Ref{Any}(nothing), Symbol(topk_norm))
end

uses_teacher(::LRecon) = true
make_heads(::LRecon, D::Int, H::Int, G::Int) = (dec = latent_head(D, H),)

function targets(::LRecon, ::Input, Xraw, xin, hide::AbstractMatrix{Bool}, ctx)
    return (idx = findall(vec(hide)),)
end

# per-sample token-mean removal, then batch z per (feature, gene) (panel tokens)
function _dbl(h)
    centred = h .- mean(h, dims=2)
    return (centred .- mean(centred, dims=3)) ./ (std(centred, dims=3) .+ 1f-6)
end

# layer-averaged normalised teacher states (D x G x B); the per-slot batch norm has no padded form
function teacher_targets(teacher::Encoder, x)
    isnothing(pad_len(x)) || error("lrecon_topk_norm = slot is not built for padded tokens (use gene)")
    layer_states = token_layers(teacher, x)
    return sum(_dbl, layer_states) ./ Float32(length(layer_states))
end

# topk tokens: every sample has its own genes, so the per-gene mean comes from a running buffer; per layer: per-sample mean
# removal, minus the running mean of the token's gene (D x n_ids, train batches only), then one sd per feature over the
# batch (no second per-sample mean removal: it re-adds a gene-set offset that a gene-id lookup predicts,
# logs/port_fix/s1_proto3)
struct GeneCentre{A<:AbstractMatrix,V<:AbstractVector}
    mean::Vector{A}      # per layer state (h0..hL), D x n_ids
    count::V             # decayed token count per gene
    momentum::Float32    # per update (batch)
end
const LRECON_MOMENTUM = 0.99f0   # per-batch decay of the per-gene means (~100 batches; the teacher's EMA moves on ~2000 steps)
const LRECON_WARM = 2000         # train PBs that fill the per-gene means before step 0

# per-sample token-mean removal
_scent(h) = h .- mean(h, dims=2)
function _gene_dbl(h, gene_means, ids)
    centred = _scent(h) .- NNlib.gather(gene_means, ids)
    return centred ./ (std(centred, dims=(2, 3)) .+ 1f-6)
end
# padded tokens (w = pool weights, 1 / len on real tokens, 0 on padding): token mean and batch sd over the real tokens only
_scent(h, ::Nothing) = _scent(h)
_scent(h, w) = h .- sum(h .* w, dims=2)
_gene_dbl(h, gene_means, ids, ::Nothing) = _gene_dbl(h, gene_means, ids)
function _gene_dbl(h, gene_means, ids, w)
    centred = _scent(h, w) .- NNlib.gather(gene_means, ids)
    is_real = Float32.(w .> 0)
    n_real = sum(is_real)
    feat_mean = sum(centred .* is_real, dims=(2, 3)) ./ n_real
    sd = sqrt.(sum(abs2.((centred .- feat_mean) .* is_real), dims=(2, 3)) ./ (n_real - 1))
    return centred ./ (sd .+ 1f-6)
end
function teacher_targets(teacher::Encoder, x::TopkInput, centre::GeneCentre)
    layer_states = token_layers(teacher, x)
    w = pool_weights(x)
    return sum(_gene_dbl(h, gene_means, x.ids, w) for (h, gene_means) in zip(layer_states, centre.mean)) ./ Float32(length(layer_states))
end

# fresh (empty) gene centre for an encoder with n_ids gene rows, on the encoder's device
function init_centre!(o::LRecon, teacher::Encoder, n_ids::Int; momentum::Real = LRECON_MOMENTUM)
    D = embed_dim(teacher)
    n_states = length(teacher.layers.layers) + 1   # h0..hL
    zeros_dev(dims...) = dev(zeros(Float32, dims...))
    o.centre[] = GeneCentre([zeros_dev(D, n_ids) for _ in 1:n_states], zeros_dev(n_ids), Float32(momentum))
    return o
end

# decayed running mean per gene: count <- m count + n, mean += n / count x (batch mean - mean); genes absent from the
# batch keep their mean; w = pool weights of padded tokens (padding counts for no gene), nothing = every token is real
function update_centre!(centre::GeneCentre, layer_states, ids, w = nothing)
    gene_ids = vec(ids)
    token_weight = isnothing(w) ? fill!(similar(centre.count, length(gene_ids)), 1f0) : vec(Float32.(w .> 0))
    n_batch = NNlib.scatter(+, token_weight, gene_ids; dstsize=size(centre.count))   # tokens of each gene in the batch
    centre.count .= centre.momentum .* centre.count .+ n_batch
    rate = n_batch ./ max.(centre.count, 1f-12)
    for (gene_means, h) in zip(centre.mean, layer_states)
        centred = reshape(_scent(h, w), size(h, 1), :)
        isnothing(w) || (centred = centred .* token_weight')
        batch_sum = NNlib.scatter(+, centred, gene_ids; dstsize=size(gene_means))
        gene_means .+= rate' .* (batch_sum ./ max.(n_batch, 1f0)' .- gene_means)
    end
    return centre
end
function update_centre!(o::LRecon, teacher::Encoder, x::TopkInput)
    update_centre!(o.centre[], token_layers(teacher, x), x.ids, pool_weights(x))
    return o
end

# topk: teacher targets of the hidden tokens computed once with the gene centre (update = true: training batches update
# it first)
function prepare_targets(o::LRecon, teacher, x::TopkInput, tgt; update::Bool = false)
    if o.topk_norm == :slot
        return merge(tgt, (
            Y = Flux.ChainRulesCore.ignore_derivatives(() -> hidden_tokens(teacher_targets(teacher, x), tgt.idx)),
        ))
    end
    isnothing(o.centre[]) && error("lrecon with topk tokens needs a gene centre (init_centre!)")
    Y = Flux.ChainRulesCore.ignore_derivatives() do
        update && update_centre!(o, teacher, x)
        hidden_tokens(teacher_targets(teacher, x, o.centre[]), tgt.idx)
    end
    return merge(tgt, (Y = Y,))
end

# a gene centre estimated with a frozen encoder on model inputs X (topk), batches of bs
function fresh_centre(enc::Encoder, X::TopkInput; bs::Int = 100)
    enc_dev = eval_device(enc)
    lrecon = init_centre!(LRecon(0.0, 1f0), enc_dev, n_genes(enc_dev))
    for cols in Iterators.partition(1:size(X, 2), bs)
        update_centre!(lrecon, enc_dev, dev(X[:, cols]))
    end
    return lrecon.centre[]
end

# gene centre for a checkpoint's extra (cpu arrays), and back
centre_extra(::Objective) = Dict{String,Any}()
function centre_extra(o::LRecon)
    if isnothing(o.centre[])
        return Dict{String,Any}()
    else
        return Dict{String,Any}(
            "gene_centre" => [Array(gene_means) for gene_means in o.centre[].mean],
            "gene_centre_count" => Array(o.centre[].count),
            "gene_centre_momentum" => o.centre[].momentum,
        )
    end
end
function centre_from_extra(extra)
    if haskey(extra, "gene_centre")
        return GeneCentre(map(dev, extra["gene_centre"]), dev(extra["gene_centre_count"]), Float32(extra["gene_centre_momentum"]))
    else
        return nothing
    end
end

# mean over columns of 1 - cos(a, b)
_cos_loss(a, b) = mean(
    1f0 .- sum(a .* b, dims=1) ./ (sqrt.(sum(a .^ 2, dims=1)) .* sqrt.(sum(b .^ 2, dims=1)) .+ 1f-6)
)

# hidden-token targets: prepared ones (topk), else the panel targets computed here (as LincsFM)
lrecon_Y(teacher, x, tgt) = haskey(tgt, :Y) ? tgt.Y :
    Flux.ChainRulesCore.ignore_derivatives(() -> hidden_tokens(teacher_targets(teacher, x), tgt.idx))
lrecon_Y(teacher, x::TopkInput, tgt) = haskey(tgt, :Y) ? tgt.Y : error("lrecon with topk tokens: targets come from prepare_targets")

function pretext_loss(o::LRecon, input::Input, model, x, hide, tgt; teacher = nothing)
    target_states = lrecon_Y(teacher, x, tgt)
    h = encode(model.encoder, x, hide, :value)
    return _cos_loss(model.heads.dec(hidden_tokens(h, tgt.idx)), target_states)
end

trivial_loss(::LRecon, ctx) = 1.0   # cosine loss of an unrelated direction

# teacher <- tau * teacher + (1 - tau) * student
function ema_update!(teacher::Encoder, student::Encoder, tau::Float32)
    for (p_teacher, p_student) in zip(Flux.trainables(teacher), Flux.trainables(student))
        @. p_teacher = tau * p_teacher + (1f0 - tau) * p_student
    end
    return teacher
end

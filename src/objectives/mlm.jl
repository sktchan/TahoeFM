# mlm: ETF hides the value and predicts the gene's rank; RTF hides the gene and predicts which gene it is (topk: among all
# genes)

struct MLM <: Objective
    mask_ratio::Float64
end

init_scheme(::MLM) = :default
hide_what(::MLM, ::RTF) = :gene
make_heads(::MLM, D::Int, H::Int, G::Int) = (cls = class_head(D, G),)

# class of each hidden token (cpu): ETF = rank of the gene, RTF = gene id
function targets(::MLM, input::Input, Xraw, xin, hide::AbstractMatrix{Bool}, ctx)
    idx = findall(vec(hide))
    y = if input isa ETF
        vec(gene_ranks(Xraw, ctx.medians))[idx]   # rank of each hidden gene
    else
        mod1.(idx, size(hide, 1))                 # gene id of each hidden token
    end
    return (idx = idx, y = Int32.(y))
end

# topk tokens: ETF = the token's rank (its slot), RTF = its gene id among all genes
function targets(::MLM, input::Input, Xraw::TopkInput, xin, hide::AbstractMatrix{Bool}, ctx)
    idx = findall(vec(hide))
    y = input isa ETF ? mod1.(idx, size(hide, 1)) : vec(Xraw.ids)[idx]
    return (idx = idx, y = Int32.(y))
end

# classes of the mlm head: G (ranks or panel genes), or every gene for topk RTF
mlm_classes(input::Input, ctx) = get(ctx, :topk, false) && input isa RTF ? ctx.n_ids : ctx.G

# cross-entropy without a one-hot matrix (= Flux.logitcrossentropy up to rounding): logsumexp minus the target logit
# linear index of (y[i], i) in the logits
_target_lin(logits, y) = Flux.ChainRulesCore.ignore_derivatives(() -> y .+ size(logits, 1) .* (0:length(y)-1))
token_ce(logits::AbstractMatrix, y::AbstractVector{<:Integer}) =
    vec(logsumexp(logits; dims=1)) .- NNlib.gather(vec(logits), _target_lin(logits, y))
class_ce(logits::AbstractMatrix, y::AbstractVector{<:Integer}) = mean(token_ce(logits, y))

# gradient of class_ce in one classes x tokens buffer: (softmax - onehot) / n, built in place
function Flux.ChainRulesCore.rrule(::typeof(class_ce), logits::AbstractMatrix, y::AbstractVector{<:Integer})
    lse = logsumexp(logits; dims=1)
    target_idx = _target_lin(logits, y)
    n = length(y)
    loss = mean(vec(lse) .- NNlib.gather(vec(logits), target_idx))
    function class_ce_pullback(dloss)
        grad = exp.(logits .- lse)                                              # softmax
        NNlib.scatter!(+, vec(grad), fill!(similar(lse, n), -1), target_idx)   # minus the one-hot
        grad .*= Flux.ChainRulesCore.unthunk(dloss) / n
        return Flux.ChainRulesCore.NoTangent(), grad, Flux.ChainRulesCore.NoTangent()
    end
    return loss, class_ce_pullback
end

function pretext_loss(o::MLM, input::Input, model, x, hide, tgt; teacher = nothing)
    h = encode(model.encoder, x, hide, hide_what(o, input))
    logits = model.heads.cls(hidden_tokens(h, tgt.idx))
    return class_ce(logits, tgt.y)
end

# trivial: uniform over the classes; topk RTF: the per-slot gene prior of the train top-k sets on the val masks
# (ctx.slot_ce, no context)
trivial_loss(::MLM, ctx) =
    get(ctx, :topk, false) && ctx.input isa RTF ? ctx.slot_ce : log(Float64(mlm_classes(ctx.input, ctx)))
# second logged trivial (topk RTF: the uniform log n_classes), else NaN
trivial_alt(::MLM, ctx) = get(ctx, :topk, false) && ctx.input isa RTF ? log(Float64(mlm_classes(ctx.input, ctx))) : NaN

# log p(gene | slot) from the train top-k ids (n_ids x K): gene counts per slot pooled over `window` neighbouring slots,
# add-a smoothing
function slot_prior(ids::AbstractMatrix{<:Integer}, n_ids::Int; window::Int = 8, a::Float64 = 0.01, len = nothing)
    K = size(ids, 1)
    slot_counts = zeros(Float64, n_ids, K)
    for j in axes(ids, 2), r in 1:(isnothing(len) ? K : Int(len[j]))
        slot_counts[ids[r, j], r] += 1
    end
    cum_counts = cumsum(slot_counts; dims=2)
    logp = zeros(Float32, n_ids, K)
    for r in 1:K
        # window of slots lo:hi around r
        lo = max(1, r - window ÷ 2)
        hi = min(K, lo + window - 1)
        window_counts = (cum_counts[:, hi] .- (lo > 1 ? cum_counts[:, lo-1] : 0.0)) ./ (hi - lo + 1)
        logp[:, r] .= Float32.(log.((window_counts .+ a) ./ (sum(window_counts) + a * n_ids)))
    end
    return logp
end

# mean of -log p(gene | slot) over the hidden tokens of the masks hide on topk inputs X (the no-context trivial of topk
# RTF mlm)
function slot_ce(logp::AbstractMatrix, X::TopkInput, hide::AbstractMatrix{Bool})
    idx = findall(vec(hide))
    return -mean(Float64(logp[vec(X.ids)[i], mod1(i, size(hide, 1))]) for i in idx)
end

topk_trivials(o::MLM, input::RTF, Xtr::TopkInput, Xva::TopkInput, xin_va, hide, ctx) =
    (slot_ce = slot_ce(slot_prior(Xtr.ids, ctx.n_ids; len = pad_len(Xtr)), Xva, hide),)

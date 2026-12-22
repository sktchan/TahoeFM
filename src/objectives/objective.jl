# pretraining objectives: each defines its corruption, target, head and loss; one training loop (train/pretrain.jl)

abstract type Objective end

# defaults for every objective (overridden by the objective or the config)
init_scheme(::Objective) = :tok_norm
hide_what(::Objective, ::Input) = :value
uses_teacher(::Objective) = false
trivial_alt(::Objective, ctx) = NaN   # second logged trivial (topk: the old uniform / predict-zero value)
# extra ctx fields of the topk trivials, from the train inputs Xtr and the fixed val inputs / masks (none by default)
topk_trivials(::Objective, input::Input, Xtr, Xva, xin_va, hide, ctx) = (;)
# targets that need the teacher (lrecon topk: per-gene centring; update = true also updates the running means, training
# only)
prepare_targets(::Objective, teacher, x, tgt; update::Bool = false) = tgt

# hidden tokens: n_hidden = ceil(n_rows * ratio) per column (rows = genes or top-k slots), one randperm per column;
# true = hidden
function hide_mask(n_rows::Int, batch_size::Int, ratio::Real, rng::AbstractRNG)
    n_hidden = ceil(Int, n_rows * ratio)
    hide = falses(n_rows, batch_size)
    for b in 1:batch_size
        @inbounds for g in view(randperm(rng, n_rows), 1:n_hidden)
            hide[g, b] = true
        end
    end
    return hide
end

# padded tokens: n_hidden = ceil(len * ratio) of each column's real tokens (same draws as above when len = n_rows)
function hide_mask(n_rows::Int, batch_size::Int, ratio::Real, rng::AbstractRNG, len::AbstractVector{<:Integer})
    hide = falses(n_rows, batch_size)
    for b in 1:batch_size
        n_real = Int(len[b])
        n_hidden = ceil(Int, n_real * ratio)
        @inbounds for g in view(randperm(rng, n_real), 1:n_hidden)
            hide[g, b] = true
        end
    end
    return hide
end
hide_mask(n_rows::Int, batch_size::Int, ratio::Real, rng::AbstractRNG, ::Nothing) = hide_mask(n_rows, batch_size, ratio, rng)

# gather the hidden tokens: D x (number hidden)
hidden_tokens(h, idx) = reshape(h, size(h, 1), :)[:, idx]

function objective_from(cfg::Dict)
    name = cfg["objective"]
    ratio = Float64(cfg["mask_ratio"])
    name == "mlm" && return MLM(ratio)
    if name == "erecon"
        target = Symbol(get(cfg, "erecon_target", "z"))
        target in (:z, :raw) || error("erecon_target must be z or raw, got $target")
        return ERecon(ratio, Float32(get(cfg, "z_clip", TOPK_Z_CLIP)), target)
    end
    name == "lrecon" && return LRecon(ratio, Float32(cfg["ema_decay"]); topk_norm = get(cfg, "lrecon_topk_norm", "gene"))
    error("unknown objective $name (mlm, erecon, lrecon)")
end

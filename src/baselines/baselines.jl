# no-pretraining baselines: e* = expression, r* = rank features; log = logistic regression, mlp = relu MLP, lda = shrinkage LDA

include("logistic.jl")
include("mlp.jl")
include("trivial.jl")
include("linear_lvl3.jl")

_flag(x) = x isa Bool ? x : x != 0

function baseline_input_name(model::AbstractString)
    if model[1] == 'e'
        "etf"
    elseif model[1] == 'r'
        "rtf"
    else
        error("unknown baseline $model")
    end
end

# gene set of a baseline: genes = panel | all | topk; default the primary set of the matching transformer input
# (expression panel, rank topk)
baseline_genes(cfg::Dict) = get(cfg, "genes", primary_tokens(baseline_input_name(cfg["model"])))

# name suffix of the position control: _posproj (project, the default) or _pos (subtract, the original rows)
function pos_suffix(cfg::Dict)
    pos_mode = pos_method(get(cfg, "pos_correct", false))
    if isnothing(pos_mode)
        return ""
    elseif pos_mode == "subtract"
        return "_pos"
    else
        return "_posproj"
    end
end

# name: model, _z, then the gene set (topkraw for topk_rule = raw) / rank control / position correction when not the
# primary setting, _wh when whitened, then the level
function baseline_name(cfg::Dict)
    model = cfg["model"]
    genes = baseline_genes(cfg)
    rank_feat = get(cfg, "rank_feat", "graded")
    raw = genes == "topk" && topk_rule(cfg) == "raw"
    suffix = (genes == primary_tokens(baseline_input_name(model)) && !raw ? "" : "_$genes" * (raw ? "raw" : "")) *
             (rank_feat == "graded" ? "" : "_$rank_feat") *
             pos_suffix(cfg) *
             (haskey(cfg, "whiten") ? "_wh" : "")
    return "$(model)$(model[1] == 'e' && _flag(get(cfg, "standardize", false)) ? "_z" : "")$(suffix)_$(cfg["level"])"
end

# data a baseline needs: all genes for genes = all, the top-k tokens for genes = topk, else the panel
function baseline_data(cfg::Dict, data)
    genes = baseline_genes(cfg)
    return cfg_data(cfg, data; genes = genes == "all" ? "all" : "panel", topk = genes == "topk")
end

# train / val / test / reloc inputs: rank features (panel, all genes or top-k; graded, set or shuffle), or expression
# z-scored per gene with the stored train mean/sd (as ETF A) and clipped to +-clip (0 = no clip);
# expression on top-k genes: each sample's top-k values at their gene rows (0 elsewhere, 19020 dims), z-scored per
# feature with its train-column mean / sd; pos_correct removes the plate-position effect (src/eval/position.jl)
function baseline_inputs(tahoe::TahoeData, idx, splits, model::AbstractString, cfg::Dict)
    genes = baseline_genes(cfg)
    rank_feat = get(cfg, "rank_feat", "graded")
    genes in ("panel", "all", "topk") || error("genes must be panel, all or topk, got $genes")
    (genes == "all") == is_all(tahoe) || error("baseline genes = $genes but the data holds $(is_all(tahoe) ? "all genes" : "a panel")")
    model[1] == 'e' && rank_feat != "graded" && error("expression baselines take no rank_feat")
    is_sc(tahoe) && return cell_baseline_inputs(tahoe, idx, splits, model, cfg)
    aux = (;)   # train mean / sd of standardised top-k values, for stream_features
    if model[1] == 'r' && genes == "topk"
        top_k = Int(get(cfg, "top_k", 1024))
        X = topk_features(tahoe.topk.ids[1:top_k, idx], length(tahoe.full.medians), idx;
                          feat = rank_feat, len = topk_len(tahoe, idx, top_k))
        info = "top-$top_k rank features ($rank_feat, topk_rule $(loaded_topk_rule(tahoe)))"
    elseif genes == "topk"
        top_k = Int(get(cfg, "top_k", 1024))
        clip = Float32(get(cfg, "clip", 10))
        X = topk_value_features(tahoe.topk.ids[1:top_k, idx], tahoe.topk.x[1:top_k, idx], length(tahoe.full.medians);
                                len = topk_len(tahoe, idx, top_k))
        info = "top-$top_k values (topk_rule $(loaded_topk_rule(tahoe)))"
        if _flag(get(cfg, "standardize", false))
            X_train = X[:, splits.train]
            mu = vec(mean(X_train, dims=2))
            sd = vec(std(X_train, dims=2))
            sd[sd .== 0] .= 1f0
            X_train = nothing
            aux = (mu = mu, sd = sd)
            X = (X .- mu) ./ sd
            frac = mean(abs.(X[:, splits.train]) .> clip)
            if clip > 0
                X = clamp.(X, -clip, clip)
            end
            info *= @sprintf(", z-scored per feature on train, clip %g (%.4f%% of train values)", clip, 100 * (clip > 0 ? frac : 0.0))
        end
    elseif model[1] == 'r'
        X = tahoe.X[:, idx]
        X = rank_control(rank_features(gene_ranks(X, tahoe.medians), X), X, idx, rank_feat)
        info = "rank features ($genes, $rank_feat)"
    elseif _flag(get(cfg, "standardize", false))
        X = tahoe.X[:, idx]
        clip = Float32(get(cfg, "clip", 10))
        X = (X .- tahoe.gene_mean) ./ tahoe.gene_sd
        frac = mean(abs.(X[:, splits.train]) .> clip)
        if clip > 0
            X = clamp.(X, -clip, clip)
        end
        info = @sprintf("z-scored (%s), clip %g (%.4f%% of train values)", genes, clip, 100 * (clip > 0 ? frac : 0.0))
    else
        X = tahoe.X[:, idx]
        info = "raw expression ($genes)"
    end
    pos_mode = pos_method(get(cfg, "pos_correct", false))
    if !isnothing(pos_mode)
        X = pos_correct(X, tahoe.meta, idx, splits.train; method = pos_mode)
        info *= ", position-corrected ($pos_mode)"
    end
    return X[:, splits.train], X[:, splits.val], X[:, splits.test], X[:, splits.reloc], info, aux
end

# the same features for raw stream batches (single cells): rank / value features of top-k tokens, rank features or
# z-scores of the panel; aux = baseline_inputs' train mean / sd of the standardised top-k values
function stream_features(tahoe::TahoeData, model::AbstractString, cfg::Dict, raw, aux::NamedTuple)
    genes = baseline_genes(cfg)
    rank_feat = get(cfg, "rank_feat", "graded")
    n_ids = length(tahoe.full.medians)
    use_z = _flag(get(cfg, "standardize", false))
    clip = Float32(get(cfg, "clip", 10))
    rank_feat == "shuffle" &&
        error("rank_feat = shuffle is not built for the cell stream (sc_stream = false trains on the in-memory cells)")
    isnothing(pos_method(get(cfg, "pos_correct", false))) ||
        error("pos_correct is not built for the cell stream (sc_stream = false trains on the in-memory cells)")
    clipped(X) = clip > 0 ? clamp.(X, -clip, clip) : X
    model[1] == 'r' && genes == "topk" && return topk_features(raw.ids, n_ids, 1:size(raw, 2); feat = rank_feat, len = raw.len)
    if genes == "topk"
        X = topk_value_features(raw.ids, raw.v, n_ids; len = raw.len)
        return use_z ? clipped((X .- aux.mu) ./ aux.sd) : X
    end
    model[1] == 'r' && return rank_control(rank_features(gene_ranks(raw, tahoe.medians), raw), raw, 1:size(raw, 2), rank_feat)
    return use_z ? clipped((raw .- tahoe.gene_mean) ./ tahoe.gene_sd) : raw
end

# single cells: the same features built split by split (one dense matrix per split, no copy of all cells); top-k values
# are standardised with the train split's mean / sd
function cell_baseline_inputs(tahoe::TahoeData, idx, splits, model::AbstractString, cfg::Dict)
    input_cfg = merge(cfg, Dict(
        "tokens" => baseline_genes(cfg) == "topk" ? "topk" : "panel", "input" => baseline_input_name(model), "rank_shuffle" => false,
    ))
    raw_of(part) = raw_input(tahoe, idx[part], input_cfg)
    aux = (;)
    if baseline_genes(cfg) == "topk" && model[1] == 'e' && _flag(get(cfg, "standardize", false))
        X_train = stream_features(tahoe, model, merge(cfg, Dict("standardize" => false)), raw_of(splits.train), aux)
        mu = vec(mean(X_train, dims=2))
        sd = vec(std(X_train, dims=2))
        sd[sd .== 0] .= 1f0
        aux = (mu = mu, sd = sd)
        X_train = nothing
    end
    features_of(part) = stream_features(tahoe, model, cfg, raw_of(part), aux)
    return (
        features_of(splits.train), features_of(splits.val), features_of(splits.test), features_of(splits.reloc),
        "$(baseline_genes(cfg)) features of $(model[1] == 'r' ? "ranks" : "expression"), built per split", aux,
    )
end

# train one logistic / MLP baseline with the finetune() loop conventions (train/classify.jl)
function baseline(cfg::Dict; data::Union{Nothing,TahoeData} = nothing)
    cfg["level"] == "lvl3" && return baseline_lvl3(cfg; data)   # regression on the lvl3 index (train/regress.jl)
    set_math!(cfg)
    model_name = cfg["model"]
    level = cfg["level"]
    model_name in ("elda", "rlda") && return lda_baseline(cfg; data)
    model_name in ("elog", "rlog", "emlp", "rmlp") || error("model must be elog, rlog, emlp, rmlp, elda or rlda, got $model_name")
    is_log = endswith(model_name, "log")
    seed = cfg["seed"]
    batch_size = cfg["batch_size"]
    total_steps = cfg["max_steps"]
    lr = Float64(is_log ? get(cfg, "lr", 1e-3) : cfg["lr"])
    drop = Float64(get(cfg, "drop_prob", 0.0))
    weight_decay = Float64(get(cfg, "weight_decay", 0.0))
    cfg = merge(cfg, Dict("lr" => lr, "job_type" => get(cfg, "job_type", "baseline")))
    tahoe = baseline_data(cfg, data)
    idx, y, classes = labels(tahoe, level; reloc = true)
    splits = finetune_split(tahoe, idx)
    n_classes = length(classes)
    X_train, X_val, X_test, X_reloc, info, aux = baseline_inputs(tahoe, idx, splits, model_name, cfg)
    if haskey(cfg, "whiten")
        is_sc(tahoe) && error("whiten is pseudobulk only")
        (X_train, X_val, X_test, X_reloc), whiten_info = lda_whiten(
            X_train, y[splits.train], n_classes, Float64(cfg["whiten"]), (X_train, X_val, X_test, X_reloc),
        )
        info *= whiten_info
    end
    n_in = size(X_train, 1)
    y_train, y_val, y_test = y[splits.train], y[splits.val], y[splits.test]

    # model
    seed_all!(seed)
    if is_log
        model = logistic_model(n_in, n_classes)
        arch = "linear $n_in => $n_classes"
    else
        sizes = mlp_sizes(n_in, n_classes, cfg["n_layers"], get(cfg, "mlp_hidden_dim", 0); shape=get(cfg, "mlp_shape", "const"))
        model = mlp_model(sizes, drop)
        arch = "MLP $(join(sizes, "-"))"
    end
    model = to_device(model)
    opt = Flux.setup(Optimisers.AdamW(lr, (0.9, 0.999), weight_decay), model)

    name = get(cfg, "run_name", baseline_name(cfg))
    dir = run_dir(cfg, "baseline", name)
    cfg = merge(cfg, Dict("wandb_name" => "$(name)_s$(seed)"))
    @printf("baseline %s | %d classes | train %d val %d test %d reloc %d | %s | %s | lr %.3g | dir %s\n",
            name, n_classes, length(y_train), length(y_val), length(y_test), length(splits.reloc), arch, info, lr, dir)

    # loss and gradient of one batch
    function grad(m, x, target)
        loss_grad = Flux.withgradient(m -> Flux.logitcrossentropy(m(x), target), m)
        return (loss_grad.val, loss_grad.grad[1])
    end
    # single cells: train batches from every train cell of the level's classes, as the transformer finetunes
    stream = cell_stream(
        tahoe, cfg; level, seed = seed + 3000, tokens = baseline_genes(cfg) == "topk" ? "topk" : "panel",
        balanced = get(cfg, "balanced", level == "lvl2") == true,
    )
    feed = if isnothing(stream)
        nothing
    else
        batch_size -> begin
            raw, y_batch = next_batch!(stream, batch_size)
            (stream_features(tahoe, model_name, cfg, raw, aux), y_batch)
        end
    end
    result = train_classifier!(
        model, opt, grad, (X_train, y_train, X_val, y_val, X_test, y_test), cfg, n_classes;
        extra = (reloc = (X_reloc, y[splits.reloc]),), feed, groups = is_sc(tahoe) ? pb_groups(tahoe, idx[splits.test]) : nothing,
    )
    return save_classifier_run(
        dir, cfg, result, tahoe, idx, splits, y, classes,
        (name = name, input = baseline_input_name(model_name), tokens = token_label(baseline_genes(cfg), cfg), mode = "baseline",
         objective = model_name),
        NaN,
    )
end

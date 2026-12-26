# end-to-end finetuning on lvl1 (cell line) or lvl2 (drug); mode scratch (T0), random (T1) or pretrained (T2); test, reloc and per-dose accuracy; saves the encoders as checkpoints

function finetune(cfg::Dict; data::Union{Nothing,TahoeData} = nothing)
    cfg["level"] == "lvl3" && return finetune_lvl3(cfg; data)   # regression on the lvl3 index (train/regress.jl)
    set_math!(cfg)
    seed = cfg["seed"]
    batch_size = cfg["batch_size"]
    total_steps = cfg["max_steps"]
    lr = Float64(cfg["lr"])
    mode = cfg["mode"]
    input = parse_input(cfg["input"])
    level = cfg["level"]
    drop = Float64(cfg["drop_prob"])
    micro = get(cfg, "micro_bs", 0)
    # a pretrained / random encoder keeps its pretraining token set, norm and ETF input scaling
    if mode in ("pretrained", "random")
        pt_cfg = ckpt_config(cfg["ckpt"])
        if haskey(cfg, "tokens") && cfg["tokens"] != token_set(pt_cfg)
            error("checkpoint tokens $(token_set(pt_cfg)) != finetune tokens $(cfg["tokens"])")
        end
        if haskey(cfg, "topk_rule") && topk_rule(cfg) != topk_rule(pt_cfg)
            error("checkpoint topk_rule $(topk_rule(pt_cfg)) != finetune topk_rule $(cfg["topk_rule"])")
        end
        # top-k tokens index the same gene rows in both datasets; panel rows do not (each dataset has its own panel genes)
        get(pt_cfg, "dataset", "pb") == get(cfg, "dataset", "pb") || token_set(pt_cfg) == "topk" ||
            error("checkpoint dataset $(get(pt_cfg, "dataset", "pb")) != finetune dataset $(cfg["dataset"]): \
                   panel tokens hold different genes")
        cfg = merge(
            cfg,
            Dict("norm" => get(pt_cfg, "norm", "pre"), "etf_scale" => get(pt_cfg, "etf_scale", "raw")),
            delete!(ckpt_input_cfg(pt_cfg), "input"),
        )
    end
    cfg = merge(cfg, Dict("tokens" => token_set(cfg)))
    tahoe = cfg_data(cfg, data)
    idx, y, classes = labels(tahoe, level; reloc = true)   # train / val / test plus the reloc wells of the same classes
    splits = finetune_split(tahoe, idx)
    n_ids, n_rows = token_dims(tahoe, cfg)   # gene table rows; tokens per sample
    n_classes = length(classes)

    # model; enc_extra = the encoder's init (scheme and input mean / sd), saved with the finetuned checkpoints
    obj_name = "none"
    enc_extra = Dict{String,Any}("init_scheme" => get(cfg, "init", "default"), "x_mean" => 0.0, "x_sd" => 1.0)
    if mode == "scratch"
        seed_all!(seed)
        enc = Encoder(
            input; n_genes=n_ids, n_ranks=n_rows, embed_dim=cfg["embed_dim"], hidden_dim=cfg["hidden_dim"],
            n_heads=cfg["n_heads"], n_layers=cfg["n_layers"], drop_prob=drop, norm=cfg["norm"],
        )
    elseif mode in ("pretrained", "random")
        enc, pt_cfg, enc_extra = load_encoder(cfg["ckpt"]; random=(mode == "random"), init_seed=get(cfg, "init_seed", 0))
        pt_cfg["input"] == cfg["input"] || error("checkpoint input $(pt_cfg["input"]) != finetune input $(cfg["input"])")
        enc = set_dropout(enc, drop)
        obj_name = pt_cfg["objective"]
        seed_all!(seed)
    else
        error("mode must be scratch, pretrained or random")
    end

    X_train, X_val, X_test, X_reloc = finetune_inputs(cfg, tahoe, idx, splits)
    # scratch encoder init scheme (default, or tok_norm as in erecon / lrecon pretraining, with the train input's global mean / sd)
    if mode == "scratch" && get(cfg, "init", "default") != "default"
        enc_extra["x_mean"], enc_extra["x_sd"] = Float64(mean(real_values(X_train))), Float64(std(real_values(X_train)))
        init_encoder!(enc, Symbol(cfg["init"]); seed, x_mean=enc_extra["x_mean"], x_sd=enc_extra["x_sd"])
    end
    y_train, y_val, y_test = y[splits.train], y[splits.val], y[splits.test]
    model = Classifier(enc, n_classes; hidden_dim=Int(get(cfg, "head_dim", cfg["hidden_dim"])), drop_prob=drop)
    model = to_device(model)
    head_sd = if get(cfg, "head_init", false)
        head_init!(model, batches(dev, X_train[:, 1:min(5000, size(X_train, 2))], batch_size))
    else
        NaN
    end

    opt = Flux.setup(Optimisers.AdamW(lr, (0.9, 0.999), Float64(get(cfg, "weight_decay", 0.0))), model)
    # lr x factor (warmup)
    lr_scale!(factor) = Optimisers.adjust!(opt, lr * factor)

    name = get(
        cfg, "run_name",
        obj_name == "none" ? "$(mode)_$(arm_name(cfg))_$(level)" : "$(mode)_$(obj_name)_$(arm_name(cfg))_$(level)",
    )
    dir = run_dir(cfg, "finetune", name)
    cfg = merge(cfg, Dict("wandb_name" => "$(name)_s$(seed)"))
    @printf("finetune %s | %s tokens | %d classes | train %d val %d test %d reloc %d | head_init dim-sd %.3g | dir %s\n",
            name, cfg["tokens"], n_classes, length(y_train), length(y_val), length(y_test), length(splits.reloc), head_sd, dir)

    # single cells: train batches from every train cell of the level's classes (class-balanced as cfg balanced), test
    # cells grouped by pseudobulk
    stream = cell_stream(tahoe, cfg; level, seed = seed + 3000, balanced = get(cfg, "balanced", level == "lvl2") == true)
    feed = if isnothing(stream)
        nothing
    else
        batch_size -> begin
            X, y_batch = next_batch!(stream, batch_size)
            (model_input(input, X, tahoe, cfg), y_batch)
        end
    end
    result = train_classifier!(
        model, opt, (m, x, t) -> _ft_grad(m, x, t, micro),
        (X_train, y_train, X_val, y_val, X_test, y_test), cfg, n_classes; lr_scale!,
        extra = (reloc = (X_reloc, y[splits.reloc]),), feed,
        groups = is_sc(tahoe) ? pb_groups(tahoe, idx[splits.test]) : nothing,
        val_groups = is_sc(tahoe) ? pb_groups(tahoe, idx[splits.val]) : nothing,
    )
    # finetuned encoders as checkpoints that load_encoder and the probe read (<dir>/final, <dir>/best); init keys from
    # the encoder's own init
    if get(cfg, "save_model", true)
        ckpt_extra = Dict{String,Any}(
            "n_genes" => n_ids, "n_ranks" => n_rows, "tokens" => cfg["tokens"],
            "init_scheme" => string(enc_extra["init_scheme"]), "x_mean" => enc_extra["x_mean"], "x_sd" => enc_extra["x_sd"],
            "stage" => "finetune", "level" => level, "mode" => mode, "git" => git_hash(), "gpu" => gpu_name(),
        )
        for (tag, snapshot) in (("final", result.final_state), ("best", result.best_state))
            Flux.loadmodel!(model, snapshot)
            save_checkpoint(
                joinpath(dir, tag), model.encoder, merge(cfg, Dict("objective" => obj_name));
                extra = merge(ckpt_extra, Dict("step" => tag == "final" ? result.steps : result.best.step)),
            )
        end
    end
    return save_classifier_run(
        dir, cfg, result, tahoe, idx, splits, y, classes,
        (name = name, input = cfg["input"], tokens = token_label(cfg["tokens"], cfg), mode = mode, objective = obj_name),
        head_sd,
    )
end

# batch gradient, optionally accumulated over micro-batches (same gradient as one pass)
function _ft_grad(model, x, y, micro::Integer)
    batch_size = size(x, 2)
    if micro <= 0 || micro >= batch_size
        res = Flux.withgradient(m -> Flux.logitcrossentropy(m(x), y), model)
        return res.val, res.grad[1]
    end
    loss_sum = 0f0
    grad = nothing
    for start in 1:micro:batch_size
        cols = start:min(start + micro - 1, batch_size)
        weight = Float32(length(cols) / batch_size)   # chunk share of the batch, so chunk losses sum to the batch mean
        x_chunk = x[:, cols]
        y_chunk = y[:, cols]
        res = Flux.withgradient(m -> Flux.logitcrossentropy(m(x_chunk), y_chunk) * weight, model)
        loss_sum += res.val
        grad = isnothing(grad) ? res.grad[1] : Flux.Zygote.accum(grad, res.grad[1])
    end
    return loss_sum, grad
end

# finetune inputs (train, val, test, reloc): the model input of the labelled samples (cfg tokens; etf_scale for ETF)
function finetune_inputs(cfg::Dict, tahoe::TahoeData, idx, splits)
    X = model_input(parse_input(cfg["input"]), raw_input(tahoe, idx, cfg), tahoe, cfg)
    return X[:, splits.train], X[:, splits.val], X[:, splits.test], X[:, get(splits, :reloc, Int[])]
end

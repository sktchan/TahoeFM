# pretraining loop for every objective, input and token set

function pretrain(cfg::Dict; data::Union{Nothing,TahoeData} = nothing)
    set_math!(cfg)
    seed = cfg["seed"]
    batch_size = cfg["batch_size"]
    total_steps = cfg["max_steps"]
    eval_every = get(cfg, "eval_every", 1000)
    max_val = get(cfg, "max_val_samples", 5000)
    weight_decay = Float64(get(cfg, "weight_decay", 0.0))
    clip = Float64(get(cfg, "clip", 1.0))
    input = parse_input(cfg["input"])
    objective = objective_from(cfg)
    cfg = merge(cfg, Dict("tokens" => token_set(cfg)))
    topk = cfg["tokens"] == "topk"
    tahoe = cfg_data(cfg, data)
    n_ids, n_rows = token_dims(tahoe, cfg)   # gene table rows; tokens per sample (= rank table rows)
    splits = pretrain_split(tahoe)
    X_train = raw_input(tahoe, splits.train, cfg)
    n_val = min(max_val, length(splits.val))
    X_val = raw_input(tahoe, splits.val[1:n_val], cfg)
    # single cells: X_train = the in-memory train cells (statistics, trivials, warm-up); the training batches come from
    # every train cell through the stream
    stream = cell_stream(tahoe, cfg; seed = seed + 3000)

    # per-gene train stats (erecon target): panel from the train columns, topk the stored all-gene train stats
    mu_g, sd_g = if topk
        (tahoe.full.gene_mean, max.(tahoe.full.gene_sd, 1f-6))
    else
        (vec(mean(X_train, dims=2)), max.(vec(std(X_train, dims=2)), 1f-6))
    end
    # global stats of the ETF model input (tok_norm init), over the values actually fed (padding excluded)
    x_values = real_values(X_train)
    x_mean, x_sd = if cfg["etf_scale"] == "raw"
        (Float64(mean(x_values)), Float64(std(x_values)))
    else
        x_scaled = real_values(model_input(ETF(), X_train, tahoe, cfg))
        (Float64(mean(x_scaled)), Float64(std(x_scaled)))
    end
    ctx0 = (G = n_rows, n_ids = n_ids, topk = topk, medians = tahoe.medians, mu_g = mu_g, sd_g = sd_g, input = input)

    # model: encoder + objective heads, built right after the seed
    seed_all!(seed)
    enc = Encoder(
        input; n_genes=n_ids, n_ranks=n_rows, embed_dim=cfg["embed_dim"], hidden_dim=cfg["hidden_dim"],
        n_heads=cfg["n_heads"], n_layers=cfg["n_layers"], drop_prob=Float64(cfg["drop_prob"]), norm=cfg["norm"],
    )
    scheme = Symbol(get(cfg, "init", string(init_scheme(objective))))
    init_encoder!(enc, scheme; seed, x_mean, x_sd)
    heads = make_heads(objective, cfg["embed_dim"], cfg["hidden_dim"], mlm_classes(input, ctx0))
    model = (encoder = enc, heads = heads)

    name = "$(cfg["objective"])_$(arm_name(cfg))"
    dir = run_dir(cfg, "pretrain", get(cfg, "run_name", name))
    cfg = merge(cfg, Dict("wandb_name" => "$(get(cfg, "run_name", name))_s$(seed)"))
    extra = Dict{String,Any}(
        "n_genes" => n_ids, "n_ranks" => n_rows, "tokens" => cfg["tokens"], "init_scheme" => string(scheme),
        "x_mean" => x_mean, "x_sd" => x_sd, "git" => git_hash(), "gpu" => gpu_name(),
    )
    save_checkpoint(joinpath(dir, "init"), enc, cfg; heads, extra)
    norms = channel_norms(enc, model_input(input, X_train[:, 1:batch_size], tahoe, cfg))
    @printf("pretrain %s%s | init %s: gene %.3f value %.3f mask %.3f | train %d val %d (eval on %d) | dir %s\n",
            name, isnothing(stream) ? "" : " (single cells, stream)", scheme, norms.gene, norms.value, norms.mask,
            length(splits.train), length(splits.val), n_val, dir)
    flush(stdout)

    model = to_device(model)
    teacher = uses_teacher(objective) ? Flux.testmode!(deepcopy(model.encoder)) : nothing
    opt = Flux.setup(
        OptimiserChain(ClipNorm(clip), Optimisers.AdamW(Float64(cfg["lr"]), (0.9, 0.999), weight_decay)),
        model,
    )
    warmup = max(1, div(total_steps, 10))

    # fixed val masks and inputs; same masks for ETF and RTF
    hide_val = hide_mask(n_rows, n_val, objective.mask_ratio, MersenneTwister(1001), pad_len(X_val))
    xin_val = model_input(input, X_val, tahoe, cfg)
    zero_mse = objective isa ERecon ? Float64(mean(abs2, targets(objective, input, X_val, xin_val, hide_val, ctx0).z)) : NaN
    ctx = merge(ctx0, (zero_mse = zero_mse,), topk_trivials(objective, input, X_train, X_val, xin_val, hide_val, ctx0))
    trivial = trivial_loss(objective, ctx)
    alt_trivial = trivial_alt(objective, ctx)
    # lrecon topk: per-gene running means of the teacher states, warmed on train PBs (never val)
    if uses_teacher(objective) && topk && objective.topk_norm == :gene
        init_centre!(objective, teacher, n_ids)
        warm_cols = randperm(MersenneTwister(seed + 4000), size(X_train, 2))[1:min(LRECON_WARM, size(X_train, 2))]
        for batch_cols in Iterators.partition(warm_cols, batch_size)
            update_centre!(objective, teacher, dev(model_input(input, X_train[:, batch_cols], tahoe, cfg)))
        end
    end

    # val loss as the mean over hidden tokens, with per-gene / per-rank / per-sample sums (diag_*.jld2)
    ranks_val = token_ranks(X_val, tahoe)
    ids_val = token_genes(X_val)
    function val_eval()
        Flux.testmode!(model)
        sums = new_diag(n_ids, n_val; n_rank = n_rows)
        for start in 1:batch_size:n_val
            batch_cols = start:min(start + batch_size - 1, n_val)
            x_dev = dev(xin_val[:, batch_cols])
            tgt = prepare_targets(
                objective, teacher, x_dev,
                map(dev, targets(objective, input, X_val[:, batch_cols], xin_val[:, batch_cols], hide_val[:, batch_cols], ctx)),
            )
            stats = token_stats(objective, input, model, x_dev, hide_val[:, batch_cols], tgt; teacher)
            add_diag!(sums, stats, tgt.idx, batch_cols, ranks_val, n_rows; ids = ids_val)
        end
        Flux.trainmode!(model)
        return sum(sums["gene_loss"]) / sum(sums["gene_n"]), sums
    end
    # per-eval scale checks: pooled sd of the downstream encoder, raw teacher target sd (lrecon)
    xin_sd = xin_val[:, 1:min(n_val, 1000)]
    function scale_stats()
        Flux.testmode!(model)
        scales = (
            pool_sd = pooled_sd(_ckpt_encoder(model, teacher), xin_sd, batch_size),
            tgt_raw_sd = isnothing(teacher) ? NaN : teacher_raw_sd(teacher, dev(xin_val[:, 1:min(n_val, batch_size)])),
        )
        Flux.trainmode!(model)
        return scales
    end
    val_idx = splits.val[1:n_val]

    println("model on $(gpu_name()) ($(CUDA.functional() ? "$(CUDA.math_mode()) $(CUDA.math_precision())" : "cpu")), first eval")
    flush(stdout)
    run_log = pretrain_log(dir, cfg)
    hide_rng = MersenneTwister(seed + 1000)    # hidden genes (shared by ETF and RTF)
    batch_rng = MersenneTwister(seed + 3000)   # batch order (shared by ETF and RTF)
    perm = randperm(batch_rng, size(X_train, 2))
    pos = 1
    best = Inf
    step = 0
    t_start = time()
    sums_val = nothing
    val0, sums0 = val_eval()
    save_diag(joinpath(dir, "diag_init.jld2"), sums0, 0, val_idx)
    log_eval!(run_log, 0, NaN, val0, trivial, 0.0, 0.0; extra=merge((lr = 0.0, trivial_alt = alt_trivial), scale_stats()))
    while step < total_steps
        losses = Float64[]
        grad_max = 0.0
        for _ in 1:min(eval_every, total_steps - step)
            if isnothing(stream)
                # reshuffle once the permutation runs out
                if pos + batch_size - 1 > length(perm)
                    perm = randperm(batch_rng, size(X_train, 2))
                    pos = 1
                end
                cols = perm[pos:pos+batch_size-1]
                pos += batch_size
                X_batch = X_train[:, cols]
            else
                X_batch = first(next_batch!(stream, batch_size))
            end
            xin = model_input(input, X_batch, tahoe, cfg)
            hide = hide_mask(n_rows, batch_size, objective.mask_ratio, hide_rng, pad_len(X_batch))
            x = dev(xin)
            tgt = prepare_targets(objective, teacher, x, map(dev, targets(objective, input, X_batch, xin, hide, ctx)); update = true)
            step += 1
            Optimisers.adjust!(opt, cosine_lr(step, total_steps, Float64(cfg["lr"]), warmup))
            batch_loss, grads = Flux.withgradient(m -> pretext_loss(objective, input, m, x, hide, tgt; teacher), model)
            isfinite(batch_loss) || error("non-finite loss at step $step")
            grad_max = max(grad_max, grad_norm(grads[1]))
            Flux.update!(opt, model, grads[1])
            isnothing(teacher) || ema_update!(teacher, model.encoder, objective.tau)
            push!(losses, batch_loss)
        end
        val_loss, sums_val = val_eval()
        log_eval!(
            run_log, step, mean(losses), val_loss, trivial, grad_max, time() - t_start;
            extra=merge((lr = cosine_lr(step, total_steps, Float64(cfg["lr"]), warmup), trivial_alt = alt_trivial), scale_stats()),
        )
        if val_loss < best
            best = val_loss
            save_diag(joinpath(dir, "diag_best.jld2"), sums_val, step, val_idx)
            save_checkpoint(joinpath(dir, "best"), _ckpt_encoder(model, teacher), cfg;
                            heads=model.heads, extra=merge(extra, Dict("step" => step), centre_extra(objective)))
        end
    end
    save_diag(joinpath(dir, "diag_final.jld2"), sums_val, step, val_idx)
    save_checkpoint(
        joinpath(dir, "final"), _ckpt_encoder(model, teacher), cfg; heads=model.heads,
        extra=merge(extra, Dict("step" => step, "s_per_step" => (time() - t_start) / max(step, 1)), centre_extra(objective)),
    )
    if !isnothing(teacher)
        save_checkpoint(joinpath(dir, "final_student"), model.encoder, cfg; heads=model.heads, extra=extra)
    end
    final_dir = joinpath(dir, "final")
    @printf("done %s: best val %.4f (trivial %.4f), %.3f s/step, final ckpt %s\n",
            name, best, trivial, (time() - t_start) / max(step, 1), final_dir)
    ckpt_name = get(cfg, "run_name", name) * (seed == 1 ? "" : "_s$seed")
    pointer_path = ckpt_pointer(cfg["results_dir"], ckpt_name)
    mkpath(dirname(pointer_path))
    write(pointer_path, final_dir)
    println("checkpoint pointer $pointer_path (ckpt=@$ckpt_name)")
    model = nothing
    teacher = nothing
    opt = nothing
    GC.gc()
    CUDA.functional() && CUDA.reclaim()
    post_eval(cfg, final_dir, "$(get(cfg, "run_name", name))_s$seed", tahoe)
    close_log!(run_log)
    return final_dir
end

# frozen lvl2 / moa probe and health check of a finished pretrain checkpoint (cfg probe / health = false skips); failures
# only warn
function post_eval(cfg::Dict, ckpt_dir::AbstractString, name::AbstractString, tahoe::TahoeData)
    for (key, run_check) in (("probe", run_probe), ("health", run_health))
        get(cfg, key, true) || continue
        if key == "probe" && is_sc(tahoe)
            println("probe is not ported to single cells: skipped")
            continue
        end
        try
            row = run_check(merge(cfg, Dict{String,Any}("ckpt" => ckpt_dir, "name" => name)); data=tahoe)
            if key == "probe"
                log_wandb(cfg, Dict(
                    "probe_drug_h2" => row.drug_h2_test,
                    "probe_drug_clc_h2" => row.drug_clc_h2_test,
                    "probe_cell_h2" => row.cell_h2_test,
                    "probe_moa_h2" => row.moa_h2,
                ))
            end
            key == "health" && log_wandb(cfg, Dict("health_verdict" => row.verdict))
        catch e
            @warn "$key failed for $ckpt_dir" exception=(e, catch_backtrace())
        end
    end
end

# the encoder that downstream uses: the EMA teacher for objectives with a teacher, else the student
_ckpt_encoder(model, teacher) = isnothing(teacher) ? model.encoder : teacher

# supervised training loop shared by finetune() and baseline(): sampling, periodic val eval, best-val tracking, test eval

# mean loss, accuracy and predictions over all columns of X; full = also the true-class probability and the top-10 classes /
# probabilities; groups = a group id per column (single cells: their pseudobulk, 0 = none): also the class with the
# highest mean log-probability per group
function evaluate_classifier(m, X, y, n_classes::Int, batch_size::Int; full::Bool = false,
                             groups::Union{Nothing,AbstractVector{<:Integer}} = nothing)
    Flux.testmode!(m)
    loss = 0.0
    preds = Int[]
    n_top = min(10, n_classes)
    n_samples = size(X, 2)
    group_logp = isnothing(groups) ? nothing : zeros(Float64, n_classes, isempty(groups) ? 0 : maximum(groups))
    p_true = full ? zeros(Float32, n_samples) : nothing
    topk = full ? zeros(Int16, n_top, n_samples) : nothing
    topk_p = full ? zeros(Float16, n_top, n_samples) : nothing
    for start in 1:batch_size:n_samples
        cols = start:min(start + batch_size - 1, n_samples)
        logits = m(dev(X[:, cols]))
        loss += Float64(Flux.logitcrossentropy(logits, dev(Flux.onehotbatch(y[cols], 1:n_classes)))) * length(cols)
        logits_cpu = Array(logits)
        append!(preds, Flux.onecold(logits_cpu))
        if !isnothing(group_logp)
            logp = logsoftmax(logits_cpu; dims=1)
            for (j, i) in enumerate(cols)
                groups[i] > 0 && (group_logp[:, groups[i]] .+= view(logp, :, j))
            end
        end
        if full
            probs = softmax(logits_cpu; dims=1)
            for (j, i) in enumerate(cols)
                p_true[i] = probs[y[i], j]
                top = partialsortperm(view(probs, :, j), 1:n_top; rev=true)
                topk[:, i] .= top
                topk_p[:, i] .= probs[top, j]
            end
        end
    end
    Flux.trainmode!(m)
    return loss / n_samples, mean(preds .== y), preds, (
        p_true = p_true,
        top10 = topk,
        top10_p = topk_p,
        group_pred = isnothing(group_logp) ? nothing : Int[argmax(view(group_logp, :, g)) for g in axes(group_logp, 2)],
    )
end

# grad(model, x, y) -> (loss, gradient); cfg balanced (default: lvl2) samples class-balanced (uniform class, then uniform
# sample), else shuffled epochs; eval_every (steps, default one epoch); best = highest val acc, ties by lower val loss;
# always runs max_steps
# cfg select = "val" (default, as LincsFM) keeps that best-val model as "best"; "final" uses no validation selection
# ("best" = the final-step model)
# lr_scale!(s) sets every lr to s x its base value; with it, cfg warmup_steps gives a linear warmup then a constant lr
# extra = named (X, y) evaluation sets (e.g. reloc), predicted with the final and the best-val model next to test
# feed(batch_size) -> (model input, class ids) replaces the in-memory train batches (single cells: the stream over every
# train cell); groups = pseudobulk id per test column
function train_classifier!(model, opt, grad, data, cfg::Dict, n_classes::Int; lr_scale! = nothing, extra::NamedTuple = (;),
                           feed = nothing, groups = nothing, val_groups = nothing)
    X_train, y_train, X_val, y_val, X_test, y_test = data
    # wandb at the start, not the first eval: a sweep re-hands a trial that has not reported for hours
    _wandb_on(cfg) && isnothing(WANDB_RUN[]) && log_wandb_init(cfg, get(cfg, "job_type", "finetune"))
    batch_size = cfg["batch_size"]
    total_steps = cfg["max_steps"]
    balanced = get(cfg, "balanced", cfg["level"] == "lvl2") == true
    selection = get(cfg, "select", "val")
    selection in ("val", "final") || error("select must be val or final, got $selection")
    warmup = isnothing(lr_scale!) ? 0 : Int(get(cfg, "warmup_steps", 0))
    warmup > 0 && lr_scale!(1 / warmup)
    steps_per_epoch = div(length(y_train), batch_size)
    eval_every = get(cfg, "eval_every", steps_per_epoch)
    class_samples = Dict{Int,Vector{Int}}()   # class -> its training samples
    for (i, c) in enumerate(y_train)
        push!(get!(class_samples, c, Int[]), i)
    end
    classes = collect(keys(class_samples))
    perm = randperm(length(y_train))
    pos = 1
    function next_batch()
        balanced && return [rand(class_samples[rand(classes)]) for _ in 1:batch_size]
        # next slice of the shuffled epoch, reshuffled once it runs out
        if pos + batch_size - 1 > length(perm)
            perm = randperm(length(y_train))
            pos = 1
        end
        batch = perm[pos:pos+batch_size-1]
        pos += batch_size
        return batch
    end

    curve = NamedTuple[]
    best = (acc = -Inf, loss = Inf, step = 0)
    best_state = nothing
    step = 0
    losses = Float64[]
    t_start = time()
    while step < total_steps
        x_batch, y_batch = if isnothing(feed)
            batch = next_batch()
            (X_train[:, batch], y_train[batch])
        else
            feed(batch_size)
        end
        batch_loss, grads = grad(model, dev(x_batch), dev(Flux.onehotbatch(y_batch, 1:n_classes)))
        Flux.update!(opt, model, grads)
        push!(losses, batch_loss)
        step += 1
        warmup > 0 && step < warmup && lr_scale!((step + 1) / warmup)
        (step % eval_every == 0 || step == total_steps) || continue
        val_loss, val_acc, _, val_extra = evaluate_classifier(model, X_val, y_val, n_classes, batch_size; groups = val_groups)
        epoch = step / steps_per_epoch
        # single cells: val accuracy at the pseudobulk unit, logged only (selection stays on val_acc)
        val_pb = isnothing(val_groups) ? (;) : (val_acc_pb = group_acc(val_extra.group_pred, val_groups, y_val),)
        push!(curve, merge((step = step, epoch = epoch, train = mean(losses), val_loss = val_loss, val_acc = val_acc), val_pb))
        @printf("step %d (epoch %.2f) train %.4f val %.4f val_acc %.4f%s | %.0f s\n", step, epoch, mean(losses), val_loss, val_acc,
                isempty(val_pb) ? "" : @sprintf(" val_acc_pb %.4f", val_pb.val_acc_pb), time() - t_start)
        flush(stdout)
        log_wandb(cfg, Dict(
            "step" => step, "epoch" => epoch, "train_loss" => mean(losses), "val_loss" => val_loss,
            "val_acc" => val_acc, "best_val_acc" => max(best.acc, val_acc),
        ))
        losses = Float64[]
        if val_acc > best.acc || (val_acc == best.acc && val_loss < best.loss)
            best = (acc = val_acc, loss = val_loss, step = step)
            best_state = deepcopy(Flux.state(cpu(model)))
        end
    end
    wall = time() - t_start
    _, acc_final, p_final, e_final = evaluate_classifier(model, X_test, y_test, n_classes, batch_size; full=true, groups)
    x_final = map(eval_set -> evaluate_classifier(model, eval_set[1], eval_set[2], n_classes, batch_size)[3], extra)
    final_state = deepcopy(Flux.state(cpu(model)))
    final_val = (acc = curve[end].val_acc, loss = curve[end].val_loss, step = step)   # the last eval is at step max_steps
    if selection == "final"
        best = final_val
        best_state = final_state
    end
    Flux.loadmodel!(model, best_state)
    _, acc_best, p_best, e_best = evaluate_classifier(model, X_test, y_test, n_classes, batch_size; full=true, groups)
    x_best = map(eval_set -> evaluate_classifier(model, eval_set[1], eval_set[2], n_classes, batch_size)[3], extra)
    return (
        curve = curve, steps = step, wall = wall, best = best, final_val = final_val, final_state = final_state,
        best_state = best_state, acc_final = acc_final, p_final = p_final, acc_best = acc_best, p_best = p_best,
        e_final = e_final, e_best = e_best, x_final = x_final, x_best = x_best,
    )
end

const DOSE_LEVELS = ("0.05 uM", "0.5 uM", "5.0 uM")
const DOSE_TAGS = ("005", "05", "5")

# accuracy columns next to test: reloc wells (final / best model) and the test set per dose level; and the reloc / group
# data kept in predstrues.jld2
function eval_extras(tahoe, idx, splits, y, p_final, p_best, rl_final, rl_best)
    acc(p, truth) = isempty(truth) ? NaN : mean(p .== truth)
    y_test = y[splits.test]
    y_reloc = y[splits.reloc]
    test_dose = tahoe.meta.dose[idx[splits.test]]
    col_names = Symbol[:final_reloc, :best_reloc]
    col_values = Any[acc(rl_final, y_reloc), acc(rl_best, y_reloc)]
    for (stage, p) in (("final", p_final), ("best", p_best)), (tag, level) in zip(DOSE_TAGS, DOSE_LEVELS)
        at_dose = test_dose .== level
        push!(col_names, Symbol("$(stage)_test_$tag"))
        push!(col_values, acc(p[at_dose], y_test[at_dose]))
    end
    push!(col_names, :n_reloc)
    push!(col_values, length(y_reloc))
    cols = NamedTuple{Tuple(col_names)}(Tuple(col_values))
    keep = (
        test_groups = tahoe.meta.group[idx[splits.test]],
        test_dose = test_dose,
        trues_reloc = y_reloc,
        preds_reloc_final = rl_final,
        preds_reloc_best = rl_best,
        reloc_sample_idx = idx[splits.reloc],
        reloc_groups = tahoe.meta.group[idx[splits.reloc]],
    )
    return cols, keep
end

# (block, position) lookup on the val set (lvl2; NaN for lvl1): majority train drug at the PB's block and plate position,
# no expression
function lookup_val_acc(tahoe, idx, splits, y, level)
    (level == "lvl2" && !isempty(splits.val)) || return NaN
    meta = tahoe.meta
    block_pos = collect(zip(meta.block[idx], meta.pos[idx]))
    well_pos = meta.pos[idx]
    y_train = y[splits.train]
    # position alone is the fallback for (block, position) keys unseen in train
    pos_pred, _ = key_majority(y_train, well_pos[splits.train], well_pos[splits.val])
    pred, _ = key_majority(y_train, block_pos[splits.train], block_pos[splits.val]; fallback = pos_pred)
    return mean(pred .== y[splits.val])
end

# accuracy of group predictions group_pred (group ids per column, 0 = none) against the column labels y
function group_acc(group_pred, group, y)
    (isnothing(group_pred) || isempty(group_pred)) && return NaN
    group_y = zeros(Int, length(group_pred))
    for (j, k) in enumerate(group)
        k > 0 && (group_y[k] = y[j])
    end
    return mean(group_pred .== group_y)
end

# single cells: accuracy at the pseudobulk unit (the class with the highest mean log-probability over the test cells of a
# (well, cell line) that is a pseudobulk of the table), and what predstrues.jld2 keeps
pb_extras(tahoe, idx, splits, y, result) = pb_extras(tahoe, idx, splits, y, result.e_final.group_pred, result.e_best.group_pred)
function pb_extras(tahoe, idx, splits, y, gp_final, gp_best)
    is_sc(tahoe) || return (;), (;)
    group = pb_groups(tahoe, idx[splits.test])
    n_groups = isempty(group) ? 0 : maximum(group)
    group_y = zeros(Int, n_groups)
    group_n = zeros(Int, n_groups)
    for (j, k) in enumerate(group)
        if k > 0
            group_y[k] = y[splits.test[j]]
            group_n[k] += 1
        end
    end
    acc(p) = isnothing(p) || n_groups == 0 ? NaN : mean(p .== group_y)
    cols = (
        final_test_pb = acc(gp_final),
        best_test_pb = acc(gp_best),
        n_test_pb = n_groups,
        cells_per_pb = n_groups == 0 ? NaN : Float64(median(group_n)),
        n_test_cells = length(group),
    )
    return cols, (
        test_cell = tahoe.meta.cell[idx[splits.test]],
        test_pb = group,
        pb_trues = group_y,
        pb_cells = group_n,
        pb_preds_final = gp_final,
        pb_preds_best = gp_best,
    )
end

# results row of a classifier run (finetune.tsv): run head, test accuracies, extras (reloc, per dose), val selection
# (select, final / best val acc, the lookup's val acc), run info
result_row(cfg::Dict, head::NamedTuple, steps, acc_final, acc_best, extras::NamedTuple, best_step, best_val_acc, final_val_acc,
           lookup_val, head_sd, gpu, wall, dir) = merge(
    (dataset = get(cfg, "dataset", "pb"),),
    head,
    (level = cfg["level"], seed = get(cfg, "seed", 1), steps = steps, final_test = acc_final, best_test = acc_best),
    extras,
    (
        select = get(cfg, "select", "val"), best_step = best_step, best_val_acc = best_val_acc, final_val_acc = final_val_acc,
        lookup_val_acc = lookup_val, head_init_sd = head_sd, gpu = gpu, job = get(ENV, "SLURM_JOB_ID", "local"),
        wall_s = round(Int, wall), git = git_hash(), dir = dir,
    ),
)

# save model states, test (and reloc) predictions, curve, config and the results row; returns the row
function save_classifier_run(dir::String, cfg::Dict, result, tahoe::TahoeData, idx, splits, y, classes, row_head::NamedTuple,
                             head_sd::Real)
    y_test = y[splits.test]
    extra_cols, extra_keep = eval_extras(tahoe, idx, splits, y, result.p_final, result.p_best,
                                         get(result.x_final, :reloc, Int[]), get(result.x_best, :reloc, Int[]))
    pb_cols, pb_keep = pb_extras(tahoe, idx, splits, y, result)
    extra_cols = merge(extra_cols, pb_cols)
    extra_keep = merge(extra_keep, pb_keep)
    if get(cfg, "save_model", true)
        jldsave(joinpath(dir, "model.jld2"); final=result.final_state, best=result.best_state, config=cfg)
    end
    jldsave(
        joinpath(dir, "predstrues.jld2");
        preds_final=result.p_final, preds_best=result.p_best, trues=y_test,
        ptrue_final=result.e_final.p_true, ptrue_best=result.e_best.p_true,
        top10_final=result.e_final.top10, top10_best=result.e_best.top10,
        top10p_final=result.e_final.top10_p, top10p_best=result.e_best.top10_p,
        test_sample_idx=idx[splits.test], label_names=classes, extra_keep...,
    )
    write_curve(joinpath(dir, "curve.tsv"), result.curve)
    open(
        io -> TOML.print(io, Dict(k => v for (k, v) in cfg if v isa Union{Number,String,Bool})),
        joinpath(dir, "config.toml"), "w",
    )
    lookup_val = lookup_val_acc(tahoe, idx, splits, y, cfg["level"])
    row = result_row(cfg, row_head, result.steps, result.acc_final, result.acc_best, extra_cols, result.best.step,
                     result.best.acc, result.final_val.acc, lookup_val, head_sd, gpu_name(), result.wall, dir)
    append_row(joinpath(cfg["results_dir"], "finetune.tsv"), row)
    log_wandb_summary(cfg, Dict(
        "final_test" => result.acc_final, "best_test" => result.acc_best, "best_step" => result.best.step,
        "final_val_acc" => result.final_val.acc, "lookup_val_acc" => lookup_val,
        "final_reloc" => extra_cols.final_reloc, "best_reloc" => extra_cols.best_reloc,
    ))
    @printf("test final %.4f best %.4f (step %d, select %s) | reloc final %.4f best %.4f | \
             val final %.4f best %.4f, (block, position) lookup %.4f | %.0f s\n",
            result.acc_final, result.acc_best, result.best.step, get(cfg, "select", "val"), extra_cols.final_reloc,
            extra_cols.best_reloc, result.final_val.acc, result.best.acc, lookup_val, result.wall)
    if is_sc(tahoe)
        @printf("per pseudobulk (mean log-probability over its test cells): final %.4f best %.4f over %d pseudobulks \
                 (median %g of their cells in the %d test cells)\n",
                extra_cols.final_test_pb, extra_cols.best_test_pb, extra_cols.n_test_pb, extra_cols.cells_per_pb, extra_cols.n_test_cells)
    end
    return row
end

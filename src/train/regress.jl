# lvl3 finetune / MLP baselines: Regressor / MLPRegressor on reference sets (pseudobulks or cells), MSE on per-gene z, best checkpoint by validation loss; scores in eval/lvl3.jl

# the (target, plate) offsets hold the ID-only fit: no weight decay on them
function lvl3_no_decay!(opt)
    Optimisers.adjust!(opt.out_ids; lambda = 0.0)
    return opt
end

# lvl3 task of a config
function lvl3_load(cfg::Dict)
    return lvl3_task(cfg["lvl3_path"]; data_path = cfg["data_path"], out_panel = get(cfg, "lvl3_out_panel", "hvg"))
end

# reference sets: examples whose wells read the same reference columns share one input; src = columns of each set, ex =
# set of each example, exs = examples of each set
function lvl3_sets(task::Lvl3Task)
    set_id = Dict{Vector{Int},Int}()
    well_set = [get!(set_id, cols, length(set_id) + 1) for cols in task.well_src]
    src = Vector{Vector{Int}}(undef, length(set_id))
    for (cols, k) in set_id
        src[k] = cols
    end
    ex = well_set[task.ex_well]
    exs = [Int[] for _ in src]
    for (e, k) in enumerate(ex)
        push!(exs[k], e)
    end
    return (src = src, ex = ex, exs = exs)
end

# the reference units of a run: raw top-k tokens of every unit (columns), the units of each set (cells in a fixed random
# order), feat = raw tokens -> model input
struct Lvl3Units{R,F}
    raw::R
    set_units::Vector{Vector{Int}}
    feat::F
    sc::Bool
end
unit_input(units::Lvl3Units, unit_ids) = units.feat(units.raw[:, unit_ids])
# top-k tokens with Int32 ids / lengths and Float32 values
_tk32(x::AbstractMatrix) = Float32.(x)
_tk32(x::TopkInput) = TopkInput(Int32.(x.ids), Float32.(x.v), isnothing(x.len) ? nothing : Int32.(x.len))

# units of a config: the pseudobulk reference columns (dataset = pb) or the prepared reference cells (dataset = sc,
# scripts/prepare_lvl3_cells.jl), top-k tokens, or the hvg panel with genes = panel (transformers: tokens = panel);
# model = nothing: transformer input (ETF / RTF tokens); emlp: top-k values at their gene rows (standardize: z per
# feature on training units, clip); rmlp: top-k rank features
function lvl3_units(cfg::Dict, task::Lvl3Task, sets, splits; model = nothing, data = nothing)
    top_k = Int(get(cfg, "top_k", 1024))
    sc = get(cfg, "dataset", "pb") == "sc"
    genes = get(cfg, "genes", "topk")
    genes in ("topk", "panel") || error("lvl3 genes must be topk or panel, got $genes")
    panel = genes == "panel"
    panel && get(cfg, "panel", "hvg") != "hvg" && error("lvl3 panel inputs are built for the hvg panel only")
    rng = MersenneTwister(Int(get(cfg, "sc_sample_seed", 42)))
    if sc
        topk_rule(cfg) == "median" || error("lvl3 reference cells hold median top-k tokens only")
        path = get(cfg, "lvl3_cells_path", default_lvl3_cells_path(task.ref, task.source; genes))
        isfile(path) || error("no lvl3 cell file $path: build it with scripts/prepare_lvl3_cells.jl")
        cell_file = load(path)
        n_pb = jldopen(pb_file -> length(pb_file["meta"].well), cfg["data_path"], "r")
        cell_file["n_pb"] == n_pb || error("$path was built on another pseudobulk table than $(cfg["data_path"])")
        file_pos = Dict(col => j for (j, col) in enumerate(cell_file["cols"]))
        ptr = cell_file["ptr"]   # cells of file column j: ptr[j]:ptr[j+1]-1
        test_cols = Set(cell_file["test_cols"])
        all(col -> haskey(file_pos, col), reduce(vcat, sets.src)) || error("$path lacks reference columns of $(task.name)")
        all(col -> col in test_cols, reduce(vcat, sets.src[unique(sets.ex[cond_exs(task, splits.test)])])) ||
            error("$path holds only some cells of test columns")
        haskey(cell_file, "X") == panel || error("$path does not hold genes = $genes")
        if panel
            raw = cell_file["X"]
        else
            size(cell_file["ids"], 1) >= top_k || error("top_k $top_k > stored $(size(cell_file["ids"], 1))")
            raw = TopkInput(
                size(cell_file["ids"], 1) == top_k ? cell_file["ids"] : cell_file["ids"][1:top_k, :],
                size(cell_file["x"], 1) == top_k ? cell_file["x"] : cell_file["x"][1:top_k, :],
                min.(cell_file["len"], Int16(top_k)),
            )
        end
        set_units = [
            shuffle(rng, reduce(vcat, [collect(ptr[file_pos[col]]:ptr[file_pos[col]+1]-1) for col in set_cols]))
            for set_cols in sets.src
        ]
        # stand-in for the dataset: only the gene statistics are read (medians = the panel's)
        tahoe = if panel
            (medians = cell_file["medians"],)
        else
            (full = (medians = cell_file["medians"], gene_mean = cell_file["gene_mean"], gene_sd = cell_file["gene_sd"]),)
        end
    else
        token_cfg = merge(cfg, Dict("tokens" => genes, "rank_shuffle" => false))
        tahoe = cfg_data(token_cfg, data; topk = !panel)
        cols = sort(unique(reduce(vcat, sets.src)))
        pos = Dict(col => j for (j, col) in enumerate(cols))
        raw = raw_input(tahoe, cols, token_cfg)
        set_units = [[pos[col] for col in set_cols] for set_cols in sets.src]
    end
    n_ids = lvl3_n_ids(tahoe, panel)
    if isnothing(model)
        input = parse_input(cfg["input"])
        feat = x -> model_input(input, _tk32(x), tahoe, cfg)
    elseif model == "rmlp" && panel
        feat = x -> panel_rank_features(x, tahoe.medians)
    elseif model == "rmlp"
        feat = x -> topk_features(x.ids, n_ids, 1:size(x, 2); len = x.len)
    elseif model == "emlp"
        # z statistics from up to 20000 training units
        train_units = unique(reduce(vcat, set_units[unique(sets.ex[splits.train])]))
        if length(train_units) > 20000
            train_units = sample(rng, train_units, 20000; replace = false)
        end
        use_z = _flag(get(cfg, "standardize", false))
        clip = Float32(get(cfg, "clip", 10))
        value_feats(x) = panel ? Float32.(x) : topk_value_features(x.ids, x.v, n_ids; len = x.len)
        mu, sd = if use_z
            feats = value_feats(raw[:, train_units])
            sd_feat = vec(std(feats; dims=2))
            sd_feat[sd_feat .== 0] .= 1f0
            (vec(mean(feats; dims=2)), sd_feat)
        else
            (nothing, nothing)
        end
        feat = x -> if use_z
            x_z = (value_feats(x) .- mu) ./ sd
            clip > 0 ? clamp.(x_z, -clip, clip) : x_z
        else
            value_feats(x)
        end
    else
        error("lvl3 model must be a transformer, emlp or rmlp, got $model")
    end
    return Lvl3Units(raw, set_units, feat, sc), tahoe
end

# rows of the gene table: the panel genes, or every gene for top-k tokens
lvl3_n_ids(tahoe, panel::Bool) = panel ? length(tahoe.medians) : length(tahoe.full.medians)

# per-gene mean / sd of the training examples: targets are z-scored with them, predictions mapped back
function lvl3_ystats(task::Lvl3Task, train)
    mu = vec(mean(view(task.Y, :, train); dims=2))
    sd = vec(std(view(task.Y, :, train); dims=2))
    sd[sd .< 1f-6] .= 1f0
    return (mu = Float32.(mu), sd = Float32.(sd))
end

# units x sets matrix whose columns average each set's units (unit_set = set of each unit)
function set_means(unit_set::AbstractVector{<:Integer}, n_sets::Integer)
    A = zeros(Float32, length(unit_set), n_sets)
    for (i, j) in enumerate(unit_set)
        A[i, j] = 1
    end
    return A ./ max.(sum(A; dims=1), 1f0)
end

# training batch of sets: their units (every pseudobulk column, or n random cells), set means, every training example of
# each set (z targets)
function lvl3_batch(units::Lvl3Units, batch_sets, train_exs, task::Lvl3Task, y_stats, rng::AbstractRNG, n::Integer)
    batch_units = Int[]
    unit_set = Int[]
    for (j, k) in enumerate(batch_sets)
        members = units.set_units[k]
        chosen = units.sc && length(members) > n ? sample(rng, members, n; replace = false) : members
        append!(batch_units, chosen)
        append!(unit_set, fill(j, length(chosen)))
    end
    ex = reduce(vcat, train_exs[batch_sets])
    set = reduce(vcat, [fill(j, length(train_exs[k])) for (j, k) in enumerate(batch_sets)])
    return (
        x = unit_input(units, batch_units),
        A = set_means(unit_set, length(batch_sets)),
        set = set,
        target = task.cond_target[task.ex_cond[ex]],
        plate = task.well_plate[task.ex_well[ex]],
        y = (task.Y[:, ex] .- y_stats.mu) ./ y_stats.sd,
    )
end

# batch moved to the device
dev_batch(batch) = (
    x = dev(batch.x), A = dev(batch.A), set = dev(batch.set),
    target = dev(batch.target), plate = dev(batch.plate), y = dev(batch.y),
)

# encoder chunks of micro units; padded single cells sorted by length, each chunk trimmed to its longest cell
# (length-grouped batching as Geneformer / HF
# group_by_length; exact: padding is masked and pooled out)
function unit_chunks(x, n::Integer, micro::Integer)
    lens = pad_len(x)
    perm = isnothing(lens) ? collect(1:n) : sortperm(lens)
    return [perm[start:min(start + micro - 1, n)] for start in 1:micro:n]
end
chunk_units(x, cols) = x[:, cols]
function chunk_units(x::TopkInput, cols)
    if isnothing(x.len)
        return x[:, cols]
    else
        max_len = Int(maximum(x.len[cols]))
        return TopkInput(x.ids[1:max_len, cols], x.v[1:max_len, cols], x.len[cols])
    end
end

# set encodings (D x sets) with the encoder run on micro units at a time (micro = 0: all at once)
function set_encode(m, x, A, micro::Integer)
    if micro <= 0 || micro >= size(A, 1)
        return unit_encode(m, x) * A
    else
        return sum(unit_encode(m, chunk_units(x, cols)) * A[cols, :] for cols in unit_chunks(x, size(A, 1), micro))
    end
end

# MSE gradient; micro > 0 runs the encoder on micro units at a time: set encodings first without gradient, then each
# chunk's encoder gradient from the loss
# gradient of the set encodings; the two passes share dropout masks (each chunk seeded with seed + chunk index), so the
# gradient is exact with dropout too
function _lvl3_grad(model, batch, micro::Integer; seed::Integer = rand(UInt32))
    if micro <= 0 || micro >= size(batch.A, 1)
        res = Flux.withgradient(m -> Flux.mse(m(batch.x, batch.A, batch.set, batch.target, batch.plate), batch.y), model)
        return res.val, res.grad[1]
    end
    chunks = unit_chunks(batch.x, size(batch.A, 1), micro)
    set_h = nothing
    for (i, cols) in enumerate(chunks)
        seed_all!(Int(seed) + i)
        h = unit_encode(model, chunk_units(batch.x, cols)) * batch.A[cols, :]
        set_h = isnothing(set_h) ? h : set_h + h
    end
    res = Flux.withgradient(
        (m, h) -> Flux.mse(set_head(m, NNlib.gather(h, batch.set), batch.target, batch.plate), batch.y), model, set_h,
    )
    grad = res.grad[1]
    grad_h = res.grad[2]   # loss gradient of the set encodings
    for (i, cols) in enumerate(chunks)
        x_chunk = chunk_units(batch.x, cols)
        A_chunk = batch.A[cols, :]
        seed_all!(Int(seed) + i)
        grad = Flux.Zygote.accum(grad, Flux.gradient(m -> sum((unit_encode(m, x_chunk) * A_chunk) .* grad_h), model)[1])
    end
    return res.val, grad
end

# per-example predictions (genes x exs, raw scale), each set encoded once (micro units per encoder pass, max_units per
# head pass); single cells: the set's first ncell
# cells (0 = all) in subsets of at most n, predictions averaged over subsets
function lvl3_predict(m, task::Lvl3Task, units::Lvl3Units, sets, y_stats, exs;
                      n::Integer = 0, ncell::Integer = 0, micro::Integer = 0, max_units::Integer = 4096)
    Flux.testmode!(m)
    ex_col = Dict(e => j for (j, e) in enumerate(exs))
    pred_sets = unique(sets.ex[exs])
    set_exs = Dict(k => Int[] for k in pred_sets)
    for e in exs
        push!(set_exs[sets.ex[e]], e)
    end
    # (set, units) subsets: a set's cells dealt round-robin into its subsets
    subsets = Tuple{Int,Vector{Int}}[]
    for k in pred_sets
        members = units.set_units[k]
        if units.sc && ncell > 0
            members = members[1:min(ncell, length(members))]
        end
        n_subs = units.sc && n > 0 ? cld(length(members), n) : 1
        for i in 1:n_subs
            push!(subsets, (k, members[i:n_subs:end]))
        end
    end
    sub_count = Dict(k => 0 for k in pred_sets)
    for (k, _) in subsets
        sub_count[k] += 1
    end
    preds = zeros(Float32, size(task.Y, 1), length(exs))
    i = 1
    while i <= length(subsets)
        # subsets i:j share one pass of at most max_units units
        j = i
        n_units = length(subsets[i][2])
        while j < length(subsets) && n_units + length(subsets[j+1][2]) <= max_units
            j += 1
            n_units += length(subsets[j][2])
        end
        group = i:j
        batch_units = reduce(vcat, [subsets[q][2] for q in group])
        unit_set = reduce(vcat, [fill(p, length(subsets[q][2])) for (p, q) in enumerate(group)])
        ex = reduce(vcat, [set_exs[subsets[q][1]] for q in group])
        set = reduce(vcat, [fill(p, length(set_exs[subsets[q][1]])) for (p, q) in enumerate(group)])
        set_h = set_encode(m, dev(unit_input(units, batch_units)), dev(set_means(unit_set, length(group))), micro)
        group_preds = Array(set_head(
            m, NNlib.gather(set_h, dev(set)), dev(task.cond_target[task.ex_cond[ex]]), dev(task.well_plate[task.ex_well[ex]]),
        ))
        for (q, e) in enumerate(ex)
            preds[:, ex_col[e]] .+= view(group_preds, :, q) ./ sub_count[sets.ex[e]]
        end
        i = j + 1
    end
    Flux.trainmode!(m)
    return preds .* y_stats.sd .+ y_stats.mu
end

# training loop: each step draws sets uniformly from those with training examples (pseudobulks: batch_size sets; cells:
# lvl3_cells_per_step / lvl3_set_size sets of
# lvl3_set_size random cells) with every training example of each; validation every eval_every steps (default 1000, as
# the sweeps) on lvl3_val_cells
# fixed cells per set; best = lowest validation loss (MSE on per-gene z, the training loss); always runs max_steps; test
# on every cell, scored for the final and best states
function train_regressor!(model, opt, task::Lvl3Task, units::Lvl3Units, sets, y_stats, splits, cfg::Dict; lr_scale! = nothing)
    total_steps = cfg["max_steps"]
    micro = Int(get(cfg, "micro_bs", 0))
    set_size = units.sc ? Int(get(cfg, "lvl3_set_size", 16)) : 0
    sets_per_step = units.sc ? max(1, Int(get(cfg, "lvl3_cells_per_step", 1000)) ÷ set_size) : Int(cfg["batch_size"])
    warmup = isnothing(lr_scale!) ? 0 : Int(get(cfg, "warmup_steps", 0))
    warmup > 0 && lr_scale!(1 / warmup)
    # training examples of each set, and the sets that have any
    train_exs = [Int[] for _ in sets.src]
    for e in splits.train
        push!(train_exs[sets.ex[e]], e)
    end
    train_sets = findall(!isempty, train_exs)
    eval_every = Int(get(cfg, "eval_every", 1000))
    val_cells = Int(get(cfg, "lvl3_val_cells", 1000))
    val_exs = cond_exs(task, splits.val)
    test_exs = cond_exs(task, splits.test)
    Y_val = task.Y[:, val_exs]
    pred(exs, n_cells) = lvl3_predict(
        model, task, units, sets, y_stats, exs; n = set_size, ncell = n_cells, micro = Int(get(cfg, "eval_bs", 256)),
    )
    rng = MersenneTwister(cfg["seed"])
    dropout_rng = MersenneTwister(cfg["seed"] + 1)   # dropout seeds of micro-batched steps (own stream)
    Flux.trainmode!(model)
    curve = NamedTuple[]
    best = (loss = Inf, step = 0)
    best_state = nothing
    step = 0
    losses = Float64[]
    t_start = time()
    while step < total_steps
        batch = lvl3_batch(
            units, train_sets[rand(rng, 1:length(train_sets), sets_per_step)], train_exs, task, y_stats, rng, set_size,
        )
        batch_loss, grad = _lvl3_grad(model, dev_batch(batch), micro; seed = rand(dropout_rng, UInt32))
        Flux.update!(opt, model, grad)
        push!(losses, batch_loss)
        step += 1
        warmup > 0 && step < warmup && lr_scale!((step + 1) / warmup)
        (step % eval_every == 0 || step == total_steps) || continue
        val_preds = pred(val_exs, val_cells)
        val_loss = mean(abs2, (val_preds .- Y_val) ./ y_stats.sd)
        val_mse = mean(abs2, val_preds .- Y_val)
        val_r = score_summary(score_lvl3(task, splits.val, val_preds))
        epoch = step * sets_per_step / length(train_sets)
        push!(curve, (step = step, epoch = epoch, train = mean(losses), val_loss = val_loss, val_mse = val_mse, val_r = val_r))
        @printf("step %d (epoch %.2f) train %.4f val loss %.4f mse %.5f per-gene r %.4f | %.0f s\n",
                step, epoch, mean(losses), val_loss, val_mse, val_r, time() - t_start)
        flush(stdout)
        log_wandb(cfg, Dict(
            "step" => step, "epoch" => epoch, "train_loss" => mean(losses), "val_loss" => val_loss, "val_mse" => val_mse,
            "val_r" => val_r, "best_val_loss" => min(best.loss, val_loss),
        ))
        losses = Float64[]
        if val_loss < best.loss
            best = (loss = val_loss, step = step)
            best_state = deepcopy(Flux.state(cpu(model)))
        end
    end
    wall = time() - t_start
    test_cells = Int(get(cfg, "lvl3_test_cells", 0))   # 0 = every cell (smoke tests only cap it)
    p_final = pred(test_exs, test_cells)
    final_state = deepcopy(Flux.state(cpu(model)))
    Flux.loadmodel!(model, best_state)
    p_best = pred(test_exs, test_cells)
    return (
        curve = curve, steps = step, wall = wall, best = best, final_state = final_state, best_state = best_state,
        p_final = p_final, p_best = p_best, sets_per_step = sets_per_step, set_size = set_size,
    )
end

# IDs-only prediction (target + plate + target x plate means of the training examples): the base of the drug part
function lvl3_ids_predict(task::Lvl3Task, train, exs)
    return lvl3_kernel_predict(
        Lvl3Kernel(task, train, zeros(length(task.wells), length(task.wells))), task, exs, nothing,
    )
end

# shared setup: task, split (cfg split, 1-5), sets, ID-only base of the test examples, replicate ceiling
function lvl3_setup(cfg::Dict)
    task = lvl3_load(cfg)
    split_col = split_index(task, get(cfg, "split", 1))
    splits = lvl3_split(task, split_col)
    sets = lvl3_sets(task)
    return (
        task, split_col, splits, sets,
        lvl3_ids_predict(task, splits.train, cond_exs(task, splits.test)), lvl3_ceiling(task),
    )
end

# test summary: 5 uM headline (plate-adjusted per-gene r, share of the ceiling, RMSE), raw per-gene r over every dose
# and at 5 uM, drug part at 5 uM
function lvl3_summary(task::Lvl3Task, conds, preds, base, ceiling; dose::AbstractString = "5.0 uM")
    scores = score_lvl3(task, conds, preds; base)
    plate_scores = score_lvl3_plate(task, conds, preds; dose, ceiling)
    scores_dose = filter(row -> row["dose"] == dose, scores)
    return (
        (
            plate_r = score_summary(plate_scores, "median_r_plate"),
            share = plate_share(plate_scores),
            rmse = isempty(scores_dose) ? NaN : mean(sqrt(row["mse"]) for row in scores_dose),
            raw = score_summary(scores),
            raw5 = score_summary(scores_dose),
            drug5 = score_summary(scores_dose, "median_r_drug"),
        ),
        scores,
        plate_scores,
    )
end

# arm label: pb, or sc<cells per set>
lvl3_arm(cfg::Dict) = get(cfg, "dataset", "pb") == "sc" ? "sc$(Int(get(cfg, "lvl3_set_size", 16)))" : "pb"

# lvl3 finetune: scratch / random / pretrained encoder (top-k tokens, as the checkpoint), Regressor head; dataset = pb
# (pseudobulk arm) or sc (single-cell arm)
function finetune_lvl3(cfg::Dict; data::Union{Nothing,TahoeData} = nothing)
    set_math!(cfg)
    seed = cfg["seed"]
    lr = Float64(cfg["lr"])
    mode = cfg["mode"]
    input = parse_input(cfg["input"])
    drop = Float64(cfg["drop_prob"])
    tokens = get(cfg, "tokens", "topk")   # topk, or panel = the hvg genes
    cfg = merge(cfg, Dict("tokens" => tokens, "genes" => tokens))
    obj_name = "none"
    enc_extra = Dict{String,Any}("init_scheme" => get(cfg, "init", "default"), "x_mean" => 0.0, "x_sd" => 1.0)
    # a pretrained / random encoder keeps its pretraining norm and ETF input scaling
    if mode in ("pretrained", "random")
        pt_cfg = ckpt_config(cfg["ckpt"])
        token_set(pt_cfg) == tokens || error("lvl3 tokens $tokens need a checkpoint with the same tokens, got $(token_set(pt_cfg))")
        # panel rows are gene positions of one dataset's panel
        tokens == "topk" || (get(pt_cfg, "dataset", "pb") == get(cfg, "dataset", "pb") && get(pt_cfg, "panel", "hvg") == "hvg") ||
            error("panel checkpoint of another dataset or panel")
        if haskey(cfg, "topk_rule") && topk_rule(cfg) != topk_rule(pt_cfg)
            error("checkpoint topk_rule $(topk_rule(pt_cfg)) != finetune topk_rule $(cfg["topk_rule"])")
        end
        cfg = merge(
            cfg,
            Dict("norm" => get(pt_cfg, "norm", "pre"), "etf_scale" => get(pt_cfg, "etf_scale", "raw")),
            delete!(ckpt_input_cfg(pt_cfg), "input"),
        )
    end
    task, split_col, splits, sets, base, ceiling = lvl3_setup(cfg)
    units, tahoe = lvl3_units(cfg, task, sets, splits; data)
    n_out = size(task.Y, 1)
    n_ids = lvl3_n_ids(tahoe, tokens == "panel")
    n_rows = tokens == "panel" ? n_ids : Int(get(cfg, "top_k", 1024))   # RTF rank table rows
    if mode == "scratch"
        seed_all!(seed)
        enc = Encoder(
            input; n_genes = n_ids, n_ranks = n_rows,
            embed_dim = cfg["embed_dim"], hidden_dim = cfg["hidden_dim"], n_heads = cfg["n_heads"],
            n_layers = cfg["n_layers"], drop_prob = drop, norm = cfg["norm"],
        )
        if get(cfg, "init", "default") != "default"
            # input scale from up to 2000 random units of the sets with training examples (as lvl1 / lvl2: training samples)
            train_units = unique(reduce(vcat, units.set_units[unique(sets.ex[splits.train])]))
            vals = real_values(unit_input(
                units,
                length(train_units) > 2000 ? sample(MersenneTwister(seed), train_units, 2000; replace = false) : train_units,
            ))
            enc_extra["x_mean"], enc_extra["x_sd"] = Float64(mean(vals)), Float64(std(vals))
            init_encoder!(enc, Symbol(cfg["init"]); seed, x_mean = enc_extra["x_mean"], x_sd = enc_extra["x_sd"])
        end
    elseif mode in ("pretrained", "random")
        enc, pt_cfg, enc_extra = load_encoder(cfg["ckpt"]; random = (mode == "random"), init_seed = get(cfg, "init_seed", 0))
        pt_cfg["input"] == cfg["input"] || error("checkpoint input $(pt_cfg["input"]) != finetune input $(cfg["input"])")
        n_genes(enc) == n_ids || error("checkpoint gene table $(n_genes(enc)) != $n_ids genes")
        enc = set_dropout(enc, drop)
        obj_name = pt_cfg["objective"]
        seed_all!(seed)
    else
        error("mode must be scratch, pretrained or random")
    end
    y_stats = lvl3_ystats(task, splits.train)
    model = to_device(lvl3_init_ids!(
        Regressor(
            enc, length(task.targets), length(task.plates), n_out;
            hidden_dim = Int(get(cfg, "head_dim", cfg["hidden_dim"])), drop_prob = drop,
        ),
        task, splits.train, y_stats,
    ))
    opt = lvl3_no_decay!(Flux.setup(Optimisers.AdamW(lr, (0.9, 0.999), Float64(get(cfg, "weight_decay", 0.0))), model))
    # lr x factor (warmup)
    lr_scale!(factor) = Optimisers.adjust!(opt, lr * factor)
    arm = cfg["input"] * (tokens == "panel" ? "_panel" : "")
    name = get(
        cfg, "run_name", (obj_name == "none" ? "$(mode)_$(arm)" : "$(mode)_$(obj_name)_$(arm)") * "_lvl3_$(lvl3_arm(cfg))",
    )
    dir = run_dir(cfg, "finetune", name)
    cfg = merge(cfg, Dict("wandb_name" => "$(name)_s$(seed)_split$(task.seeds[split_col])"))
    @printf("finetune %s | %s, split %s | %d sets (train %d) | train %d examples, val %d test %d conditions | dir %s\n",
            name, task.name, task.seeds[split_col], length(sets.src), length(unique(sets.ex[splits.train])),
            length(splits.train), length(splits.val), length(splits.test), dir)
    result = train_regressor!(model, opt, task, units, sets, y_stats, splits, cfg; lr_scale!)
    # finetuned encoders as checkpoints that load_encoder and the probe read (<dir>/final, <dir>/best), as finetune() for lvl1 / lvl2
    if get(cfg, "save_model", true)
        ckpt_extra = Dict{String,Any}(
            "n_genes" => n_ids, "n_ranks" => n_rows, "tokens" => tokens,
            "init_scheme" => string(enc_extra["init_scheme"]), "x_mean" => enc_extra["x_mean"], "x_sd" => enc_extra["x_sd"],
            "stage" => "finetune", "level" => "lvl3", "mode" => mode, "git" => git_hash(), "gpu" => gpu_name(),
        )
        for (tag, snapshot) in (("final", result.final_state), ("best", result.best_state))
            Flux.loadmodel!(model, snapshot)
            save_checkpoint(
                joinpath(dir, tag), model.encoder, merge(cfg, Dict("objective" => obj_name));
                extra = merge(ckpt_extra, Dict("step" => tag == "final" ? result.steps : result.best.step)),
            )
        end
    end
    return save_regression_run(
        dir, cfg, result, task, split_col, splits, base, ceiling,
        (name = name, input = cfg["input"], mode = mode, objective = obj_name),
    )
end

# lvl3 MLP baselines on the reference units: emlp (top-k values, z with standardize) / rmlp (top-k rank features), or the
# hvg panel with genes = panel; ids / ridge / linear: scripts/lvl3_baselines.jl
function baseline_lvl3(cfg::Dict; data::Union{Nothing,TahoeData} = nothing)
    set_math!(cfg)
    model_name = cfg["model"]
    model_name in ("emlp", "rmlp") ||
        error("lvl3 baseline model must be emlp or rmlp (ids / ridge / linear: scripts/lvl3_baselines.jl), got $model_name")
    seed = cfg["seed"]
    lr = Float64(cfg["lr"])
    drop = Float64(get(cfg, "drop_prob", 0.0))
    weight_decay = Float64(get(cfg, "weight_decay", 0.0))
    task, split_col, splits, sets, base, ceiling = lvl3_setup(cfg)
    units, tahoe = lvl3_units(cfg, task, sets, splits; model = model_name, data)
    n_out = size(task.Y, 1)
    seed_all!(seed)
    y_stats = lvl3_ystats(task, splits.train)
    model = to_device(lvl3_init_ids!(
        MLPRegressor(
            size(unit_input(units, 1:1), 1), length(task.targets), length(task.plates), n_out;
            hidden_dim = Int(get(cfg, "mlp_hidden_dim", 1024)), n_layers = Int(get(cfg, "n_layers", 2)), drop_prob = drop,
        ),
        task, splits.train, y_stats,
    ))
    opt = lvl3_no_decay!(Flux.setup(Optimisers.AdamW(lr, (0.9, 0.999), weight_decay), model))
    name = get(
        cfg, "run_name",
        "$(model_name)$(model_name == "emlp" && _flag(get(cfg, "standardize", false)) ? "_z" : "")\
         $(get(cfg, "genes", "topk") == "panel" ? "_panel" : "")_lvl3_$(lvl3_arm(cfg))",
    )
    dir = run_dir(cfg, "baseline", name)
    cfg = merge(cfg, Dict("wandb_name" => "$(name)_s$(seed)_split$(task.seeds[split_col])", "job_type" => "baseline"))
    @printf("baseline %s | %s, split %s | MLP %d params | lr %.3g | dir %s\n",
            name, task.name, task.seeds[split_col], length(Flux.destructure(model)[1]), lr, dir)
    result = train_regressor!(model, opt, task, units, sets, y_stats, splits, cfg)
    return save_regression_run(
        dir, cfg, result, task, split_col, splits, base, ceiling,
        (name = name, input = baseline_input_name(model_name), mode = "baseline", objective = model_name),
    )
end

# save states, test predictions and per-target scores, curve, config and the results row (results/finetune_lvl3.tsv)
function save_regression_run(dir::String, cfg::Dict, result, task::Lvl3Task, split_col::Int, splits, base, ceiling,
                             row_head::NamedTuple)
    (final_summary, final_scores, final_plate), (best_summary, best_scores, best_plate) = (
        lvl3_summary(task, splits.test, result.p_final, base, ceiling),
        lvl3_summary(task, splits.test, result.p_best, base, ceiling),
    )
    if get(cfg, "save_model", true)
        jldsave(joinpath(dir, "model.jld2"); final = result.final_state, best = result.best_state, config = cfg)
    end
    jldsave(
        joinpath(dir, "preds.jld2");
        preds_final = Float16.(result.p_final), preds_best = Float16.(result.p_best),
        test_conditions = splits.test, test_examples = cond_exs(task, splits.test), targets = task.targets,
        scores_final = final_scores, scores_best = best_scores, plate_final = final_plate, plate_best = best_plate,
    )
    write_curve(joinpath(dir, "curve.tsv"), result.curve)
    open(joinpath(dir, "config.toml"), "w") do io
        TOML.print(io, Dict(k => v for (k, v) in cfg if v isa Union{Number,String,Bool}))
    end
    row = merge(
        (dataset = get(cfg, "dataset", "pb"),),
        row_head,
        (
            level = "lvl3", arm = lvl3_arm(cfg), set_size = result.set_size, sets_per_step = result.sets_per_step,
            seed = cfg["seed"], split = task.seeds[split_col], task = task.name, steps = result.steps,
            best_step = result.best.step, best_val_loss = result.best.loss,
            final_plate_r = final_summary.plate_r, best_plate_r = best_summary.plate_r,
            final_share = final_summary.share, best_share = best_summary.share,
            final_rmse = final_summary.rmse, best_rmse = best_summary.rmse,
            final_raw = final_summary.raw, best_raw = best_summary.raw,
            final_raw5 = final_summary.raw5, best_raw5 = best_summary.raw5,
            final_drug5 = final_summary.drug5, best_drug5 = best_summary.drug5,
            gpu = gpu_name(), job = get(ENV, "SLURM_JOB_ID", "local"), wall_s = round(Int, result.wall), git = git_hash(),
            dir = dir,
        ),
    )
    append_row(joinpath(cfg["results_dir"], "finetune_lvl3.tsv"), row)
    log_wandb_summary(cfg, Dict(
        "best_plate_r" => best_summary.plate_r, "best_share" => best_summary.share,
        "best_rmse" => best_summary.rmse, "final_plate_r" => final_summary.plate_r,
    ))
    @printf("test 5 uM plate-adjusted r final %.4f best %.4f (step %d, share %.2f, rmse %.4f) | raw r best %.4f | drug part best %.4f | %.0f s\n",
            final_summary.plate_r, best_summary.plate_r, result.best.step, best_summary.share, best_summary.rmse,
            best_summary.raw, best_summary.drug5, result.wall)
    return row
end

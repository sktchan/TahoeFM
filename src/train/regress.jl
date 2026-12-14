# lvl3 finetune / MLP baselines: Regressor / MLPRegressor on reference sets (pseudobulks or cells), MSE on per-gene z, best checkpoint by validation loss; scores in eval/lvl3.jl

# the (target, plate) offsets hold the ID-only fit: no weight decay on them
lvl3_no_decay!(opt) = (Optimisers.adjust!(opt.out_ids; lambda = 0.0); opt)

lvl3_load(cfg::Dict) = lvl3_task(cfg["lvl3_path"]; data_path = cfg["data_path"], out_panel = get(cfg, "lvl3_out_panel", "hvg"))

# reference sets: examples whose wells read the same reference columns share one input; src = columns of each set, ex = set of each example, exs = examples of each set
function lvl3_sets(t::Lvl3Task)
    id = Dict{Vector{Int},Int}(); ws = [get!(id, cs, length(id) + 1) for cs in t.well_src]
    src = Vector{Vector{Int}}(undef, length(id)); for (cs, k) in id; src[k] = cs; end
    ex = ws[t.ex_well]; exs = [Int[] for _ in src]; for (e, k) in enumerate(ex); push!(exs[k], e); end
    return (src = src, ex = ex, exs = exs)
end

# the reference units of a run: raw top-k tokens of every unit (columns), the units of each set (cells in a fixed random order), feat = raw tokens -> model input
struct Lvl3Units{R,F}
    raw::R
    set_units::Vector{Vector{Int}}
    feat::F
    sc::Bool
end
unit_input(U::Lvl3Units, us) = U.feat(U.raw[:, us])
_tk32(x::TopkInput) = TopkInput(Int32.(x.ids), Float32.(x.v), isnothing(x.len) ? nothing : Int32.(x.len))

# units of a config: the pseudobulk reference columns (dataset = pb) or the prepared reference cells (dataset = sc, scripts/prepare_lvl3_cells.jl), top-k tokens;
# model = nothing: transformer input (ETF / RTF tokens); emlp: top-k values at their gene rows (standardize: z per feature on training units, clip); rmlp: top-k rank features
function lvl3_units(cfg::Dict, t::Lvl3Task, sets, sp; model = nothing, data = nothing)
    K = Int(get(cfg, "top_k", 1024)); sc = get(cfg, "dataset", "pb") == "sc"; rng = MersenneTwister(Int(get(cfg, "sc_sample_seed", 42)))
    if sc
        topk_rule(cfg) == "median" || error("lvl3 reference cells hold median top-k tokens only")
        path = get(cfg, "lvl3_cells_path", default_lvl3_cells_path(t.ref, t.source)); isfile(path) || error("no lvl3 cell file $path: build it with scripts/prepare_lvl3_cells.jl")
        f = load(path); npb = jldopen(g -> length(g["meta"].well), cfg["data_path"], "r")
        f["n_pb"] == npb || error("$path was built on another pseudobulk table than $(cfg["data_path"])")
        cp = Dict(c => j for (j, c) in enumerate(f["cols"])); ptr = f["ptr"]; tc = Set(f["test_cols"])
        all(c -> haskey(cp, c), reduce(vcat, sets.src)) || error("$path lacks reference columns of $(t.name)")
        all(c -> c in tc, reduce(vcat, sets.src[unique(sets.ex[cond_exs(t, sp.test)])])) || error("$path holds only some cells of test columns")
        size(f["ids"], 1) >= K || error("top_k $K > stored $(size(f["ids"], 1))")
        raw = TopkInput(size(f["ids"], 1) == K ? f["ids"] : f["ids"][1:K, :], size(f["x"], 1) == K ? f["x"] : f["x"][1:K, :], min.(f["len"], Int16(K)))
        su = [shuffle(rng, reduce(vcat, [collect(ptr[cp[c]]:ptr[cp[c]+1]-1) for c in cs])) for cs in sets.src]
        d = (full = (medians = f["medians"], gene_mean = f["gene_mean"], gene_sd = f["gene_sd"]),)
    else
        d = cfg_data(merge(cfg, Dict("tokens" => "topk")), data; topk = true)
        cols = sort(unique(reduce(vcat, sets.src))); pos = Dict(c => j for (j, c) in enumerate(cols))
        raw = raw_input(d, cols, merge(cfg, Dict("tokens" => "topk", "rank_shuffle" => false)))
        su = [[pos[c] for c in cs] for cs in sets.src]
    end
    n = length(d.full.medians)
    if isnothing(model)
        input = parse_input(cfg["input"]); feat = x -> model_input(input, _tk32(x), d, cfg)
    elseif model == "rmlp"
        feat = x -> topk_features(x.ids, n, 1:size(x, 2); len = x.len)
    elseif model == "emlp"
        tr = unique(reduce(vcat, su[unique(sets.ex[sp.train])])); length(tr) > 20000 && (tr = sample(rng, tr, 20000; replace = false))
        z = _flag(get(cfg, "standardize", false)); clip = Float32(get(cfg, "clip", 10)); vf(x) = topk_value_features(x.ids, x.v, n; len = x.len)
        mu, sd = z ? (F = vf(raw[:, tr]); s = vec(std(F; dims=2)); s[s .== 0] .= 1f0; (vec(mean(F; dims=2)), s)) : (nothing, nothing)
        feat = x -> z ? (Z = (vf(x) .- mu) ./ sd; clip > 0 ? clamp.(Z, -clip, clip) : Z) : vf(x)
    else
        error("lvl3 model must be a transformer, emlp or rmlp, got $model")
    end
    return Lvl3Units(raw, su, feat, sc), d
end

# per-gene mean / sd of the training examples: targets are z-scored with them, predictions mapped back
function lvl3_ystats(t::Lvl3Task, train)
    mu = vec(mean(view(t.Y, :, train); dims=2)); sd = vec(std(view(t.Y, :, train); dims=2)); sd[sd .< 1f-6] .= 1f0
    return (mu = Float32.(mu), sd = Float32.(sd))
end

# units x sets matrix whose columns average each set's units (js = set of each unit)
set_means(js::AbstractVector{<:Integer}, S::Integer) = (A = zeros(Float32, length(js), S); for (i, j) in enumerate(js); A[i, j] = 1; end; A ./ max.(sum(A; dims=1), 1f0))

# training batch of sets ks: their units (every pseudobulk column, or n random cells), set means, every training example of each set (z targets)
function lvl3_batch(U::Lvl3Units, ks, trex, t::Lvl3Task, ys, rng::AbstractRNG, n::Integer)
    us = Int[]; js = Int[]
    for (j, k) in enumerate(ks)
        v = U.set_units[k]; u = U.sc && length(v) > n ? sample(rng, v, n; replace = false) : v
        append!(us, u); append!(js, fill(j, length(u)))
    end
    ex = reduce(vcat, trex[ks]); set = reduce(vcat, [fill(j, length(trex[k])) for (j, k) in enumerate(ks)])
    return (x = unit_input(U, us), A = set_means(js, length(ks)), set = set, target = t.cond_target[t.ex_cond[ex]], plate = t.well_plate[t.ex_well[ex]],
            y = (t.Y[:, ex] .- ys.mu) ./ ys.sd)
end
dev_batch(b) = (x = dev(b.x), A = dev(b.A), set = dev(b.set), target = dev(b.target), plate = dev(b.plate), y = dev(b.y))

# encoder chunks of micro units; padded single cells sorted by length, each chunk trimmed to its longest cell (length-grouped batching as Geneformer / HF
# group_by_length; exact: padding is masked and pooled out)
unit_chunks(x, n::Integer, micro::Integer) = (l = pad_len(x); p = isnothing(l) ? collect(1:n) : sortperm(l); [p[s:min(s + micro - 1, n)] for s in 1:micro:n])
chunk_units(x, c) = x[:, c]
chunk_units(x::TopkInput, c) = isnothing(x.len) ? x[:, c] : (L = Int(maximum(x.len[c])); TopkInput(x.ids[1:L, c], x.v[1:L, c], x.len[c]))

# set encodings (D x sets) with the encoder run on micro units at a time (micro = 0: all at once)
set_encode(m, x, A, micro::Integer) = micro <= 0 || micro >= size(A, 1) ? unit_encode(m, x) * A :
    sum(unit_encode(m, chunk_units(x, c)) * A[c, :] for c in unit_chunks(x, size(A, 1), micro))

# MSE gradient; micro > 0 runs the encoder on micro units at a time: set encodings first without gradient, then each chunk's encoder gradient from the loss
# gradient of the set encodings; the two passes share dropout masks (each chunk seeded with seed + chunk index), so the gradient is exact with dropout too
function _lvl3_grad(model, b, micro::Integer; seed::Integer = rand(UInt32))
    if micro <= 0 || micro >= size(b.A, 1)
        r = Flux.withgradient(m -> Flux.mse(m(b.x, b.A, b.set, b.target, b.plate), b.y), model); return r.val, r.grad[1]
    end
    cs = unit_chunks(b.x, size(b.A, 1), micro); H = nothing
    for (i, c) in enumerate(cs); seed_all!(Int(seed) + i); h = unit_encode(model, chunk_units(b.x, c)) * b.A[c, :]; H = isnothing(H) ? h : H + h; end
    r = Flux.withgradient((m, h) -> Flux.mse(set_head(m, NNlib.gather(h, b.set), b.target, b.plate), b.y), model, H)
    g = r.grad[1]; gh = r.grad[2]
    for (i, c) in enumerate(cs)
        xc = chunk_units(b.x, c); Ac = b.A[c, :]; seed_all!(Int(seed) + i)
        g = Flux.Zygote.accum(g, Flux.gradient(m -> sum((unit_encode(m, xc) * Ac) .* gh), model)[1])
    end
    return r.val, g
end

# per-example predictions (genes x exs, raw scale), each set encoded once (micro units per encoder pass, max_units per head pass); single cells: the set's first ncell
# cells (0 = all) in subsets of at most n, predictions averaged over subsets
function lvl3_predict(m, t::Lvl3Task, U::Lvl3Units, sets, ys, exs; n::Integer = 0, ncell::Integer = 0, micro::Integer = 0, max_units::Integer = 4096)
    Flux.testmode!(m)
    col = Dict(e => j for (j, e) in enumerate(exs)); ks = unique(sets.ex[exs]); byk = Dict(k => Int[] for k in ks)
    for e in exs; push!(byk[sets.ex[e]], e); end
    subs = Tuple{Int,Vector{Int}}[]
    for k in ks
        u = U.set_units[k]; U.sc && ncell > 0 && (u = u[1:min(ncell, length(u))])
        ns = U.sc && n > 0 ? cld(length(u), n) : 1
        for i in 1:ns; push!(subs, (k, u[i:ns:end])); end
    end
    nsub = Dict(k => 0 for k in ks); for (k, _) in subs; nsub[k] += 1; end
    P = zeros(Float32, size(t.Y, 1), length(exs)); i = 1
    while i <= length(subs)
        j = i; nu = length(subs[i][2])
        while j < length(subs) && nu + length(subs[j+1][2]) <= max_units; j += 1; nu += length(subs[j][2]); end
        r = i:j; us = reduce(vcat, [subs[q][2] for q in r]); js = reduce(vcat, [fill(p, length(subs[q][2])) for (p, q) in enumerate(r)])
        ex = reduce(vcat, [byk[subs[q][1]] for q in r]); set = reduce(vcat, [fill(p, length(byk[subs[q][1]])) for (p, q) in enumerate(r)])
        H = set_encode(m, dev(unit_input(U, us)), dev(set_means(js, length(r))), micro)
        Pc = Array(set_head(m, NNlib.gather(H, dev(set)), dev(t.cond_target[t.ex_cond[ex]]), dev(t.well_plate[t.ex_well[ex]])))
        for (q, e) in enumerate(ex); P[:, col[e]] .+= view(Pc, :, q) ./ nsub[sets.ex[e]]; end
        i = j + 1
    end
    Flux.trainmode!(m)
    return P .* ys.sd .+ ys.mu
end

# training loop: each step draws sets uniformly from those with training examples (pseudobulks: batch_size sets; cells: lvl3_cells_per_step / lvl3_set_size sets of
# lvl3_set_size random cells) with every training example of each; validation every eval_every steps (default 1000, as the sweeps) on lvl3_val_cells
# fixed cells per set; best = lowest validation loss (MSE on per-gene z, the training loss); always runs max_steps; test on every cell, scored for the final and best states
function train_regressor!(model, opt, t::Lvl3Task, U::Lvl3Units, sets, ys, sp, cfg::Dict; lr_scale! = nothing)
    total = cfg["max_steps"]; micro = Int(get(cfg, "micro_bs", 0)); n = U.sc ? Int(get(cfg, "lvl3_set_size", 16)) : 0
    S = U.sc ? max(1, Int(get(cfg, "lvl3_cells_per_step", 1000)) ÷ n) : Int(cfg["batch_size"])
    wu = isnothing(lr_scale!) ? 0 : Int(get(cfg, "warmup_steps", 0)); wu > 0 && lr_scale!(1 / wu)
    trex = [Int[] for _ in sets.src]; for e in sp.train; push!(trex[sets.ex[e]], e); end; trs = findall(!isempty, trex)
    eval_every = Int(get(cfg, "eval_every", 1000)); vcells = Int(get(cfg, "lvl3_val_cells", 1000))
    ev = cond_exs(t, sp.val); et = cond_exs(t, sp.test); Yv = t.Y[:, ev]
    pred(exs, nc) = lvl3_predict(model, t, U, sets, ys, exs; n, ncell = nc, micro = Int(get(cfg, "eval_bs", 256)))
    rng = MersenneTwister(cfg["seed"]); drng = MersenneTwister(cfg["seed"] + 1); Flux.trainmode!(model)   # drng: dropout seeds of micro-batched steps (own stream)
    curve = NamedTuple[]; best = (loss = Inf, step = 0); best_state = nothing; step = 0; losses = Float64[]; t0 = time()
    while step < total
        b = lvl3_batch(U, trs[rand(rng, 1:length(trs), S)], trex, t, ys, rng, n)
        l, g = _lvl3_grad(model, dev_batch(b), micro; seed = rand(drng, UInt32))
        Flux.update!(opt, model, g); push!(losses, l); step += 1
        wu > 0 && step < wu && lr_scale!((step + 1) / wu)
        (step % eval_every == 0 || step == total) || continue
        Pv = pred(ev, vcells); vl = mean(abs2, (Pv .- Yv) ./ ys.sd); vm = mean(abs2, Pv .- Yv); vr = score_summary(score_lvl3(t, sp.val, Pv))
        ep = step * S / length(trs)
        push!(curve, (step = step, epoch = ep, train = mean(losses), val_loss = vl, val_mse = vm, val_r = vr))
        @printf("step %d (epoch %.2f) train %.4f val loss %.4f mse %.5f per-gene r %.4f | %.0f s\n", step, ep, mean(losses), vl, vm, vr, time() - t0); flush(stdout)
        log_wandb(cfg, Dict("step" => step, "epoch" => ep, "train_loss" => mean(losses), "val_loss" => vl, "val_mse" => vm, "val_r" => vr, "best_val_loss" => min(best.loss, vl)))
        losses = Float64[]
        vl < best.loss && (best = (loss = vl, step = step); best_state = deepcopy(Flux.state(cpu(model))))
    end
    wall = time() - t0
    tcells = Int(get(cfg, "lvl3_test_cells", 0))   # 0 = every cell (smoke tests only cap it)
    p_final = pred(et, tcells); final_state = deepcopy(Flux.state(cpu(model)))
    Flux.loadmodel!(model, best_state); p_best = pred(et, tcells)
    return (curve = curve, steps = step, wall = wall, best = best, final_state = final_state, best_state = best_state, p_final = p_final, p_best = p_best,
            sets_per_step = S, set_size = n)
end

# IDs-only prediction (target + plate + target x plate means of the training examples): the base of the drug part
lvl3_ids_predict(t::Lvl3Task, train, exs) = lvl3_kernel_predict(Lvl3Kernel(t, train, zeros(length(t.wells), length(t.wells))), t, exs, nothing)

# shared setup: task, split (cfg split, 1-5), sets, ID-only base of the test examples, replicate ceiling
function lvl3_setup(cfg::Dict)
    t = lvl3_load(cfg); s = split_index(t, get(cfg, "split", 1)); sp = lvl3_split(t, s); sets = lvl3_sets(t)
    return t, s, sp, sets, lvl3_ids_predict(t, sp.train, cond_exs(t, sp.test)), lvl3_ceiling(t)
end

# test summary: 5 uM headline (plate-adjusted per-gene r, share of the ceiling, RMSE), raw per-gene r over every dose and at 5 uM, drug part at 5 uM
function lvl3_summary(t::Lvl3Task, conds, P, base, ceil; dose::AbstractString = "5.0 uM")
    sc = score_lvl3(t, conds, P; base); sp = score_lvl3_plate(t, conds, P; dose, ceiling = ceil); s5 = filter(x -> x["dose"] == dose, sc)
    return (plate_r = score_summary(sp, "median_r_plate"), share = plate_share(sp), rmse = isempty(s5) ? NaN : mean(sqrt(x["mse"]) for x in s5),
            raw = score_summary(sc), raw5 = score_summary(s5), drug5 = score_summary(s5, "median_r_drug")), sc, sp
end

lvl3_arm(cfg::Dict) = get(cfg, "dataset", "pb") == "sc" ? "sc$(Int(get(cfg, "lvl3_set_size", 16)))" : "pb"

# lvl3 finetune: scratch / random / pretrained encoder (top-k tokens, as the checkpoint), Regressor head; dataset = pb (pseudobulk arm) or sc (single-cell arm)
function finetune_lvl3(cfg::Dict; data::Union{Nothing,TahoeData} = nothing)
    set_math!(cfg)
    seed = cfg["seed"]; lr = Float64(cfg["lr"]); mode = cfg["mode"]; input = parse_input(cfg["input"]); drop = Float64(cfg["drop_prob"])
    get(cfg, "tokens", "topk") == "topk" || error("lvl3 reads top-k tokens (tokens = topk)")
    cfg = merge(cfg, Dict("tokens" => "topk")); obj_name = "none"; pex = Dict{String,Any}("init_scheme" => get(cfg, "init", "default"), "x_mean" => 0.0, "x_sd" => 1.0)
    if mode in ("pretrained", "random")
        pcfg = ckpt_config(cfg["ckpt"])
        token_set(pcfg) == "topk" || error("lvl3 needs a top-k checkpoint, got tokens $(token_set(pcfg))")
        haskey(cfg, "topk_rule") && topk_rule(cfg) != topk_rule(pcfg) && error("checkpoint topk_rule $(topk_rule(pcfg)) != finetune topk_rule $(cfg["topk_rule"])")
        cfg = merge(cfg, Dict("norm" => get(pcfg, "norm", "pre"), "etf_scale" => get(pcfg, "etf_scale", "raw")), delete!(ckpt_input_cfg(pcfg), "input"))
    end
    t, s, sp, sets, base, ceil = lvl3_setup(cfg)
    U, d = lvl3_units(cfg, t, sets, sp; data); G = size(t.Y, 1)
    if mode == "scratch"
        seed_all!(seed)
        enc = Encoder(input; n_genes = length(d.full.medians), n_ranks = Int(get(cfg, "top_k", 1024)), embed_dim = cfg["embed_dim"], hidden_dim = cfg["hidden_dim"],
                      n_heads = cfg["n_heads"], n_layers = cfg["n_layers"], drop_prob = drop, norm = cfg["norm"])
        if get(cfg, "init", "default") != "default"
            # input scale from up to 2000 random units of the sets with training examples (as lvl1 / lvl2: training samples)
            us = unique(reduce(vcat, U.set_units[unique(sets.ex[sp.train])])); v = real_values(unit_input(U, length(us) > 2000 ? sample(MersenneTwister(seed), us, 2000; replace = false) : us))
            pex["x_mean"], pex["x_sd"] = Float64(mean(v)), Float64(std(v)); init_encoder!(enc, Symbol(cfg["init"]); seed, x_mean = pex["x_mean"], x_sd = pex["x_sd"])
        end
    elseif mode in ("pretrained", "random")
        enc, pcfg, pex = load_encoder(cfg["ckpt"]; random = (mode == "random"), init_seed = get(cfg, "init_seed", 0))
        pcfg["input"] == cfg["input"] || error("checkpoint input $(pcfg["input"]) != finetune input $(cfg["input"])")
        n_genes(enc) == length(d.full.medians) || error("checkpoint gene table $(n_genes(enc)) != $(length(d.full.medians)) genes")
        enc = set_dropout(enc, drop); obj_name = pcfg["objective"]; seed_all!(seed)
    else
        error("mode must be scratch, pretrained or random")
    end
    ys = lvl3_ystats(t, sp.train)
    model = to_device(lvl3_init_ids!(Regressor(enc, length(t.targets), length(t.plates), G; hidden_dim = Int(get(cfg, "head_dim", cfg["hidden_dim"])), drop_prob = drop), t, sp.train, ys))
    opt = lvl3_no_decay!(Flux.setup(Optimisers.AdamW(lr, (0.9, 0.999), Float64(get(cfg, "weight_decay", 0.0))), model))
    lr_scale!(x) = Optimisers.adjust!(opt, lr * x)
    name = get(cfg, "run_name", (obj_name == "none" ? "$(mode)_$(cfg["input"])" : "$(mode)_$(obj_name)_$(cfg["input"])") * "_lvl3_$(lvl3_arm(cfg))")
    dir = run_dir(cfg, "finetune", name); cfg = merge(cfg, Dict("wandb_name" => "$(name)_s$(seed)_split$(t.seeds[s])"))
    @printf("finetune %s | %s, split %s | %d sets (train %d) | train %d examples, val %d test %d conditions | dir %s\n", name, t.name, t.seeds[s], length(sets.src),
            length(unique(sets.ex[sp.train])), length(sp.train), length(sp.val), length(sp.test), dir)
    r = train_regressor!(model, opt, t, U, sets, ys, sp, cfg; lr_scale!)
    # finetuned encoders as checkpoints that load_encoder and the probe read (<dir>/final, <dir>/best), as finetune() for lvl1 / lvl2
    if get(cfg, "save_model", true)
        ex = Dict{String,Any}("n_genes" => length(d.full.medians), "n_ranks" => Int(get(cfg, "top_k", 1024)), "tokens" => "topk", "init_scheme" => string(pex["init_scheme"]),
                              "x_mean" => pex["x_mean"], "x_sd" => pex["x_sd"], "stage" => "finetune", "level" => "lvl3", "mode" => mode, "git" => git_hash(), "gpu" => gpu_name())
        for (k, st) in (("final", r.final_state), ("best", r.best_state))
            Flux.loadmodel!(model, st); save_checkpoint(joinpath(dir, k), model.encoder, merge(cfg, Dict("objective" => obj_name)); extra = merge(ex, Dict("step" => k == "final" ? r.steps : r.best.step)))
        end
    end
    return save_regression_run(dir, cfg, r, t, s, sp, base, ceil, (name = name, input = cfg["input"], mode = mode, objective = obj_name))
end

# lvl3 MLP baselines on the reference units: emlp (top-k values, z with standardize) / rmlp (top-k rank features); ids / ridge / linear: scripts/lvl3_baselines.jl
function baseline_lvl3(cfg::Dict; data::Union{Nothing,TahoeData} = nothing)
    set_math!(cfg)
    model_name = cfg["model"]; model_name in ("emlp", "rmlp") || error("lvl3 baseline model must be emlp or rmlp (ids / ridge / linear: scripts/lvl3_baselines.jl), got $model_name")
    seed = cfg["seed"]; lr = Float64(cfg["lr"]); drop = Float64(get(cfg, "drop_prob", 0.0)); wd = Float64(get(cfg, "weight_decay", 0.0))
    t, s, sp, sets, base, ceil = lvl3_setup(cfg)
    U, d = lvl3_units(cfg, t, sets, sp; model = model_name, data); G = size(t.Y, 1)
    seed_all!(seed)
    ys = lvl3_ystats(t, sp.train)
    model = to_device(lvl3_init_ids!(MLPRegressor(length(d.full.medians), length(t.targets), length(t.plates), G; hidden_dim = Int(get(cfg, "mlp_hidden_dim", 1024)),
                                                  n_layers = Int(get(cfg, "n_layers", 2)), drop_prob = drop), t, sp.train, ys))
    opt = lvl3_no_decay!(Flux.setup(Optimisers.AdamW(lr, (0.9, 0.999), wd), model))
    name = get(cfg, "run_name", "$(model_name)$(model_name == "emlp" && _flag(get(cfg, "standardize", false)) ? "_z" : "")_lvl3_$(lvl3_arm(cfg))")
    dir = run_dir(cfg, "baseline", name); cfg = merge(cfg, Dict("wandb_name" => "$(name)_s$(seed)_split$(t.seeds[s])", "job_type" => "baseline"))
    @printf("baseline %s | %s, split %s | MLP %d params | lr %.3g | dir %s\n", name, t.name, t.seeds[s], length(Flux.destructure(model)[1]), lr, dir)
    r = train_regressor!(model, opt, t, U, sets, ys, sp, cfg)
    return save_regression_run(dir, cfg, r, t, s, sp, base, ceil, (name = name, input = baseline_input_name(model_name), mode = "baseline", objective = model_name))
end

# save states, test predictions and per-target scores, curve, config and the results row (results/finetune_lvl3.tsv)
function save_regression_run(dir::String, cfg::Dict, r, t::Lvl3Task, s::Int, sp, base, ceil, row_head::NamedTuple)
    (fs, fsc, fsp), (bs, bsc, bsp) = lvl3_summary(t, sp.test, r.p_final, base, ceil), lvl3_summary(t, sp.test, r.p_best, base, ceil)
    get(cfg, "save_model", true) && jldsave(joinpath(dir, "model.jld2"); final = r.final_state, best = r.best_state, config = cfg)
    jldsave(joinpath(dir, "preds.jld2"); preds_final = Float16.(r.p_final), preds_best = Float16.(r.p_best), test_conditions = sp.test, test_examples = cond_exs(t, sp.test),
            targets = t.targets, scores_final = fsc, scores_best = bsc, plate_final = fsp, plate_best = bsp)
    write_curve(joinpath(dir, "curve.tsv"), r.curve)
    open(io -> TOML.print(io, Dict(k => v for (k, v) in cfg if v isa Union{Number,String,Bool})), joinpath(dir, "config.toml"), "w")
    row = merge((dataset = get(cfg, "dataset", "pb"),), row_head, (level = "lvl3", arm = lvl3_arm(cfg), set_size = r.set_size, sets_per_step = r.sets_per_step,
           seed = cfg["seed"], split = t.seeds[s], task = t.name, steps = r.steps, best_step = r.best.step, best_val_loss = r.best.loss,
           final_plate_r = fs.plate_r, best_plate_r = bs.plate_r, final_share = fs.share, best_share = bs.share, final_rmse = fs.rmse, best_rmse = bs.rmse,
           final_raw = fs.raw, best_raw = bs.raw, final_raw5 = fs.raw5, best_raw5 = bs.raw5, final_drug5 = fs.drug5, best_drug5 = bs.drug5,
           gpu = gpu_name(), job = get(ENV, "SLURM_JOB_ID", "local"), wall_s = round(Int, r.wall), git = git_hash(), dir = dir))
    append_row(joinpath(cfg["results_dir"], "finetune_lvl3.tsv"), row)
    log_wandb_summary(cfg, Dict("best_plate_r" => bs.plate_r, "best_share" => bs.share, "best_rmse" => bs.rmse, "final_plate_r" => fs.plate_r))
    @printf("test 5 uM plate-adjusted r final %.4f best %.4f (step %d, share %.2f, rmse %.4f) | raw r best %.4f | drug part best %.4f | %.0f s\n",
            fs.plate_r, bs.plate_r, r.best.step, bs.share, bs.rmse, bs.raw, bs.drug5, r.wall)
    return row
end

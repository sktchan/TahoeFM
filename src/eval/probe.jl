# frozen encoder probe: shrinkage LDA on mean-pooled layer states for drug, drug after cell-line centring, cell line, and the moa readout on held-out drugs

const PROBE_COLS = ["drug_h2", "drug_clc_h2", "drug_meanstd", "cell_h2", "drug_all", "drug_clc_all", "cell_all", "drug_h0", "drug_h1"]

# encoder to probe and its input name; random[:seed] = default arch, Random.seed!(seed), default init (as the old
# random:seed); n_ids = gene table rows, n_ranks = RTF rank table rows
function probe_encoder(ckpt::AbstractString, input_name::AbstractString, n_ids::Int;
                       n_ranks::Int = n_ids, random::Bool = false, init_seed::Int = 0)
    if startswith(ckpt, "random")
        seed = occursin(':', ckpt) ? parse(Int, split(ckpt, ':')[2]) : 0
        Random.seed!(seed)
        enc = Encoder(parse_input(input_name); n_genes=n_ids, n_ranks,
                      embed_dim=DEFAULTS["embed_dim"], hidden_dim=DEFAULTS["hidden_dim"],
                      n_heads=DEFAULTS["n_heads"], n_layers=DEFAULTS["n_layers"], drop_prob=0.1)
        return enc, input_name, DEFAULTS
    end
    enc, pt_cfg, _ = load_encoder(ckpt; random, init_seed)
    return enc, pt_cfg["input"], pt_cfg
end

# pooled token states of every layer and the last layer's token sd (D x n_samples each)
function pooled_states(enc::Encoder, Xin; bs::Int = 50)
    model = eval_device(enc)
    D = embed_dim(enc)
    n_samples = size(Xin, 2)
    n_layers = length(enc.layers.layers)
    pools = [zeros(Float32, D, n_samples) for _ in 0:n_layers]
    sd_last = zeros(Float32, D, n_samples)
    for start in 1:bs:n_samples
        cols = start:min(start + bs - 1, n_samples)
        states = token_states(model, dev(Xin[:, cols]))
        for l in eachindex(states)
            pools[l][:, cols] .= Array(meanpool(states[l]))
        end
        sd_last[:, cols] .= Array(dropdims(std(states[end], dims=2, corrected=false), dims=2))
    end
    return pools, sd_last
end

# input reference for topk tokens, on the top_k genes most often in the train columns' top-k sets: graded top-k rank
# features (rtf), or the tokens' values (etf, vals = top_k x cols), 0 off the sample's top-k
function topk_reference(tahoe::TahoeData, cols, train, top_k::Int; vals::Union{Nothing,AbstractMatrix} = nothing)
    ids = tahoe.topk.ids[1:top_k, cols]
    gene_count = zeros(Int, length(tahoe.full.medians))
    for j in train, slot in 1:top_k
        gene_count[ids[slot, j]] += 1
    end
    kept_genes = sort(partialsortperm(gene_count, 1:top_k; rev=true))
    gene_row = zeros(Int, length(gene_count))   # output row of each kept gene, 0 = not kept
    gene_row[kept_genes] .= 1:top_k
    F = zeros(Float32, top_k, length(cols))
    for j in axes(ids, 2), slot in 1:top_k
        if (out_row = gene_row[ids[slot, j]]) > 0
            F[out_row, j] = isnothing(vals) ? Float32((top_k + 1 - slot) / top_k) : Float32(vals[slot, j])
        end
    end
    return F
end

# subtract per-key means over the ref columns of the key; a key with < 10 ref columns uses its fallback columns (probe:
# train + val, never test), none left = uncentred
function centre_by(F::AbstractMatrix, key::AbstractVector, ref::AbstractVector{Bool}; fallback::AbstractVector{Bool} = ref)
    centred = similar(F, Float32)
    key_cols = Dict{eltype(key),Vector{Int}}()
    for (j, k) in enumerate(key)
        push!(get!(key_cols, k, Int[]), j)
    end
    for cols in values(key_cols)
        ref_cols = filter(j -> ref[j], cols)
        if length(ref_cols) < 10
            ref_cols = filter(j -> fallback[j], cols)
        end
        centred[:, cols] .= isempty(ref_cols) ? F[:, cols] : F[:, cols] .- mean(view(F, :, ref_cols), dims=2)
    end
    return centred
end

# moa readout setup (DESIGN_v2 7.3): moa classes with >= min_drugs of the lvl2 drugs; 5 folds of drugs within each
# class; used columns = fit (train + val) columns of those drugs
function moa_setup(meta::NamedTuple, drugs::AbstractVector{<:AbstractString}, cols, fit; min_drugs::Int = 4, seed::Int = 1)
    # moa of each drug: from the probe columns, else from any sample of the drug
    drug_moa = Dict{String,String}()
    for c in cols
        drug_moa[meta.drug[c]] = meta.moa[c]
    end
    for (i, drug) in enumerate(meta.drug)
        if !haskey(drug_moa, drug)
            drug_moa[drug] = meta.moa[i]
        end
    end
    class_drugs = Dict{String,Vector{String}}()
    for drug in drugs
        c = get(drug_moa, drug, "")
        if !(c in ("", "unclear"))
            push!(get!(class_drugs, c, String[]), drug)
        end
    end
    classes = sort([c for (c, members) in class_drugs if length(members) >= min_drugs])
    class_id = Dict(c => i for (i, c) in enumerate(classes))
    fold = Dict{String,Int}()
    drug_class = Dict{String,Int}()
    for c in classes, (i, drug) in enumerate(shuffle(Xoshiro(seed), sort(class_drugs[c])))
        fold[drug] = mod1(i, 5)
        drug_class[drug] = class_id[c]
    end
    use = [j for j in fit if haskey(drug_class, meta.drug[cols[j]])]
    drug = meta.drug[cols[use]]
    return (
        K = length(classes), cls = classes, use = use, y = [drug_class[x] for x in drug], fold = [fold[x] for x in drug],
        drug = drug, pos = meta.pos[cols[use]], ndrugs = length(unique(drug)),
    )
end

_balacc(correct, y) = isempty(y) ? NaN : mean(mean(correct[y .== c]) for c in unique(y))

# bootstrap se of the balanced accuracy, resampling drugs within class
function _moa_se(correct, moa; B::Int = 500, seed::Int = 1)
    drug_list = unique(moa.drug)
    drug_id = Dict(x => i for (i, x) in enumerate(drug_list))
    drug_correct = zeros(length(drug_list))
    drug_n = zeros(length(drug_list))
    drug_cls = zeros(Int, length(drug_list))
    for j in eachindex(correct)
        k = drug_id[moa.drug[j]]
        drug_correct[k] += correct[j]
        drug_n[k] += 1
        drug_cls[k] = moa.y[j]
    end
    class_drugs = [findall(==(k), drug_cls) for k in 1:moa.K]
    rng = Xoshiro(seed)
    boot = zeros(B)
    for b in 1:B
        boot[b] = mean(begin
                           draw = rand(rng, class_drugs[k], length(class_drugs[k]))
                           sum(drug_correct[draw]) / sum(drug_n[draw])
                       end
                       for k in 1:moa.K if !isempty(class_drugs[k]))
    end
    return std(boot)
end

# moa readout of features F (columns = probe columns, already centred): out-of-fold shrinkage LDA per alpha, alpha
# cross-fitted over drug halves; balanced accuracy and se
function moa_readout(F::AbstractMatrix, moa)
    moa.K < 2 && return (bal = NaN, se = NaN)
    F_used = F[:, moa.use]
    oof_preds = zeros(Int, length(moa.use), length(LDA_ALPHAS))   # out-of-fold predictions per alpha
    for fold_id in 1:5
        test_rows = findall(moa.fold .== fold_id)
        train_rows = findall(moa.fold .!= fold_id)
        isempty(test_rows) && continue
        Z = lda_zprep(F_used, train_rows)
        oof_preds[test_rows, :] = lda_alpha_preds(Z[:, train_rows], moa.y[train_rows], Z[:, test_rows], moa.K)
    end
    # each drug half is scored with the alpha best on the other half
    drug_order = shuffle(Xoshiro(1), sort(unique(moa.drug)))
    half_a_drugs = Set(drug_order[1:div(length(drug_order), 2)])
    in_half_a = [x in half_a_drugs for x in moa.drug]
    alpha_balacc(rows) = [_balacc(oof_preds[rows, a] .== moa.y[rows], moa.y[rows]) for a in axes(oof_preds, 2)]
    best_a = argmax(alpha_balacc(in_half_a))
    best_b = argmax(alpha_balacc(.!in_half_a))
    correct = similar(moa.y, Bool)
    correct[in_half_a] .= oof_preds[in_half_a, best_b] .== moa.y[in_half_a]
    correct[.!in_half_a] .= oof_preds[.!in_half_a, best_a] .== moa.y[.!in_half_a]
    return (bal = _balacc(correct, moa.y), se = _moa_se(correct, moa))
end

# position-only moa baseline: majority class of the fit drugs' PBs at the same plate position
function moa_position(moa)
    moa.K < 2 && return NaN
    pos_pred = zeros(Int, length(moa.use))
    for fold_id in 1:5
        # class counts per plate position over the other folds
        pos_counts = zeros(Int, moa.K, 96)
        for j in eachindex(moa.y)
            if moa.fold[j] != fold_id
                pos_counts[moa.y[j], moa.pos[j] + 1] += 1
            end
        end
        for j in eachindex(moa.y)
            if moa.fold[j] == fold_id
                pos_pred[j] = sum(pos_counts[:, moa.pos[j] + 1]) == 0 ? 0 : argmax(pos_counts[:, moa.pos[j] + 1])
            end
        end
    end
    return _balacc(pos_pred .== moa.y, moa.y)
end

function run_probe(cfg::Dict; data::Union{Nothing,TahoeData} = nothing)
    get(cfg, "dataset", "pb") == "pb" || error("the probe is not ported to dataset = $(cfg["dataset"]) yet")
    t_start = time()
    name = string(cfg["name"])
    ckpt = String(rstrip(string(cfg["ckpt"]), '/'))
    max_train = get(cfg, "ntr", 60000)
    max_val = get(cfg, "nva", 10000)
    batch_size = get(cfg, "probe_bs", 50)
    notes = string(get(cfg, "notes", ""))
    is_input = ckpt == "input"
    pos_mode = pos_method(get(cfg, "pos_correct", false))
    correct_pos = !isnothing(pos_mode)
    # token settings: a checkpoint's own, else the cfg's (input, tokens, top_k)
    input_cfg = if is_input || startswith(ckpt, "random")
        merge(cfg, Dict("tokens" => token_set(cfg)))
    else
        merge(cfg, ckpt_input_cfg(ckpt_config(ckpt)))
    end
    token_kind = input_cfg["tokens"]
    tahoe = cfg_data(input_cfg, data)
    n_ids, n_rows = token_dims(tahoe, input_cfg)

    # lvl2 split exactly as finetune; cell line = lvl1 label of the same samples
    idx, y, drug_names = labels(tahoe, "lvl2")
    splits = finetune_split(tahoe, idx)
    @printf("lvl2 split: train %d val %d test %d (%d drugs) | %s tokens%s\n",
            length(splits.train), length(splits.val), length(splits.test), length(drug_names), token_kind,
            correct_pos ? " | position-corrected ($pos_mode)" : "")
    # random subsets of train and val (fixed seeds), all of test
    train_pick = sort(randperm(MersenneTwister(1), length(splits.train))[1:min(max_train, length(splits.train))])
    val_pick = sort(randperm(MersenneTwister(2), length(splits.val))[1:min(max_val, length(splits.val))])
    pos = vcat(splits.train[train_pick], splits.val[val_pick], splits.test)
    cols = idx[pos]
    y_drug = y[pos]
    n_drugs = length(drug_names)
    cell_names = tahoe.meta.cell_line[cols]
    cell_lines = sort(unique(cell_names))
    cell_id = Dict(c => i for (i, c) in enumerate(cell_lines))
    y_cell = [cell_id[c] for c in cell_names]
    n_cell_lines = length(cell_lines)
    n_train, n_val, n_test = length(train_pick), length(val_pick), length(splits.test)
    # columns of the probe matrices: train, then val, then test
    train_cols, val_cols, test_cols = 1:n_train, n_train+1:n_train+n_val, n_train+n_val+1:n_train+n_val+n_test
    @printf("probe sizes: train %d val %d test %d | drugs %d cell lines %d\n", n_train, n_val, n_test, n_drugs, n_cell_lines)

    gpu = "cpu"
    t_fwd = 0.0
    if is_input
        input = string(cfg["input"])
        F = if input == "etf" && token_kind == "topk"
            # the top-k tokens' ETF values (as model_input: etf_scale raw or gene z) on the n_rows most frequent train
            # top-k genes, z-scored on the probe-train columns
            topk_vals = topk_reference(
                tahoe, cols, train_cols, n_rows;
                vals = topk_scale(raw_input(tahoe, cols, input_cfg), tahoe, get(input_cfg, "etf_scale", "raw")),
            )
            z_mu = mean(topk_vals[:, train_cols], dims=2)
            z_sd = std(topk_vals[:, train_cols], dims=2)
            z_sd[z_sd .< 1f-6] .= 1f0
            (topk_vals .- z_mu) ./ z_sd
        elseif input == "etf"
            X_train = tahoe.X[:, idx[splits.train]]
            z_mu = vec(mean(X_train, dims=2))
            z_sd = vec(std(X_train, dims=2))
            z_sd[z_sd .< 1f-6] .= 1f0
            X_train = nothing
            (tahoe.X[:, cols] .- z_mu) ./ z_sd
        elseif input == "rtf"
            if token_kind == "topk"
                topk_reference(tahoe, cols, train_cols, n_rows)
            else
                rank_features(gene_ranks(tahoe.X[:, cols], tahoe.medians), tahoe.X[:, cols])
            end
        elseif input == "raw"
            tahoe.X[:, cols]
        else
            error("input reference must be etf (z), rtf (rank) or raw, got $input")
        end
        if correct_pos
            F = pos_correct(F, tahoe.meta, cols, train_cols; method = pos_mode)
        end
        F_pca = pca_project(F, train_cols, 256)
        pools = [F_pca, F_pca, F_pca]
        sd_last = nothing
        if token_kind == "topk"
            notes = join(filter(!isempty, [
                "$(input == "etf" ? "top-k values" : "graded top-k ranks") on the $n_rows genes most often in probe-train top-k sets",
                notes,
            ]), "; ")
        end
        println("input reference ($input, $token_kind): $(size(F, 1)) dims; h2 columns = PCA256 fit on probe train, *_all columns = all dims",
                token_kind == "topk" ? "; " * notes : "")
    else
        enc, input, pt_cfg = probe_encoder(
            ckpt, string(get(cfg, "input", "")), n_ids;
            n_ranks=n_rows, random=get(cfg, "random", false), init_seed=get(cfg, "init_seed", 0),
        )
        Xin = model_input(parse_input(input), raw_input(tahoe, cols, input_cfg), tahoe, pt_cfg)
        fwd_start = time()
        pools, sd_last = pooled_states(enc, Xin; bs = batch_size)
        t_fwd = time() - fwd_start
        gpu = gpu_name()
        @printf("forward %.0f s (%.2f ms/sample) on %s\n", t_fwd, 1000 * t_fwd / size(Xin, 2), gpu)
        flush(stdout)
        Xin = nothing
        emb_dir = joinpath(cfg["results_dir"], "probe_emb")
        mkpath(emb_dir)
        jldsave(
            joinpath(emb_dir, "$name.jld2"); pools, std_last=sd_last, ydrug=y_drug, ycell=y_cell, cell_lines, sample_idx=cols,
            ntr=n_train, nva=n_val, nte=n_test, ckpt, input, tokens=token_kind,
        )
        if correct_pos
            pools = [pos_correct(pool, tahoe.meta, cols, train_cols; method = pos_mode) for pool in pools]
            sd_last = pos_correct(sd_last, tahoe.meta, cols, train_cols; method = pos_mode)
        end
    end
    meta = tahoe.meta
    tahoe = nothing
    GC.gc()

    # readouts, each (val acc, test acc, alpha, test predictions)
    lda_start = time()
    readout(F, y_class, n_classes) = lda_readout(F, y_class, n_classes, train_cols, val_cols, test_cols)
    # drug readout after removing each cell line's mean (fit on train) and scaling to unit sd
    function centred_drug(F)
        Z = lda_zprep(F, train_cols)
        cell_means, _ = lda_group_means(Z[:, train_cols], y_cell[train_cols], n_cell_lines)
        R = Z .- cell_means[:, y_cell]
        resid_sd = std(R[:, train_cols], dims=2)
        resid_sd[resid_sd .< 1e-12] .= 1
        R ./= resid_sd
        return shrink_lda(R[:, train_cols], y_drug[train_cols], R[:, val_cols], y_drug[val_cols],
                          R[:, test_cols], y_drug[test_cols], n_drugs)
    end
    no_readout = (NaN, NaN, NaN, Int[])
    h_last = pools[end]
    all_states = is_input ? F : vcat(pools..., sd_last)
    results = if is_input
        Dict(
            "drug_h2" => readout(h_last, y_drug, n_drugs),
            "drug_clc_h2" => centred_drug(h_last),
            "drug_meanstd" => no_readout,
            "cell_h2" => readout(h_last, y_cell, n_cell_lines),
            "drug_all" => readout(F, y_drug, n_drugs),
            "drug_clc_all" => centred_drug(F),
            "cell_all" => readout(F, y_cell, n_cell_lines),
            "drug_h0" => no_readout,
            "drug_h1" => no_readout,
        )
    else
        Dict(
            "drug_h2" => readout(h_last, y_drug, n_drugs),
            "drug_clc_h2" => centred_drug(h_last),
            "drug_meanstd" => readout(vcat(h_last, sd_last), y_drug, n_drugs),
            "cell_h2" => readout(h_last, y_cell, n_cell_lines),
            "drug_all" => readout(all_states, y_drug, n_drugs),
            "drug_clc_all" => centred_drug(all_states),
            "cell_all" => readout(all_states, y_cell, n_cell_lines),
            "drug_h0" => readout(pools[1], y_drug, n_drugs),
            "drug_h1" => readout(pools[2], y_drug, n_drugs),
        )
    end
    # moa on held-out drugs: train + val columns only, features centred per (cell line, plate) on the train columns
    moa = moa_setup(meta, drug_names, cols, vcat(collect(train_cols), collect(val_cols)))
    key = collect(zip(meta.cell_line[cols], meta.plate[cols]))
    ref = falses(length(cols))
    ref[train_cols] .= true
    fallback = copy(ref)
    fallback[val_cols] .= true
    moa_h2 = moa_readout(centre_by(h_last, key, ref; fallback), moa)
    moa_all = moa_readout(centre_by(all_states, key, ref; fallback), moa)
    moa_pos = moa_position(moa)
    t_lda = time() - lda_start
    println(name, " | ", join([@sprintf("%s %.3f (val %.3f)", c, results[c][2], results[c][1]) for c in PROBE_COLS], " | "))
    @printf("moa: %d classes, %d drugs, %d PBs | h2 %.4f (se %.4f) | all %.4f (se %.4f) | position-only %.4f | chance %.4f\n",
            moa.K, moa.ndrugs, length(moa.use), moa_h2.bal, moa_h2.se, moa_all.bal, moa_all.se, moa_pos, 1 / max(moa.K, 1))

    col_names = vcat([:name, :dataset, :input, :tokens, :pos_correct, :ckpt], Symbol.(PROBE_COLS .* "_test"),
                     [:moa_h2, :moa_h2_se, :moa_all, :moa_all_se, :moa_pos, :moa_classes, :moa_drugs, :moa_pbs],
                     [:ntr, :nva, :nte, :val_accs, :gpu, :fwd_s, :lda_s, :total_s, :notes])
    col_values = vcat(
        Any[name, get(cfg, "dataset", "pb"), is_input ? "input_" * input : input, token_label(token_kind, input_cfg),
            correct_pos ? pos_mode : false, ckpt],
        Any[results[c][2] for c in PROBE_COLS],
        Any[moa_h2.bal, moa_h2.se, moa_all.bal, moa_all.se, moa_pos, moa.K, moa.ndrugs, length(moa.use)],
        Any[n_train, n_val, n_test],
        Any[join([@sprintf("%.4f", results[c][1]) for c in PROBE_COLS], "/"), replace(gpu, ' ' => '_'),
            round(Int, t_fwd), round(Int, t_lda), round(Int, time() - t_start), isempty(notes) ? "-" : notes],
    )
    row = NamedTuple{Tuple(col_names)}(Tuple(col_values))
    append_row(joinpath(cfg["results_dir"], "probe.tsv"), row)
    println("appended to ", joinpath(cfg["results_dir"], "probe.tsv"))
    return row
end

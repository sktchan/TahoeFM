# health checks of a pretrained encoder against its init checkpoint: activation spread, variance shares, weight change, pretext vs trivial, lrecon target lookups

# lrecon: a gene-id lookup of the target below this fraction of trivial = target_shortcut (the gene id of a hidden token
# is visible; its slot is
# not: the slot lookup is reported only, it measures how much of the target is the hidden rank)
const LOOKUP_MAX = 0.95

# flat Float64 vector of all trainable arrays
function _flat(m)
    arrays = [vec(Float64.(Array(x))) for x in Flux.trainables(m)]
    return isempty(arrays) ? Float64[] : reduce(vcat, arrays)
end
_relchg(w, w0) = norm(w .- w0) / norm(w0)
# rms change of the seed-independent init entries (equal in b0 and br, two inits of different seeds: LayerNorm, zero biases)
function _detchg(b, b0, br)
    w, w0, wr = _flat(b), _flat(b0), _flat(br)
    same = w0 .== wr
    return any(same) ? norm(w[same] .- w0[same]) / sqrt(count(same)) : NaN
end
# named weight blocks: value and gene embeddings, then each transformer layer
_blocks(enc::Encoder) = vcat([("value", enc.value), ("gene", enc.gene)], [("L$i", layer) for (i, layer) in enumerate(enc.layers.layers)])

# last-layer token-state stats streamed over batches: total / sample / gene / token x sample sums of squares (balanced
# two-way split for the panel),
# plus the share of rank-position means (ranks by x / median, the old RTF position axis); topk: ids = token genes, the
# gene share then uses per-gene counts
# (unbalanced: genes appear in different numbers of samples, so the split is approximate) and ranks are the token slots
function state_stats(enc::Encoder, Xin, ranks::AbstractMatrix{<:Integer}; bs::Int = 50, ids = nothing)
    isnothing(pad_len(Xin)) || return state_stats_padded(enc, Xin, ranks; bs, ids)
    model = eval_device(enc)
    D = embed_dim(enc)
    T, N = size(Xin)   # tokens x samples
    n_gene_ids = isnothing(ids) ? T : n_genes(enc)
    sample_means = zeros(Float64, D, N)        # mean over tokens, per sample
    gene_sums = zeros(Float64, D, n_gene_ids)  # sum over samples, per gene
    gene_counts = zeros(Float64, n_gene_ids)   # tokens per gene (topk)
    rank_sums = zeros(Float64, D, T)           # sum over samples, per rank position
    h_sum = zeros(Float64, D)
    h_sq_sum = zeros(Float64, D)
    for start in 1:bs:N
        cols = start:min(start + bs - 1, N)
        h = Float64.(Array(token_states(model, dev(Xin[:, cols]))[end]))
        sample_means[:, cols] .= dropdims(mean(h, dims=2), dims=2)
        if isnothing(ids)
            gene_sums .+= dropdims(sum(h, dims=3), dims=3)
        else
            for (i, j) in enumerate(cols)
                gene_sums[:, ids[:, j]] .+= h[:, :, i]
                gene_counts[ids[:, j]] .+= 1
            end
        end
        for (i, j) in enumerate(cols)
            rank_sums[:, ranks[:, j]] .+= h[:, :, i]
        end
        h_sum .+= vec(sum(h, dims=(2, 3)))
        h_sq_sum .+= vec(sum(h .^ 2, dims=(2, 3)))
    end
    # sums of squares per dim around the grand mean mu: sample = T sum_n (mean_t h - mu)^2, gene / rank = N sum_t (mean_n h - mu)^2
    mu = h_sum ./ (N * T)
    ss_total = h_sq_sum .- N * T .* mu .^ 2
    ss_sample = T .* vec(sum((sample_means .- mu) .^ 2, dims=2))
    ss_gene = if isnothing(ids)
        N .* vec(sum((gene_sums ./ N .- mu) .^ 2, dims=2))
    else
        seen = gene_counts .> 0
        vec(sum(gene_counts[seen]' .* (gene_sums[:, seen] ./ gene_counts[seen]' .- mu) .^ 2, dims=2))
    end
    ss_rank = N .* vec(sum((rank_sums ./ N .- mu) .^ 2, dims=2))
    ss_resid = ss_total .- ss_sample .- ss_gene
    ss_all = sum(ss_total)
    return (pool_sd = median(vec(std(sample_means, dims=2))), tok_sd = median(sqrt.(max.(ss_total, 0) ./ (N * T - 1))),
            frac_sample = sum(ss_sample) / ss_all, frac_gene = sum(ss_gene) / ss_all, frac_rank = sum(ss_rank) / ss_all,
            frac_tokxsmp = sum(ss_resid) / ss_all, var_tot = ss_all / (D * T * N), var_tokxsmp = sum(ss_resid) / (D * T * N))
end

# the same decomposition over the real tokens of padded inputs (single cells): per-sample, per-gene and per-slot means
# weighted by their real-token counts
function state_stats_padded(enc::Encoder, Xin, ranks::AbstractMatrix{<:Integer}; bs::Int = 50, ids = nothing)
    model = eval_device(enc)
    D = embed_dim(enc)
    T, N = size(Xin)
    n_gene_ids = n_genes(enc)
    lens = Xin.len
    sample_means = zeros(Float64, D, N)
    gene_sums = zeros(Float64, D, n_gene_ids)
    gene_counts = zeros(Float64, n_gene_ids)
    rank_sums = zeros(Float64, D, T)
    rank_counts = zeros(Float64, T)
    h_sum = zeros(Float64, D)
    h_sq_sum = zeros(Float64, D)
    for start in 1:bs:N
        cols = start:min(start + bs - 1, N)
        h = Float64.(Array(token_states(model, dev(Xin[:, cols]))[end]))
        for (i, j) in enumerate(cols)
            n_real = Int(lens[j])
            h_j = view(h, :, 1:n_real, i)
            sample_means[:, j] .= vec(mean(h_j, dims=2))
            h_sum .+= vec(sum(h_j, dims=2))
            h_sq_sum .+= vec(sum(h_j .^ 2, dims=2))
            for slot in 1:n_real
                gene_sums[:, ids[slot, j]] .+= h_j[:, slot]
                gene_counts[ids[slot, j]] += 1
                rank_sums[:, ranks[slot, j]] .+= h_j[:, slot]
                rank_counts[ranks[slot, j]] += 1
            end
        end
    end
    total_real = sum(Float64, lens)
    mu = h_sum ./ total_real
    ss_total = h_sq_sum .- total_real .* mu .^ 2
    ss_sample = vec(sum(Float64.(lens)' .* (sample_means .- mu) .^ 2, dims=2))
    # count-weighted sum of squares of the group means (groups with no token left out)
    function weighted_ss(sums, n_obs)
        seen = n_obs .> 0
        return vec(sum(n_obs[seen]' .* (sums[:, seen] ./ n_obs[seen]' .- mu) .^ 2, dims=2))
    end
    ss_gene = weighted_ss(gene_sums, gene_counts)
    ss_rank = weighted_ss(rank_sums, rank_counts)
    ss_resid = ss_total .- ss_sample .- ss_gene
    ss_all = sum(ss_total)
    return (pool_sd = median(vec(std(sample_means, dims=2))), tok_sd = median(sqrt.(max.(ss_total, 0) ./ (total_real - 1))),
            frac_sample = sum(ss_sample) / ss_all, frac_gene = sum(ss_gene) / ss_all, frac_rank = sum(ss_rank) / ss_all,
            frac_tokxsmp = sum(ss_resid) / ss_all, var_tot = ss_all / (D * total_real), var_tokxsmp = sum(ss_resid) / (D * total_real))
end

# lrecon: cosine loss of two no-context lookups of the teacher targets (trivial 1.0): the mean target per gene id and
# per token slot, fit on the first half
# of the columns of Xin and scored on the second half (batches of 100 as pretraining); gene_centre for topk tokens
# (panel: nothing, slot = gene); tgt(enc, x) = the targets
# cosine similarity (1e-6 added to the norm product)
function _cosd(a, b)
    dot_ab = 0.0
    sq_a = 0.0
    sq_b = 0.0
    @inbounds for i in eachindex(a, b)
        dot_ab += a[i] * b[i]
        sq_a += a[i]^2
        sq_b += b[i]^2
    end
    return dot_ab / (sqrt(sq_a) * sqrt(sq_b) + 1e-6)
end
function lrecon_lookups(enc::Encoder, Xin, gene_centre;
                        bs::Int = 100, tgt = (e, x) -> isnothing(gene_centre) ? teacher_targets(e, x) : teacher_targets(e, x, gene_centre))
    model = eval_device(enc)
    N = size(Xin, 2)
    n_fit = N ÷ 2   # lookups fit on columns 1:n_fit, scored on the rest
    D = embed_dim(enc)
    T = size(Xin, 1)
    topk = Xin isa TopkInput
    n_gene_ids = topk ? n_genes(enc) : T
    targets_of(cols) = Array(tgt(model, dev(Xin[:, cols])))
    gene_ids_of(cols) = topk ? Int.(Xin.ids[:, cols]) : repeat(1:T, 1, length(cols))
    n_real_of(cols, j) = isnothing(pad_len(Xin)) ? T : Int(Xin.len[cols[j]])   # padded inputs: real slots only
    gene_sums = zeros(Float64, D, n_gene_ids)
    gene_counts = zeros(Int, n_gene_ids)
    slot_sums = zeros(Float64, D, T)
    for cols in Iterators.partition(1:n_fit, bs)
        batch_tgt = targets_of(cols)
        gene_ids = gene_ids_of(cols)
        for j in axes(batch_tgt, 3), slot in 1:n_real_of(cols, j)
            gene_sums[:, gene_ids[slot, j]] .+= view(batch_tgt, :, slot, j)
            gene_counts[gene_ids[slot, j]] += 1
            slot_sums[:, slot] .+= view(batch_tgt, :, slot, j)
        end
    end
    slot_counts = zeros(Int, T)
    for cols in Iterators.partition(1:n_fit, bs), j in eachindex(cols)
        slot_counts[1:n_real_of(cols, j)] .+= 1
    end
    gene_means = gene_sums ./ max.(gene_counts', 1)
    slot_means = slot_sums ./ max.(slot_counts', 1)
    loss_gene = 0.0
    loss_slot = 0.0
    n_scored = 0
    for cols in Iterators.partition(n_fit+1:N, bs)
        batch_tgt = targets_of(cols)
        gene_ids = gene_ids_of(cols)
        for j in axes(batch_tgt, 3), slot in 1:n_real_of(cols, j)
            target = view(batch_tgt, :, slot, j)
            gene = gene_ids[slot, j]
            loss_gene += gene_counts[gene] > 0 ? 1 - _cosd(view(gene_means, :, gene), target) : 1.0
            loss_slot += 1 - _cosd(view(slot_means, :, slot), target)
            n_scored += 1
        end
    end
    return (gene = loss_gene / n_scored, slot = loss_slot / n_scored)
end

# pretext value and trivial of a checkpoint from the run's log.tsv: init = step 0, best = its saved step, else the last row
function pretext_from_log(ckpt::AbstractString, extra::Dict)
    log_path = joinpath(dirname(ckpt), "log.tsv")
    isfile(log_path) || return NaN, NaN
    rows = [split(line, '\t') for line in readlines(log_path)]
    header = rows[1]
    rows = rows[2:end]
    isempty(rows) && return NaN, NaN
    col(k) = findfirst(==(k), header)
    target_step = basename(ckpt) == "init" ? 0 : (basename(ckpt) == "best" ? get(extra, "step", -1) : -1)
    row = if target_step >= 0
        something(findlast(x -> parse(Int, x[col("step")]) == target_step, rows), length(rows))
    else
        length(rows)
    end
    return parse(Float64, rows[row][col("val")]), parse(Float64, rows[row][col("trivial")])
end

function run_health(cfg::Dict; data::Union{Nothing,TahoeData} = nothing)
    t_start = time()
    ckpt = String(rstrip(string(cfg["ckpt"]), '/'))
    name = string(get(cfg, "name", join(splitpath(ckpt)[end-2:end], "/")))
    n_health = get(cfg, "nh", 5000)
    batch_size = get(cfg, "probe_bs", 50)
    input_cfg = merge(cfg, ckpt_input_cfg(ckpt_config(ckpt)))   # the checkpoint's token set
    tahoe = cfg_data(input_cfg, data)
    val_samples = sort(shuffle(MersenneTwister(3), pretrain_split(tahoe).val)[1:min(n_health, length(pretrain_split(tahoe).val))])
    X_raw = raw_input(tahoe, val_samples, input_cfg)
    println("health subset: $(length(val_samples)) pretrain-val samples")

    # checkpoint, its run's init/ and an unrelated init (seed + 1) of the same arch and scheme
    is_ref = basename(ckpt) == "init"
    init_dir = joinpath(dirname(ckpt), "init")
    enc, pt_cfg, extra = load_encoder(ckpt)
    enc_init, _, _ = load_encoder(init_dir)
    seed = Int(pt_cfg["seed"])
    enc_other, _, _ = load_encoder(init_dir; random=true, init_seed=seed + 1)
    enc_rebuilt, _, _ = load_encoder(init_dir; random=true, init_seed=seed)
    rebuild = maximum(abs.(_flat(enc_rebuilt) .- _flat(enc_init)))
    @printf("init rebuild from seed %d: max |diff| vs saved init %.3g\n", seed, rebuild)
    input = parse_input(pt_cfg["input"])
    Xin = model_input(input, X_raw, tahoe, pt_cfg)
    ranks = token_ranks(X_raw, tahoe)
    ids = token_genes(X_raw)
    # lrecon topk: the checkpoint's saved gene centre, else one estimated with this encoder on train PBs (init
    # checkpoints); slot norm: no centre
    is_lrecon = pt_cfg["objective"] == "lrecon"
    gene_centre = nothing
    if is_lrecon && input_cfg["tokens"] == "topk" && get(pt_cfg, "lrecon_topk_norm", "gene") == "gene"
        gene_centre = centre_from_extra(extra)
        if isnothing(gene_centre)
            train = pretrain_split(tahoe).train
            warm_cols = sort(shuffle(MersenneTwister(4), train)[1:min(LRECON_WARM, length(train))])
            gene_centre = fresh_centre(enc, model_input(input, raw_input(tahoe, warm_cols, input_cfg), tahoe, pt_cfg))
        end
    end
    tahoe = nothing
    X_raw = nothing
    GC.gc()

    # relative change of each block from the saved init: trained, another seed's init (ref), seed-independent entries (det, rms)
    blocks, blocks_init, blocks_other = _blocks(enc), _blocks(enc_init), _blocks(enc_other)
    change = Dict(n => _relchg(_flat(b), _flat(b0)) for ((n, b), (_, b0)) in zip(blocks, blocks_init))
    ref_change = Dict(n => _relchg(_flat(b), _flat(b0)) for ((n, b), (_, b0)) in zip(blocks_other, blocks_init))
    det_change = Dict(n => _detchg(b, b0, br) for ((n, b), (_, b0), (_, br)) in zip(blocks, blocks_init, blocks_other))
    layer_names = ["L$i" for i in 1:length(enc.layers.layers)]
    last_layer = layer_names[end]

    fwd_start = time()
    stats = state_stats(enc, Xin, ranks; bs = batch_size, ids)
    GC.gc()
    CUDA.functional() && CUDA.reclaim()
    stats_init = state_stats(enc_init, Xin, ranks; bs = batch_size, ids)
    lookup = is_lrecon ? lrecon_lookups(enc, Xin, gene_centre) : (gene = NaN, slot = NaN)
    t_fwd = time() - fwd_start

    # pretext vs trivial (log.tsv, or pretext= / trivial= overrides)
    pretext_val, trivial_val = pretext_from_log(ckpt, extra)
    if haskey(cfg, "pretext")
        pretext_val = Float64(cfg["pretext"])
    end
    if haskey(cfg, "trivial")
        trivial_val = Float64(cfg["trivial"])
    end
    ratio = (isfinite(pretext_val) && isfinite(trivial_val)) ? pretext_val / trivial_val : NaN
    learned = if isnan(ratio)
        "na"
    elseif ratio < 0.97
        "yes"
    else
        "no"
    end

    # drug probe of the same name, if present
    probe_drug = NaN
    probe_path = joinpath(cfg["results_dir"], "probe.tsv")
    if isfile(probe_path)
        lines = [split(l, '\t') for l in readlines(probe_path)]
        col = findfirst(==("drug_h2_test"), lines[1])
        for fields in lines[2:end]
            if fields[1] == name
                probe_drug = parse(Float64, fields[col])
            end
        end
    end

    # verdict, rules checked in order; x_* = trained / init ratio
    x_pool, x_tok, x_tokxsmp, x_tot = (stats.pool_sd / stats_init.pool_sd, stats.tok_sd / stats_init.tok_sd,
                                       stats.var_tokxsmp / stats_init.var_tokxsmp, stats.var_tot / stats_init.var_tot)
    moved = maximum(change[l] for l in layer_names)
    frac_pos = max(stats.frac_gene, stats.frac_rank)
    verdict, verdict_note = if is_ref
        "reference", "init checkpoint (seed $seed)"
    elseif moved < 0.1
        "near_init", @sprintf("transformer weights moved %.3g < 0.1 of init", moved)
    elseif x_tokxsmp < 0.1 && frac_pos > 0.98
        "token_uniform_collapse", @sprintf("h_L position-constant (gene share %.3f rank share %.3f, tokxsmp var x%.3g init)",
                                           stats.frac_gene, stats.frac_rank, x_tokxsmp)
    elseif x_pool < 0.1
        "scale_collapse", @sprintf("pooled sd x%.3g init", x_pool)
    elseif x_pool > 1000
        "scale_blowup", @sprintf("pooled sd x%.3g init", x_pool)
    elseif lookup.gene < LOOKUP_MAX
        "target_shortcut", @sprintf("lrecon target partly a lookup of the visible gene id: %.3f of trivial (< %.2f)",
                                    lookup.gene, LOOKUP_MAX)
    elseif learned == "no"
        "pretext_not_learned", @sprintf("pretext %.4g / trivial %.4g = %.3f >= 0.97", pretext_val, trivial_val, ratio)
    else
        "healthy", learned == "na" ? "no trivial baseline" : @sprintf("pretext %.3f of trivial", ratio)
    end
    if x_tot > 100
        verdict_note *= @sprintf("; h_L variance x%.3g init", x_tot)
    end

    row = (name = name, dataset = get(cfg, "dataset", "pb"), input = pt_cfg["input"], tokens = input_cfg["tokens"],
           objective = pt_cfg["objective"], verdict = verdict, pool_drug_test = probe_drug,
           pool_sd_med = stats.pool_sd, pool_sd_x_init = x_pool, tok_sd_med = stats.tok_sd, tok_sd_x_init = x_tok,
           frac_sample = stats.frac_sample, frac_gene = stats.frac_gene, frac_rank = stats.frac_rank,
           frac_tokxsmp = stats.frac_tokxsmp, var_tokxsmp = stats.var_tokxsmp, var_tokxsmp_x_init = x_tokxsmp,
           var_tot_x_init = x_tot, chg_value = change["value"], chg_gene = change["gene"], chg_L1 = change["L1"],
           chg_L2 = change[last_layer], ref_L1 = ref_change["L1"], ref_L2 = ref_change[last_layer],
           det_value = det_change["value"], det_L1 = det_change["L1"], det_L2 = det_change[last_layer],
           init_seed = seed, step = get(extra, "step", -1), pretext = pretext_val, trivial = trivial_val,
           pretext_ratio = ratio, pretext_learned = learned, lookup_gene = lookup.gene, lookup_slot = lookup.slot,
           n_val = length(val_samples), verdict_note = verdict_note * @sprintf("; fwd %.0fs total %.0fs", t_fwd, time() - t_start),
           ckpt = ckpt)
    append_row(joinpath(cfg["results_dir"], "health.tsv"), row)
    println(join(["$k=$(v isa AbstractFloat ? @sprintf("%.4g", v) : v)" for (k, v) in pairs(row)], " | "))
    println("appended to ", joinpath(cfg["results_dir"], "health.tsv"))
    return row
end

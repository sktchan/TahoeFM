# linear baselines: logistic regression (elog / rlog) and shrinkage LDA (elda / rlda)

# one Dense layer, softmax via logitcrossentropy
logistic_model(n_in::Integer, n_classes::Integer) = Flux.Chain(Flux.Dense(n_in => n_classes))

# class means (genes x classes), pooled within-class covariance S = sum (x - mu_y)(x - mu_y)' / (N - classes) (Float64) and class counts
function lda_stats(X::AbstractMatrix{Float32}, y::AbstractVector{<:Integer}, n_classes::Integer; chunk::Int = 50_000)
    num_genes, N = size(X)
    class_means = zeros(Float64, num_genes, n_classes)
    class_n = zeros(Int, n_classes)
    @inbounds for j in 1:N
        c = y[j]
        class_n[c] += 1
        for g in 1:num_genes
            class_means[g, c] += X[g, j]
        end
    end
    class_means ./= max.(class_n, 1)'
    S = zeros(Float64, num_genes, num_genes)
    for start in 1:chunk:N
        c = start:min(start + chunk - 1, N)
        X_centred = Float64.(X[:, c]) .- class_means[:, y[c]]
        BLAS.syrk!('U', 'N', 1.0, X_centred, 1.0, S)   # S += X_centred X_centred' (upper triangle)
    end
    S = Symmetric(S ./ max(N - n_classes, 1), :U)
    return class_means, Matrix(S), class_n
end

# discriminant weights for shrinkage a: Sigma = (1 - a) S + a (tr S / G) I, with E = eigen(S) and M the class means (G x C)
function lda_weights(E::Eigen, M::Matrix{Float64}, logprior::Vector{Float64}, a::Float64)
    nu = mean(E.values)
    inv_evals = 1 ./ max.((1 - a) .* E.values .+ a * nu, 1e-12)   # eigenvalues of Sigma^-1
    # W = Sigma^-1 M, b_k = -mu_k' Sigma^-1 mu_k / 2 + log prior_k
    W = E.vectors * (inv_evals .* (E.vectors' * M))
    b = -0.5 .* vec(sum(M .* W, dims=1)) .+ logprior
    return Float32.(W), Float32.(b)
end

lda_scores(W, b, X) = W' * X .+ b

# within-class whitening x -> D^-1/2 V' x (V, D = eigen of the shrinkage-a pooled within-class covariance on train):
# LDA's metric for the SGD baselines
function lda_whiten(X_train, y_train, n_classes::Integer, a::Float64, X_sets)
    _, S, _ = lda_stats(X_train, y_train, n_classes)
    E = eigen(Symmetric(S))
    nu = mean(E.values)
    whiten = Float32.(Diagonal(1 ./ sqrt.(max.((1 - a) .* E.values .+ a * nu, 1e-12))) * E.vectors')
    return map(X -> whiten * X, X_sets), @sprintf(", whitened (within-class covariance, shrinkage %g)", a)
end

# shrinkage LDA: fit on train, shrinkage chosen on val accuracy (ties -> lower val loss), test reported
function lda_baseline(cfg::Dict; data::Union{Nothing,TahoeData} = nothing)
    model = cfg["model"]
    level = cfg["level"]
    seed = get(cfg, "seed", 1)
    model in ("elda", "rlda") || error("lda model must be elda or rlda, got $model")
    seed_all!(seed)
    tahoe = baseline_data(cfg, data)
    idx, y, classes = labels(tahoe, level; reloc = true)
    splits = finetune_split(tahoe, idx)
    n_classes = length(classes)
    X_train, X_val, X_test, X_reloc, info = baseline_inputs(tahoe, idx, splits, model, cfg)
    y_train, y_val, y_test = y[splits.train], y[splits.val], y[splits.test]
    name = get(cfg, "run_name", baseline_name(cfg))
    dir = run_dir(cfg, "baseline", name)
    @printf("lda %s | %d classes | train %d val %d test %d reloc %d | %s | dir %s\n",
            name, n_classes, length(y_train), length(y_val), length(y_test), length(splits.reloc), info, dir)

    t_start = time()
    M, S, class_n = lda_stats(X_train, y_train, n_classes)
    E = eigen(Symmetric(S))
    logprior = log.(max.(class_n, 1) ./ sum(class_n))
    grid = Float64.(get(cfg, "shrinkage_grid", [0.0, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 0.01, 0.03, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.0]))
    # (loss, accuracy, predictions) on one split
    function evalset(W, b, X_split, y_split)
        logits = lda_scores(W, b, X_split)
        return (
            Float64(Flux.logitcrossentropy(logits, Flux.onehotbatch(y_split, 1:n_classes))),
            mean(Flux.onecold(logits) .== y_split),
            Flux.onecold(logits),
        )
    end
    curve = NamedTuple[]
    best = (acc = -Inf, loss = Inf, a = NaN)
    for a in grid
        W, b = lda_weights(E, M, logprior, a)
        val_loss, val_acc, _ = evalset(W, b, X_val, y_val)
        push!(curve, (shrinkage = a, val_loss = val_loss, val_acc = val_acc))
        @printf("shrinkage %.4g val %.4f val_acc %.4f\n", a, val_loss, val_acc)
        flush(stdout)
        if val_acc > best.acc || (val_acc == best.acc && val_loss < best.loss)
            best = (acc = val_acc, loss = val_loss, a = a)
        end
    end
    W, b = lda_weights(E, M, logprior, best.a)
    _, acc, preds = evalset(W, b, X_test, y_test)
    preds_reloc = isempty(splits.reloc) ? Int[] : Flux.onecold(lda_scores(W, b, X_reloc))
    extra_cols, extra_keep = eval_extras(tahoe, idx, splits, y, preds, preds, preds_reloc, preds_reloc)
    # per pseudobulk: the class with the highest mean log-probability over its test cells
    if is_sc(tahoe)
        group = pb_groups(tahoe, idx[splits.test])
        logp = logsoftmax(lda_scores(W, b, X_test); dims=1)
        group_logp = zeros(Float64, n_classes, isempty(group) ? 0 : maximum(group))
        for (j, k) in enumerate(group)
            if k > 0
                group_logp[:, k] .+= view(logp, :, j)
            end
        end
        group_pred = Int[argmax(view(group_logp, :, k)) for k in axes(group_logp, 2)]
        pb_cols, pb_keep = pb_extras(tahoe, idx, splits, y, group_pred, group_pred)
        extra_cols = merge(extra_cols, pb_cols)
        extra_keep = merge(extra_keep, pb_keep)
    end
    wall = time() - t_start
    jldsave(joinpath(dir, "model.jld2"); W=W, b=b, shrinkage=best.a, config=cfg)
    jldsave(joinpath(dir, "predstrues.jld2");
            preds_final=preds, preds_best=preds, trues=y_test, test_sample_idx=idx[splits.test], label_names=classes, extra_keep...)
    write_curve(joinpath(dir, "curve.tsv"), curve)
    cfg = merge(cfg, Dict("shrinkage" => best.a))
    open(joinpath(dir, "config.toml"), "w") do io
        TOML.print(io, Dict(k => v for (k, v) in cfg if v isa Union{Number,String,Bool}))
    end
    # shrinkage is always chosen on val (select applies to the iterative classifiers); final_val_acc = the chosen model's val acc
    row = result_row(
        merge(cfg, Dict("select" => "val")),
        (name = name, input = baseline_input_name(model), tokens = token_label(baseline_genes(cfg), cfg), mode = "baseline", objective = model),
        0, acc, acc, extra_cols, 0, best.acc, best.acc, lookup_val_acc(tahoe, idx, splits, y, level), NaN, "cpu", wall, dir,
    )
    append_row(joinpath(cfg["results_dir"], "finetune.tsv"), row)
    @printf("test %.4f reloc %.4f (shrinkage %.4g, val_acc %.4f) | %.0f s\n", acc, extra_cols.final_reloc, best.a, best.acc, wall)
    return row
end

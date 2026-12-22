# shared readout helpers: shrinkage LDA (uniform priors, alpha picked on val), PCA, frozen token states

const LDA_ALPHAS = [1e-8, 1e-6, 1e-4, 1e-3, 1e-2, 0.03, 0.1, 0.3, 0.6, 0.9]

# per-class means (features x classes) and counts
function lda_group_means(Z, y, n_classes)
    n_feat, n_samples = size(Z)
    sums = zeros(n_feat, n_classes)
    class_n = zeros(Int, n_classes)
    @inbounds for j in 1:n_samples
        k = y[j]
        class_n[k] += 1
        for i in 1:n_feat
            sums[i, k] += Z[i, j]
        end
    end
    return sums ./ max.(class_n', 1), class_n
end

# z-score with train-column stats, drop constant dims; Float64
function lda_zprep(F, train)
    F_train = Float64.(F[:, train])
    mu = mean(F_train, dims=2)
    sd = std(F_train, dims=2)
    keep = vec(sd .> 1e-8 * maximum(sd))
    return (Float64.(F[keep, :]) .- mu[keep]) ./ sd[keep]
end

# shrinkage LDA fit on train (features x samples, labels 1..n_classes), alpha by val accuracy; classes absent from train
# are never predicted; returns (val_acc, test_acc, alpha, test_preds)
function shrink_lda(Z_train, y_train, Z_val, y_val, Z_test, y_test, n_classes; alphas = LDA_ALPHAS)
    n_feat, n_train = size(Z_train)
    class_means, class_n = lda_group_means(Z_train, y_train, n_classes)
    n_present = count(>(0), class_n)
    # pooled within-class covariance S = R R' / (n - classes), R = samples minus their class mean; S = U diag(evals) U'
    resid = Z_train .- class_means[:, y_train]
    eig = eigen(Symmetric(resid * resid' ./ (n_train - n_present)))
    U, evals = eig.vectors, max.(eig.values, 0)
    tau = sum(evals) / n_feat   # mean eigenvalue
    U_means = U' * class_means
    best = (-1.0, NaN, NaN, Int[])
    for alpha in alphas
        # S_a = (1 - alpha) S + alpha tau I;  W = S_a^-1 M (one column per class), bias_k = -mu_k' S_a^-1 mu_k / 2
        W = U * (U_means ./ ((1 - alpha) .* evals .+ alpha * tau .+ 1e-12 * tau))
        bias = -0.5 .* vec(sum(class_means .* W, dims=1))
        bias[class_n .== 0] .= -Inf
        # predicted class of each column z: argmax_k (W' z + bias)_k
        classify(Z) = vec(getindex.(argmax(W' * Z .+ bias, dims=1), 1))
        val_acc = mean(classify(Z_val) .== y_val)
        if val_acc > best[1]
            test_preds = classify(Z_test)
            best = (val_acc, mean(test_preds .== y_test), alpha, test_preds)
        end
    end
    return best
end

# shrinkage LDA fit on train, predictions of Z_test for every alpha (n_test x n_alpha), same maths as shrink_lda
function lda_alpha_preds(Z_train, y_train, Z_test, n_classes; alphas = LDA_ALPHAS)
    n_feat, n_train = size(Z_train)
    class_means, class_n = lda_group_means(Z_train, y_train, n_classes)
    n_present = count(>(0), class_n)
    resid = Z_train .- class_means[:, y_train]
    eig = eigen(Symmetric(resid * resid' ./ (n_train - n_present)))
    U, evals = eig.vectors, max.(eig.values, 0)
    tau = sum(evals) / n_feat
    U_means = U' * class_means
    preds = zeros(Int, size(Z_test, 2), length(alphas))
    for (i, alpha) in enumerate(alphas)
        W = U * (U_means ./ ((1 - alpha) .* evals .+ alpha * tau .+ 1e-12 * tau))
        bias = -0.5 .* vec(sum(class_means .* W, dims=1))
        bias[class_n .== 0] .= -Inf
        preds[:, i] = vec(getindex.(argmax(W' * Z_test .+ bias, dims=1), 1))
    end
    return preds
end

# z-score on the train columns then shrinkage LDA; train / val / test_cols = column ranges of F
function lda_readout(F, y, n_classes, train_cols, val_cols, test_cols)
    Z = lda_zprep(F, train_cols)
    return shrink_lda(Z[:, train_cols], y[train_cols], Z[:, val_cols], y[val_cols], Z[:, test_cols], y[test_cols], n_classes)
end

# PCA projection (n_comp comps, at most the feature count) fit on train columns, applied to all columns
function pca_project(F, train, n_comp)
    n_comp = min(n_comp, size(F, 1))
    mu = mean(Float64.(F[:, train]), dims=2)
    centered = Float64.(F[:, train]) .- mu
    U = eigen(Symmetric(centered * centered')).vectors[:, end:-1:end-n_comp+1]   # top components
    return Float32.(U' * (Float64.(F) .- mu))
end

# encoder on the device in test mode (dropout off)
eval_device(m) = Flux.testmode!(to_device(m))

# token states h0 (tokens), h1..hL on unmasked input
token_states(enc::Encoder, x) = token_layers(enc, x)

# data preparation pieces shared by scripts/prepare_data.jl and the tests: split v2, train moments, named gene panels,
# per-sample top-k genes

# drug block of a plate (dose-level plates that carry the same drugs at the same positions); 0 = plate 13, the mixed-dose plate
const PLATE_BLOCK = Dict("plate1" => 1, "plate2" => 1, "plate3" => 1, "plate4" => 2, "plate5" => 2, "plate6" => 2, "plate14" => 2,
                         "plate7" => 3, "plate8" => 3, "plate9" => 3, "plate10" => 4, "plate11" => 4, "plate12" => 4, "plate13" => 0)
const RESERVED_PLATE = "plate13"
const SPLIT_SIDES = (:train, :val, :test, :ood, :reloc)

dose_value(dose::AbstractString) = parse(Float64, first(split(dose)))

# split v2 by construction (one rng stream): ood = ood_frac of the drugs with a well off the reserved plate + the drugs
# confined to it; reloc = other wells of the reserved plate; per remaining drug at most one dose group to val or test;
# at most one DMSO well per plate leaves train
function split_v2(meta::NamedTuple; seed::Integer = 42, ood_frac::Real = 0.1, holdout::Union{Real,AbstractString} = "all",
                  dmso_frac::Real = 0.1, reserved::AbstractString = RESERVED_PLATE)
    n_samples = length(meta.drug)
    rng = Xoshiro(seed)
    is_dmso = meta.drug .== "DMSO"
    on_reserved = meta.plate .== reserved
    drugs = sort(unique(meta.drug[.!is_dmso]))
    home_drugs = Set(meta.drug[.!is_dmso .& .!on_reserved])   # drugs with a well off the reserved plate
    confined_drugs = [drug for drug in drugs if !(drug in home_drugs)]
    # control-like drugs (one of their drug-doses is on every plate) are never ood and never lose a dose
    n_plates = length(unique(meta.plate))
    dose_plates = Dict{Tuple{String,String},Set{String}}()   # (drug, dose) -> plates
    for i in 1:n_samples
        is_dmso[i] || push!(get!(dose_plates, (meta.drug[i], meta.dose[i]), Set{String}()), meta.plate[i])
    end
    control_drugs = sort(unique(k[1] for (k, p) in dose_plates if length(p) == n_plates))
    ood_pool = [drug for drug in drugs if drug in home_drugs && !(drug in control_drugs)]
    n_ood = round(Int, ood_frac * length(home_drugs))
    ood_set = Set(vcat(shuffle(rng, ood_pool)[1:n_ood], confined_drugs))
    # side of each sample: 1 train, 2 val, 3 test, 4 ood, 5 reloc
    side = Int8[!is_dmso[i] && meta.drug[i] in ood_set ? 4 : on_reserved[i] ? 5 : 1 for i in 1:n_samples]
    # dose groups left to each drug off the reserved plate, by dose level
    drug_doses = Dict{String,Vector{String}}()
    for i in 1:n_samples
        if side[i] == 1 && !is_dmso[i]
            group = get!(drug_doses, meta.drug[i], String[])
            meta.dose[i] in group || push!(group, meta.dose[i])
        end
    end
    foreach(group -> sort!(group; by = dose_value), values(drug_doses))
    n_rest = sum(length, values(drug_doses))
    candidates = shuffle(rng, sort([drug for (drug, group) in drug_doses if length(group) >= 3 && !(drug in control_drugs)]))
    n_val, n_test = if holdout == "all"
        (cld(length(candidates), 2), fld(length(candidates), 2))
    else
        n_held = round(Int, Float64(holdout) * n_rest)
        (n_held, n_held)
    end
    n_val + n_test <= length(candidates) ||
        error("holdout $holdout needs $(n_val + n_test) drugs with 3 dose groups, $(length(candidates)) available")
    # drugs in pairs (val, test) that lose the same dose level; the level cycles over the pairs
    held = Dict{Tuple{String,String},Int8}()   # (drug, dose) -> side
    for j in 1:n_val + n_test
        group = drug_doses[candidates[j]]
        held[(candidates[j], group[mod1(cld(j, 2), length(group))])] = isodd(j) ? 2 : 3
    end
    for i in 1:n_samples
        if side[i] == 1 && !is_dmso[i]
            side[i] = get(held, (meta.drug[i], meta.dose[i]), Int8(1))
        end
    end
    # DMSO wells off the reserved plate: one well of a plate at most leaves train
    dmso_wells = Dict{String,Vector{String}}()   # plate -> its DMSO wells
    for i in 1:n_samples
        if side[i] == 1 && is_dmso[i]
            group = get!(dmso_wells, meta.plate[i], String[])
            meta.well[i] in group || push!(group, meta.well[i])
        end
    end
    n_dmso = floor(Int, dmso_frac * sum(length, values(dmso_wells); init = 0))
    2n_dmso <= length(dmso_wells) ||
        error("dmso_frac $dmso_frac needs $(2n_dmso) plates with DMSO, $(length(dmso_wells)) available")
    held_wells = Dict{String,Int8}()   # DMSO well -> side
    for (j, p) in enumerate(shuffle(rng, sort(collect(keys(dmso_wells))))[1:2n_dmso])
        held_wells[rand(rng, sort(dmso_wells[p]))] = j <= n_dmso ? 2 : 3
    end
    for i in 1:n_samples
        if side[i] == 1 && is_dmso[i]
            side[i] = get(held_wells, meta.well[i], Int8(1))
        end
    end
    side_samples(k) = shuffle(rng, findall(==(k), side))
    return (
        split = (train = side_samples(1), val = side_samples(2), test = side_samples(3), ood = side_samples(4), reloc = side_samples(5)),
        ood_drugs = sort(collect(ood_set)),
        ctrl_drugs = control_drugs,
        confined_drugs = confined_drugs,
    )
end

# Float64 train moments per gene in a fixed number of column chunks (same result for any thread count): mean / variance of
# the log values and of expm1 (CP10k), detection rate, variance within the classes cls (one id per sample)
function train_moments(X::AbstractMatrix{<:Real}, cols::AbstractVector{<:Integer};
                       cls::Union{Nothing,AbstractVector{<:Integer}} = nothing, chunks::Integer = 16)
    num_genes = size(X, 1)
    sorted_cols = sort(cols)
    n = length(sorted_cols)
    n_classes = isnothing(cls) ? 0 : maximum(cls)
    class_id = isnothing(cls) ? Int[] : Vector{Int}(cls)
    parts = collect(Iterators.partition(1:n, cld(n, chunks)))
    chunk_sums = [zeros(num_genes, 5 + n_classes) for _ in parts]
    Threads.@threads for q in eachindex(parts)
        moments_chunk!(chunk_sums[q], X, sorted_cols, parts[q], class_id)
    end
    A = reduce(+, chunk_sums)   # genes x (5 + classes) sums, columns as in moments_chunk!
    sum_sq = A[:, 2]
    mu = A[:, 1] ./ n
    lin_mean = A[:, 3] ./ n
    log_var = max.((sum_sq .- n .* mu .^ 2) ./ (n - 1), 0)
    # CP10k variance in scanpy's order of operations (mean of squares minus squared mean, times n / (n - 1))
    lin_var = max.((A[:, 4] ./ n .- lin_mean .^ 2) .* (n / (n - 1)), 0)
    # within-class variance: (sum x^2 - sum over classes of class_sum^2 / class_n) / (n - classes present)
    var_within = if n_classes == 0
        Float64[]
    else
        class_n = counts(class_id[sorted_cols], n_classes)
        max.(
            (sum_sq .- vec(sum(A[:, 5 .+ findall(>(0), class_n)] .^ 2 ./ class_n[class_n .> 0]', dims=2))) ./
            (n - count(>(0), class_n)),
            0,
        )
    end
    return (n = n, mean = mu, var = log_var, lin_mean = lin_mean, lin_var = lin_var, det = A[:, 5] ./ n, var_within = var_within)
end

# sums of one column chunk: x, x^2, expm1(x), expm1(x)^2, x > 0, then x per class
function moments_chunk!(A::Matrix{Float64}, X::AbstractMatrix{<:Real}, cols::Vector{Int}, chunk, class_id::Vector{Int})
    num_genes = size(X, 1)
    @inbounds for i in chunk
        j = cols[i]
        class_col = isempty(class_id) ? 0 : 5 + class_id[j]
        for g in 1:num_genes
            x = Float64(X[g, j])
            e = expm1(x)
            A[g, 1] += x
            A[g, 2] += x * x
            A[g, 3] += e
            A[g, 4] += e * e
            A[g, 5] += x > 0
            class_col > 0 && (A[g, class_col] += x)
        end
    end
    return A
end

# the n highest-scoring genes, sorted by index; ties go to the lower gene index, NaN counts as -Inf
function top_genes(score::AbstractVector{<:Real}, n::Integer)
    cleaned = [isnan(v) ? -Inf : Float64(v) for v in score]
    return sort(sortperm(cleaned; rev=true, alg=MergeSort)[1:n])
end

# normalised dispersion as scanpy highly_variable_genes flavor "seurat" (Julia re-implementation, checked against scanpy in
# logs/port_hvg): log(var / mean) of the CP10k values, z-scored inside 20 equal-width bins of log1p(mean) (pandas.cut edges);
# a one-gene bin gets 1
function seurat_dispersion(lin_mean::AbstractVector{Float64}, lin_var::AbstractVector{Float64}; n_bins::Integer = 20)
    n = length(lin_mean)
    mean_nz = copy(lin_mean)
    mean_nz[mean_nz .== 0] .= 1e-12
    dispersion = lin_var ./ mean_nz
    dispersion[dispersion .== 0] .= NaN
    log_disp = log.(dispersion)
    log_mean = log1p.(mean_nz)
    lo, hi = extrema(log_mean)
    width = (hi - lo) / n_bins
    edges = [lo + i * width for i in 0:n_bins]
    edges[end] = hi
    edges[1] = lo - 0.001 * (hi - lo)
    bin = [clamp(searchsortedfirst(edges, v) - 1, 1, n_bins) for v in log_mean]
    norm_disp = fill(-Inf, n)
    for b in 1:n_bins
        in_bin = findall(i -> bin[i] == b && !isnan(log_disp[i]), 1:n)
        isempty(in_bin) && continue
        bin_mean = mean(log_disp[in_bin])
        bin_sd = length(in_bin) > 1 ? std(log_disp[in_bin]) : NaN
        if isnan(bin_sd)
            bin_sd = bin_mean
            bin_mean = 0.0
        end
        norm_disp[in_bin] .= (log_disp[in_bin] .- bin_mean) ./ bin_sd
    end
    return norm_disp
end

# dispersion panel on the genes detected in >= min_det of the train samples (the filter_genes step before HVG)
function dispersion_panel(moments::NamedTuple, n::Integer; min_det::Real = 0.9)
    candidates = findall(>=(min_det), moments.det)
    return candidates[top_genes(seurat_dispersion(moments.lin_mean[candidates], moments.lin_var[candidates]), n)]
end

# local quadratic fit of y on x at every point (tricube weights over the nearest span * n points)
function loess_fit(x::Vector{Float64}, y::Vector{Float64}; span::Real = 0.3)
    n = length(x)
    perm = sortperm(x)
    xs = x[perm]
    ys = y[perm]
    n_near = min(n, ceil(Int, span * n))   # points in each local fit
    fit = similar(xs)
    Threads.@threads for i in 1:n
        # window [l, r]: the n_near points nearest to xs[i]
        l = i
        r = i
        while r - l + 1 < n_near
            if l == 1
                r += 1
            elseif r == n
                l -= 1
            elseif xs[i] - xs[l-1] <= xs[r+1] - xs[i]
                l -= 1
            else
                r += 1
            end
        end
        h = max(xs[i] - xs[l], xs[r] - xs[i], 1e-12)   # window half-width
        # weighted least squares on (1, u, u^2): normal equations A beta = b, fit = beta[1]
        A = zeros(3, 3)
        b = zeros(3)
        @inbounds for k in l:r
            u = (xs[k] - xs[i]) / h
            w = max(1 - abs(u)^3, 0.0)^3
            p = (1.0, u, u * u)
            for a in 1:3
                b[a] += w * p[a] * ys[k]
                for c in 1:3
                    A[a, c] += w * p[a] * p[c]
                end
            end
        end
        fit[i] = (pinv(A) * b)[1]
    end
    out = similar(fit)
    out[perm] = fit
    return out
end

# scran-style score: variance of the log values above its trend on the mean (bio = biological component)
function scran_score(means::AbstractVector{Float64}, vars::AbstractVector{Float64})
    positive = vars .> 0
    bio = fill(-Inf, length(vars))
    bio[positive] = vars[positive] .- exp.(loess_fit(means[positive], log.(vars[positive])))
    return bio
end

# label-free named panels from the train moments: var (top variance of the log values), hvg (dispersion, detection >= 0.9),
# disp (dispersion, no filter), scran
gene_panels(moments::NamedTuple, n::Integer) = (
    var = top_genes(moments.var, n),
    hvg = dispersion_panel(moments, n; min_det=0.9),
    disp = dispersion_panel(moments, n; min_det=0.0),
    scran = top_genes(scran_score(moments.mean, moments.var), n),
)

# per sample, the K genes with the highest x / median in rank order (rows 1..K = ranks 1..K of gene_ranks over all genes)
function topk_genes(X::AbstractMatrix{<:Real}, medians::AbstractVector{<:Real}, K::Integer)
    num_genes, num_samples = size(X)
    ids = Matrix{Int32}(undef, K, num_samples)
    Threads.@threads for chunk in collect(Iterators.partition(1:num_samples, cld(num_samples, 4 * Threads.nthreads())))
        scaled = Vector{Float32}(undef, num_genes)
        perm = Vector{Int}(undef, num_genes)
        @inbounds for j in chunk
            for g in 1:num_genes
                scaled[g] = X[g, j] / medians[g]
            end
            sortperm!(perm, scaled, rev=true)
            for r in 1:K
                ids[r, j] = Int32(perm[r])
            end
        end
    end
    return ids
end

# topk_rule = "raw": per sample, the K genes with the highest raw x in descending-x order, ties to the lower gene index
# (as topk_genes with median 1)
topk_genes_raw(X::AbstractMatrix{<:Real}, K::Integer) = topk_genes(X, ones(Float32, size(X, 1)), K)

# values of the top-k genes of each sample (K x N)
topk_values(X::AbstractMatrix{<:Real}, ids::AbstractMatrix{<:Integer}) = Float32[X[ids[r, j], j] for r in axes(ids, 1), j in axes(ids, 2)]

# cluster paired bootstrap of test (or reloc) predictions: per-arm accuracy with 95% CIs and contrasts between arms; clusters = drug|dose groups (wells) or classes

const BOOT_DELTA = 0.03   # equivalence margin
const BOOT_PT_MIN = 0.07  # pretrain contrasts (one pretrain seed) below this are never called different

# preds, trues, sample idx, groups (drug|dose or DMSO plate|well) and source of <run dir |
# file.jld2>[#final|best|reloc_final|reloc_best|key]
function load_preds(src::AbstractString)
    path, key = occursin('#', src) ? String.(split(src, '#'; limit=2)) : (String(src), "preds_final")
    if isdir(path)
        path = joinpath(path, "predstrues.jld2")
    end
    if key in ("final", "best", "reloc_final", "reloc_best")
        key = "preds_" * key
    end
    saved = load(path)
    haskey(saved, key) || error("$path has no key $key (keys: $(join(keys(saved), ", ")))")
    is_reloc = startswith(key, "preds_reloc")
    trues_key = is_reloc ? "trues_reloc" : haskey(saved, "trues") ? "trues" : "all_trues"
    return (
        Int.(saved[key]),
        Int.(saved[trues_key]),
        get(saved, is_reloc ? "reloc_sample_idx" : "test_sample_idx", nothing),
        get(saved, is_reloc ? "reloc_groups" : "test_groups", nothing),
        path * "#" * key,
    )
end

# cluster = group (resample drug|dose groups = wells, the Tahoe default) or class (resample true classes, the LincsFM drug cluster)
function run_bootstrap(out::AbstractString, arms::Vector{Pair{String,String}}; contrasts = Tuple{Vector{String},Bool}[],
                       seed_gap::Real = 0.0, all_pairs::Bool = false, B::Int = 2000, cluster::AbstractString = "group")
    isempty(arms) && error("no arms")
    cluster in ("group", "class") || error("cluster must be group or class, got $cluster")
    # per arm: (name, predictions, true classes, sample indices, groups, source)
    loaded = [(n, load_preds(src)...) for (n, src) in arms]
    y = loaded[1][3]
    test_idx = nothing
    ref_groups = cluster == "group" ? loaded[1][5] : nothing
    cluster == "group" && isnothing(ref_groups) && error("$(loaded[1][6]) has no groups: rerun it, or use cluster = class")
    for (n, preds, t, sample_idx, groups, path) in loaded
        length(preds) == length(y) || error("$n: $(length(preds)) preds vs $(length(y)) test samples")
        t == y || error("$n: trues differ from $(loaded[1][1]) (different test set or order): $path")
        if !isnothing(sample_idx)
            if isnothing(test_idx)
                test_idx = sample_idx
            else
                sample_idx == test_idx || error("$n: test_sample_idx differs: $path")
            end
        end
        isnothing(ref_groups) || isnothing(groups) || groups == ref_groups || error("$n: groups differ: $path")
    end
    println("$(length(loaded)) arms, $(length(y)) test samples, test_sample_idx checked on $(count(x -> !isnothing(x[4]), loaded)) arms")

    # clusters = groups or true classes; n = test samples per cluster; correct[arm] = correct predictions per cluster
    sample_key = isnothing(ref_groups) ? y : ref_groups
    cluster_keys = sort(unique(sample_key))
    cluster_id = Dict(c => j for (j, c) in enumerate(cluster_keys))
    n_clusters = length(cluster_keys)
    n = zeros(Int, n_clusters)
    for t in sample_key
        n[cluster_id[t]] += 1
    end
    correct = Dict(nm => begin
                       c = zeros(Int, n_clusters)
                       for (pred, t, k) in zip(preds, y, sample_key)
                           c[cluster_id[k]] += (pred == t)
                       end
                       c
                   end
                   for (nm, preds, _, _, _, _) in loaded)
    classes = sort(unique(y))
    @printf("%d %s clusters, %d-%d samples each\n", n_clusters, cluster, minimum(n), maximum(n))

    # shared resample: multiplicity of each cluster in each draw (depends only on n_clusters, B and the seed)
    rng = MersenneTwister(2026)
    W = zeros(Int32, n_clusters, B)
    for b in 1:B, j in rand(rng, 1:n_clusters, n_clusters)
        W[j, b] += 1
    end
    boot_n = vec(n' * W)
    boot_acc(c) = vec(c' * W) ./ boot_n   # accuracy in each draw from per-cluster correct counts c
    pct(boot, q) = quantile(boot, q)
    balanced_acc(preds) = mean([mean(preds[y .== c] .== c) for c in classes])

    mkpath(dirname(abspath(out)))
    arm_rows = NamedTuple[]
    for (nm, preds, _, _, _, path) in loaded
        boot = boot_acc(correct[nm])
        a = mean(preds .== y)
        @printf("%-28s acc %.4f [%.4f, %.4f] bal %.4f\n", nm, a, pct(boot, .025), pct(boot, .975), balanced_acc(preds))
        push!(arm_rows, (name = nm, acc = a, lo95 = pct(boot, .025), hi95 = pct(boot, .975), boot_sd = std(boot),
                         bal_acc = balanced_acc(preds), n_test = length(y), n_clusters = n_clusters, cluster = cluster, B = B,
                         source = path))
    end
    write_curve(out * "_arms.tsv", arm_rows)

    contrast_list = copy(contrasts)
    if all_pairs
        for a in 1:length(loaded), b in a+1:length(loaded)
            push!(contrast_list, ([loaded[a][1], loaded[b][1]], false))
        end
    end
    con_rows = NamedTuple[]
    for (nm, pt_contrast) in contrast_list
        all(x -> haskey(correct, x), nm) || error("contrast $(join(nm, ':')) names an unknown arm")
        # nm = [a, b]: a - b; nm = [a, b, c, d]: (a - b) - (c - d)
        signs = length(nm) == 2 ? [1, -1] : [1, -1, -1, 1]
        boot = sum(w .* boot_acc(correct[x]) for (w, x) in zip(signs, nm))
        delta = sum(w * sum(correct[x]) for (w, x) in zip(signs, nm)) / length(y)
        lo, hi = pct(boot, .025), pct(boot, .975)
        decision = if (lo > 0 || hi < 0) && abs(delta) > seed_gap
            "different"
        elseif lo >= -BOOT_DELTA && hi <= BOOT_DELTA
            "equivalent"
        else
            "inconclusive"
        end
        if pt_contrast && decision == "different" && abs(delta) < BOOT_PT_MIN
            decision = "inconclusive"
        end
        label = length(nm) == 2 ? "$(nm[1]) - $(nm[2])" : "($(nm[1]) - $(nm[2])) - ($(nm[3]) - $(nm[4]))"
        @printf("%s: %+.4f [%+.4f, %+.4f] %s\n", label, delta, lo, hi, decision)
        cd_names = length(nm) == 2 ? ["-", "-"] : nm[3:4]
        push!(con_rows, (A = nm[1], B = nm[2], C = cd_names[1], D = cd_names[2], delta = delta, lo95 = lo, hi95 = hi,
                         p_le0 = mean(boot .<= 0), decision = decision, pt_rule = pt_contrast ? "pt" : "-",
                         seed_gap = Float64(seed_gap)))
    end
    isempty(con_rows) || write_curve(out * "_contrasts.tsv", con_rows)
    println("wrote $(out)_arms.tsv" * (isempty(con_rows) ? "" : " and $(out)_contrasts.tsv"))
    return arm_rows, con_rows
end

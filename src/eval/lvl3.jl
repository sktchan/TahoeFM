# lvl3 scores: per-gene Pearson across test drugs within each (target, dose) (raw and drug part), MSE, replicate-well agreement

# Pearson per gene (row) across samples (columns); NaN where either side is constant
function per_gene_r(Y::AbstractMatrix, P::AbstractMatrix)
    Y_c = Float64.(Y) .- mean(Y; dims=2)
    P_c = Float64.(P) .- mean(P; dims=2)
    # r_g = sum_j Y_c[g, j] P_c[g, j] / sqrt(sum_j Y_c[g, j]^2 * sum_j P_c[g, j]^2)
    return vec(sum(Y_c .* P_c; dims=2) ./ sqrt.(sum(abs2, Y_c; dims=2) .* sum(abs2, P_c; dims=2)))
end

function nanmedian(v)
    vals = filter(!isnan, v)
    return isempty(vals) ? NaN : median(vals)
end

# per (target, dose) group with >= min_test conditions: per-gene r on raw profiles and on the drug part (minus the ID-only baseline), MSE;
# preds / base = per-example predictions (columns = cond_exs(task, conds)), averaged per condition as the truth is; keep
# = example mask (a condition without a kept example is left out)
function score_lvl3(task::Lvl3Task, conds, preds::AbstractMatrix; base::Union{Nothing,AbstractMatrix} = nothing, keep = nothing,
                    min_test::Integer = 20)
    truth, has_kept = cond_means(task, conds, view(task.Y, :, cond_exs(task, conds)); keep)
    pred, _ = cond_means(task, conds, preds; keep)
    base_cond = isnothing(base) ? nothing : cond_means(task, conds, base; keep)[1]
    cond_targets = task.cond_target[conds]
    cond_doses = task.cond_dose[conds]
    out = Dict{String,Any}[]
    for k in eachindex(task.targets), dose_idx in eachindex(task.doses)
        in_group = findall(j -> has_kept[j] && cond_targets[j] == k && cond_doses[j] == dose_idx, eachindex(cond_targets))
        length(in_group) < min_test && continue
        r = per_gene_r(truth[:, in_group], pred[:, in_group])
        r_drug = if isnothing(base_cond)
            fill(NaN, length(r))
        else
            per_gene_r(truth[:, in_group] .- base_cond[:, in_group], pred[:, in_group] .- base_cond[:, in_group])
        end
        push!(out, Dict{String,Any}(
            "target" => task.targets[k], "dose" => task.doses[dose_idx], "n" => length(in_group), "r" => r, "r_drug" => r_drug,
            "median_r" => nanmedian(r), "median_r_drug" => nanmedian(r_drug),
            "mse" => mean(abs2, truth[:, in_group] .- pred[:, in_group]),
        ))
    end
    return out
end
# mean over (target, dose) groups, or over the groups of one dose
function score_summary(scores, key = "median_r"; dose = nothing)
    vals = [row[key] for row in scores if isnothing(dose) || row["dose"] == dose]
    return isempty(vals) ? NaN : mean(vals)
end

# agreement of replicate wells, per target and gene: r across the conditions with two wells on different plates between
# the first and the second well,
# raw and minus the (target, plate) mean of the training examples of split split_col; descriptive (any role), most pairs
# are plates 6 / 14 at 5 uM
function lvl3_replicate_r(task::Lvl3Task, split_col; min_test::Integer = 20)
    splits = lvl3_split(task, split_col)
    num_genes = size(task.Y, 1)
    n_targets = length(task.targets)
    # (target, plate) sums and counts of the training examples
    tp_sums = Dict{Tuple{Int,Int},Vector{Float64}}()
    tp_n = Dict{Tuple{Int,Int},Int}()
    for e in splits.train
        k = (ex_target(task, e), ex_plate(task, e))
        get!(tp_sums, k, zeros(num_genes)) .+= view(task.Y, :, e)
        tp_n[k] = get(tp_n, k, 0) + 1
    end
    # example e minus its (target, plate) training mean
    function resid(e)
        k = (ex_target(task, e), ex_plate(task, e))
        return haskey(tp_sums, k) ? Float64.(task.Y[:, e]) .- tp_sums[k] ./ tp_n[k] : fill(NaN, num_genes)
    end
    # per target: (first, second) example of each condition with two wells on different plates
    rep_pairs = [Tuple{Int,Int}[] for _ in 1:n_targets]
    for c in 1:n_conditions(task)
        exs = cond_ex(task, c)
        if length(exs) >= 2 && ex_plate(task, exs[1]) != ex_plate(task, exs[2])
            push!(rep_pairs[task.cond_target[c]], (exs[1], exs[2]))
        end
    end
    out = Dict{String,NamedTuple}()
    for k in 1:n_targets
        target_pairs = rep_pairs[k]
        length(target_pairs) < min_test && continue
        ex_a = first.(target_pairs)
        ex_b = last.(target_pairs)
        out[task.targets[k]] = (
            n = length(target_pairs),
            r = per_gene_r(task.Y[:, ex_a], task.Y[:, ex_b]),
            r_drug = per_gene_r(reduce(hcat, resid.(ex_a)), reduce(hcat, resid.(ex_b))),
        )
    end
    return out
end

# plate design of conditions (intercept + the share of each condition's wells on each plate) and the residual of genes x
# conditions on it (as LincsFM)
function plate_design(task::Lvl3Task, conds)
    wells_per_cond = [task.ex_well[cond_ex(task, c)] for c in conds]
    plates = sort(unique(task.well_plate[reduce(vcat, wells_per_cond)]))
    X = zeros(length(conds), length(plates) + 1)
    X[:, 1] .= 1
    # row j: share of condition j's wells on each plate
    for (j, wells) in enumerate(wells_per_cond), well in wells
        X[j, 1 + searchsortedfirst(plates, task.well_plate[well])] += 1 / length(wells)
    end
    return X
end
# A (I - X X^+): genes x conditions, plate regressed out per gene
plate_residual(A::AbstractMatrix, X::AbstractMatrix) = Float64.(A) * (I - X * pinv(X))

# replicate ceiling per target at one dose: conditions of any role with wells on two plates (mostly plates 6 / 14 at 5
# uM), first vs second well,
# each centred on its own plate; ceiling = median over genes of sqrt(r) (a noise-free prediction against one well; test
# truth is mostly one well)
function lvl3_ceiling(task::Lvl3Task; dose::AbstractString = "5.0 uM", min_test::Integer = 20)
    dose_idx = findfirst(==(dose), task.doses)
    out = Dict{String,Float64}()
    for k in eachindex(task.targets)
        rep_conds = [
            c for c in 1:n_conditions(task)
            if task.cond_target[c] == k && task.cond_dose[c] == dose_idx && length(cond_ex(task, c)) >= 2 &&
               ex_plate(task, cond_ex(task, c)[1]) != ex_plate(task, cond_ex(task, c)[2])
        ]
        length(rep_conds) < min_test && continue
        ex_a = [cond_ex(task, c)[1] for c in rep_conds]
        ex_b = [cond_ex(task, c)[2] for c in rep_conds]
        # one-hot plate design of examples exs
        function plate_onehot(exs)
            ex_plates = task.well_plate[task.ex_well[exs]]
            X = zeros(length(exs), length(unique(ex_plates)))
            for (j, plate) in enumerate(ex_plates)
                X[j, findfirst(==(plate), unique(ex_plates))] = 1
            end
            return X
        end
        r = per_gene_r(plate_residual(task.Y[:, ex_a], plate_onehot(ex_a)), plate_residual(task.Y[:, ex_b], plate_onehot(ex_b)))
        out[task.targets[k]] = nanmedian(sqrt.(max.(r, 0.0)))
    end
    return out
end

# headline score at one dose: per target, truth and prediction (per-example columns, averaged per condition) each
# regressed on the plate design of the
# scored conditions, then per-gene Pearson (partial correlation given plate) and R2; ceiling from lvl3_ceiling (as
# LincsFM's score_lvl3_plate)
function score_lvl3_plate(task::Lvl3Task, conds, preds::AbstractMatrix; dose::AbstractString = "5.0 uM",
                          ceiling::AbstractDict = lvl3_ceiling(task; dose), min_test::Integer = 20, min_df::Integer = 20)
    truth, has_kept = cond_means(task, conds, view(task.Y, :, cond_exs(task, conds)))
    pred, _ = cond_means(task, conds, preds)
    dose_idx = findfirst(==(dose), task.doses)
    cond_targets = task.cond_target[conds]
    out = Dict{String,Any}[]
    for k in eachindex(task.targets)
        in_target = findall(j -> has_kept[j] && cond_targets[j] == k && task.cond_dose[conds[j]] == dose_idx, eachindex(cond_targets))
        length(in_target) < min_test && continue
        X = plate_design(task, conds[in_target])
        df = length(in_target) - rank(X)
        df < min_df && continue
        truth_resid = plate_residual(truth[:, in_target], X)
        pred_resid = plate_residual(pred[:, in_target], X)
        r = per_gene_r(truth_resid, pred_resid)
        r2 = vec(1 .- sum(abs2, truth_resid .- pred_resid; dims=2) ./ sum(abs2, truth_resid; dims=2))
        push!(out, Dict{String,Any}(
            "target" => task.targets[k], "dose" => dose, "n" => length(in_target), "df" => df, "r_plate" => r,
            "median_r_plate" => nanmedian(r), "median_r2_plate" => nanmedian(r2),
            "ceiling_plate" => get(ceiling, task.targets[k], NaN),
        ))
    end
    return out
end
# share of the ceiling = mean plate-adjusted r / mean ceiling over the scored targets with a ceiling (as LincsFM)
function plate_share(plate_scores)
    with_ceiling = [row for row in plate_scores if !isnan(row["ceiling_plate"])]
    if isempty(with_ceiling)
        return NaN
    else
        return mean(row["median_r_plate"] for row in with_ceiling) / mean(row["ceiling_plate"] for row in with_ceiling)
    end
end

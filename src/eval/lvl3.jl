# lvl3 scores: per-gene Pearson across test drugs within each (target, dose) (raw and drug part), MSE, replicate-well agreement

# Pearson per gene (row) across samples (columns); NaN where either side is constant
function per_gene_r(Y::AbstractMatrix, P::AbstractMatrix)
    A = Float64.(Y) .- mean(Y; dims=2); B = Float64.(P) .- mean(P; dims=2)
    return vec(sum(A .* B; dims=2) ./ sqrt.(sum(abs2, A; dims=2) .* sum(abs2, B; dims=2)))
end

nanmedian(v) = (w = filter(!isnan, v); isempty(w) ? NaN : median(w))

# per (target, dose) group with >= min_test conditions: per-gene r on raw profiles and on the drug part (minus the ID-only baseline), MSE;
# P / base = per-example predictions (columns = cond_exs(t, conds)), averaged per condition as the truth is; keep = example mask (a condition without a kept example is left out)
function score_lvl3(t::Lvl3Task, conds, P::AbstractMatrix; base::Union{Nothing,AbstractMatrix} = nothing, keep = nothing, min_test::Integer = 20)
    Y, ok = cond_means(t, conds, view(t.Y, :, cond_exs(t, conds)); keep); Pm, _ = cond_means(t, conds, P; keep)
    Bm = isnothing(base) ? nothing : cond_means(t, conds, base; keep)[1]
    tg = t.cond_target[conds]; ds = t.cond_dose[conds]; out = Dict{String,Any}[]
    for k in eachindex(t.targets), s in eachindex(t.doses)
        loc = findall(j -> ok[j] && tg[j] == k && ds[j] == s, eachindex(tg))
        length(loc) < min_test && continue
        r = per_gene_r(Y[:, loc], Pm[:, loc])
        rd = isnothing(Bm) ? fill(NaN, length(r)) : per_gene_r(Y[:, loc] .- Bm[:, loc], Pm[:, loc] .- Bm[:, loc])
        push!(out, Dict{String,Any}("target" => t.targets[k], "dose" => t.doses[s], "n" => length(loc), "r" => r, "r_drug" => rd, "median_r" => nanmedian(r),
                                    "median_r_drug" => nanmedian(rd), "mse" => mean(abs2, Y[:, loc] .- Pm[:, loc])))
    end
    return out
end
# mean over (target, dose) groups, or over the groups of one dose
score_summary(s, key = "median_r"; dose = nothing) = (v = [x[key] for x in s if isnothing(dose) || x["dose"] == dose]; isempty(v) ? NaN : mean(v))

# agreement of replicate wells, per target and gene: r across the conditions with two wells on different plates between the first and the second well,
# raw and minus the (target, plate) mean of the training examples of split s; descriptive (any role), most pairs are plates 6 / 14 at 5 uM
function lvl3_replicate_r(t::Lvl3Task, s; min_test::Integer = 20)
    sp = lvl3_split(t, s); G = size(t.Y, 1); T = length(t.targets)
    S = Dict{Tuple{Int,Int},Vector{Float64}}(); n = Dict{Tuple{Int,Int},Int}()
    for e in sp.train
        k = (ex_target(t, e), ex_plate(t, e)); get!(S, k, zeros(G)) .+= view(t.Y, :, e); n[k] = get(n, k, 0) + 1
    end
    res(e) = (k = (ex_target(t, e), ex_plate(t, e)); haskey(S, k) ? Float64.(t.Y[:, e]) .- S[k] ./ n[k] : fill(NaN, G))
    pairs = [Tuple{Int,Int}[] for _ in 1:T]
    for c in 1:n_conditions(t)
        es = cond_ex(t, c); length(es) >= 2 && ex_plate(t, es[1]) != ex_plate(t, es[2]) && push!(pairs[t.cond_target[c]], (es[1], es[2]))
    end
    out = Dict{String,NamedTuple}()
    for k in 1:T
        p = pairs[k]; length(p) < min_test && continue
        a = first.(p); b = last.(p)
        out[t.targets[k]] = (n = length(p), r = per_gene_r(t.Y[:, a], t.Y[:, b]), r_drug = per_gene_r(reduce(hcat, res.(a)), reduce(hcat, res.(b))))
    end
    return out
end

# plate design of conditions (intercept + the share of each condition's wells on each plate) and the residual of genes x conditions on it (as LincsFM)
function plate_design(t::Lvl3Task, conds)
    ws = [t.ex_well[cond_ex(t, c)] for c in conds]; pl = sort(unique(t.well_plate[reduce(vcat, ws)]))
    X = zeros(length(conds), length(pl) + 1); X[:, 1] .= 1
    for (j, w) in enumerate(ws), x in w; X[j, 1 + searchsortedfirst(pl, t.well_plate[x])] += 1 / length(w); end
    return X
end
plate_residual(A::AbstractMatrix, X::AbstractMatrix) = Float64.(A) * (I - X * pinv(X))

# replicate ceiling per target at one dose: conditions of any role with wells on two plates (mostly plates 6 / 14 at 5 uM), first vs second well,
# each centred on its own plate; ceiling = median over genes of sqrt(r) (a noise-free prediction against one well; test truth is mostly one well)
function lvl3_ceiling(t::Lvl3Task; dose::AbstractString = "5.0 uM", min_test::Integer = 20)
    s = findfirst(==(dose), t.doses); out = Dict{String,Float64}()
    for k in eachindex(t.targets)
        cs = [c for c in 1:n_conditions(t) if t.cond_target[c] == k && t.cond_dose[c] == s && length(cond_ex(t, c)) >= 2 &&
              ex_plate(t, cond_ex(t, c)[1]) != ex_plate(t, cond_ex(t, c)[2])]
        length(cs) < min_test && continue
        a = [cond_ex(t, c)[1] for c in cs]; b = [cond_ex(t, c)[2] for c in cs]
        cen(e) = (P = t.well_plate[t.ex_well[e]]; X = zeros(length(e), length(unique(P))); for (j, p) in enumerate(P); X[j, findfirst(==(p), unique(P))] = 1; end; X)
        r = per_gene_r(plate_residual(t.Y[:, a], cen(a)), plate_residual(t.Y[:, b], cen(b)))
        out[t.targets[k]] = nanmedian(sqrt.(max.(r, 0.0)))
    end
    return out
end

# headline score at one dose: per target, truth and prediction (per-example columns, averaged per condition) each regressed on the plate design of the
# scored conditions, then per-gene Pearson (partial correlation given plate) and R2; ceiling from lvl3_ceiling (as LincsFM's score_lvl3_plate)
function score_lvl3_plate(t::Lvl3Task, conds, P::AbstractMatrix; dose::AbstractString = "5.0 uM", ceiling::AbstractDict = lvl3_ceiling(t; dose),
                          min_test::Integer = 20, min_df::Integer = 20)
    Y, ok = cond_means(t, conds, view(t.Y, :, cond_exs(t, conds))); Pm, _ = cond_means(t, conds, P)
    s = findfirst(==(dose), t.doses); tg = t.cond_target[conds]; out = Dict{String,Any}[]
    for k in eachindex(t.targets)
        loc = findall(j -> ok[j] && tg[j] == k && t.cond_dose[conds[j]] == s, eachindex(tg)); length(loc) < min_test && continue
        X = plate_design(t, conds[loc]); df = length(loc) - rank(X); df < min_df && continue
        Yr = plate_residual(Y[:, loc], X); Pr = plate_residual(Pm[:, loc], X); r = per_gene_r(Yr, Pr)
        r2 = vec(1 .- sum(abs2, Yr .- Pr; dims=2) ./ sum(abs2, Yr; dims=2))
        push!(out, Dict{String,Any}("target" => t.targets[k], "dose" => dose, "n" => length(loc), "df" => df, "r_plate" => r, "median_r_plate" => nanmedian(r),
                                    "median_r2_plate" => nanmedian(r2), "ceiling_plate" => get(ceiling, t.targets[k], NaN)))
    end
    return out
end
# share of the ceiling = mean plate-adjusted r / mean ceiling over the scored targets with a ceiling (as LincsFM)
plate_share(sp) = (v = [x for x in sp if !isnan(x["ceiling_plate"])]; isempty(v) ? NaN : mean(x["median_r_plate"] for x in v) / mean(x["ceiling_plate"] for x in v))

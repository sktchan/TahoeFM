# lvl3 linear baselines: [reference features, target / plate / target x plate one-hots]; ids = IDs only, ridge = penalty on the reference only (IDs unpenalized), linear = no penalty

struct Lvl3Linear
    xbar::Vector{Float64}; ybar::Vector{Float64}
    V::Matrix{Float64}; values::Vector{Float64}; E::Matrix{Float64}
    Cp::Matrix{Float64}; B::Matrix{Float64}; HI::Matrix{Float64}
    Rw::Matrix{Float64}            # features x wells: mean of each well's unit features
    T::Int; P::Int
end

# rows of an example in the ID block: target, plate, (target, plate) pair
lvl3_id_rows(t::Lvl3Task, e::Integer, T::Int, P::Int) = (tg = ex_target(t, e); p = ex_plate(t, e); (tg, T + p, T + P + (p - 1) * T + tg))

# exact sufficient statistics of the training rows (every training example paired with every unit of its well) from well sums; IDs partialled out of the reference block
function Lvl3Linear(t::Lvl3Task, train, R::AbstractMatrix, unit_well::AbstractVector{<:Integer})
    F = size(R, 1); G = size(t.Y, 1); W = length(t.wells); T = length(t.targets); P = length(t.plates); K = T + P + T * P
    m = zeros(W); Rs = zeros(F, W); Rf = Float64.(R)
    for (u, w) in enumerate(unit_well); m[w] += 1; Rs[:, w] .+= view(Rf, :, u); end
    ne = zeros(W); Ys = zeros(G, W); Zs = zeros(K, W); ZZ = zeros(K, K); YZ = zeros(G, K); zsum = zeros(K); ysum = zeros(G); n = 0.0
    for e in train
        w = t.ex_well[e]; mw = m[w]; mw > 0 || error("lvl3 well $(t.wells[w]) has training examples but no unit")
        ids = lvl3_id_rows(t, e, T, P); y = view(t.Y, :, e)
        ne[w] += 1; Ys[:, w] .+= y; ysum .+= mw .* y; n += mw
        for a in ids
            Zs[a, w] += 1; zsum[a] += mw; YZ[:, a] .+= mw .* y
            for b in ids; ZZ[a, b] += mw; end
        end
    end
    XX = [Rf * (ne[unit_well] .* Rf') Rs * Zs'; (Rs * Zs')' ZZ]; XY = [Rs * Ys'; YZ']
    return _lvl3_solve(XX, XY, vcat(Rs * ne, zsum) ./ n, ysum ./ n, n, F, Rs ./ max.(m, 1)', T, P)
end

# the same model on per-example features Fx (features x examples, all examples of t): every training example is one row
function Lvl3Linear(t::Lvl3Task, train, Fx::AbstractMatrix)
    F = size(Fx, 1); T = length(t.targets); P = length(t.plates); K = T + P + T * P; n = length(train)
    X = Float64.(Fx[:, train]); Y = Float64.(t.Y[:, train]); Z = zeros(K, n)
    for (j, e) in enumerate(train), a in lvl3_id_rows(t, e, T, P); Z[a, j] = 1; end
    XX = [X * X' X * Z'; Z * X' Z * Z']; XY = [X * Y'; Z * Y']
    return _lvl3_solve(XX, XY, vcat(vec(sum(X; dims=2)), vec(sum(Z; dims=2))) ./ n, vec(sum(Y; dims=2)) ./ n, n, F, zeros(F, 0), T, P)
end

# centred normal equations with the ID block partialled out of the reference block; eigen-decomposition for the ridge path
function _lvl3_solve(XX, XY, xbar, ybar, n, F, Rw, T, P)
    Gc = XX .- n .* (xbar * xbar'); H = XY .- n .* (xbar * ybar')
    A, Bm, C = Gc[1:F, 1:F], Gc[1:F, F+1:end], Gc[F+1:end, F+1:end]
    Cp = pinv(Symmetric((C + C') ./ 2)); HI = H[F+1:end, :]
    As = A - Bm * Cp * Bm'
    ev = eigen(Symmetric((As + As') ./ 2))
    return Lvl3Linear(xbar, ybar, ev.vectors, max.(ev.values, 0.0), ev.vectors' * (H[1:F, :] - Bm * Cp * HI), Cp, Bm, HI, Rw, T, P)
end

# weights for alpha (nothing = IDs only, 0 = minimum-norm least squares)
function lvl3_weights(m::Lvl3Linear, alpha)
    F = size(m.V, 1)
    if alpha === nothing
        WR = zeros(F, size(m.E, 2))
    else
        inv = alpha == 0 ? (keep = m.values .> maximum(m.values) * length(m.values) * eps(Float64); [k ? 1 / v : 0.0 for (k, v) in zip(keep, m.values)]) :
                           1 ./ (m.values .+ alpha)
        WR = m.V * (inv .* m.E)
    end
    return WR, m.Cp * (m.HI - m.B' * WR)
end

# centred features of examples: mean unit features of the example's well (or the given per-example features Fx); its ID rows
function lvl3_features(m::Lvl3Linear, t::Lvl3Task, exs; Fx = nothing)
    F = size(m.V, 1)
    XI = zeros(length(m.xbar) - F, length(exs))
    for (j, e) in enumerate(exs), a in lvl3_id_rows(t, e, m.T, m.P); XI[a, j] = 1; end
    return (isnothing(Fx) ? m.Rw[:, t.ex_well[exs]] : Float64.(Fx[:, exs])) .- m.xbar[1:F], XI .- m.xbar[F+1:end]
end

# per-example predictions (genes x examples, raw scale)
function lvl3_linear_predict(m::Lvl3Linear, t::Lvl3Task, exs, alpha; features = lvl3_features(m, t, exs))
    WR, WI = lvl3_weights(m, alpha)
    return WR' * features[1] .+ WI' * features[2] .+ m.ybar
end

const LVL3_ALPHAS = [10.0^k for k in -6:6]

# ids / ridge / linear for one split on unit features R; ridge alpha = lowest validation MSE (ties: smaller)
# (unit_well = nothing: R holds per-example features, one column per example of t)
function lvl3_linear_baselines(t::Lvl3Task, s, R::AbstractMatrix, unit_well::Union{Nothing,AbstractVector{<:Integer}}; alphas = LVL3_ALPHAS, min_test::Integer = 20)
    sp = lvl3_split(t, s); Fx = isnothing(unit_well) ? R : nothing
    m = isnothing(unit_well) ? Lvl3Linear(t, sp.train, R) : Lvl3Linear(t, sp.train, R, unit_well)
    fv, ft = lvl3_features(m, t, cond_exs(t, sp.val); Fx), lvl3_features(m, t, cond_exs(t, sp.test); Fx)
    Yv = view(t.Y, :, cond_exs(t, sp.val))   # alpha by validation MSE over all validation examples (the training loss)
    val = Dict(a => mean(abs2, Yv .- lvl3_linear_predict(m, t, nothing, a; features=fv)) for a in alphas)
    alpha = first(sort(alphas; by = a -> (isfinite(val[a]) ? val[a] : Inf, a)))
    pred = Dict(name => lvl3_linear_predict(m, t, nothing, a; features=ft) for (name, a) in (("ids", nothing), ("ridge", alpha), ("linear", 0)))
    return (alpha = alpha, val = val, test = sp.test, pred = pred, base = pred["ids"], model = m)
end

# the same ridge in dual form, for wide well features (top-k, all genes): Kw = R'R over all wells of t (one feature column per well); exact for any feature count.
# IDs unpenalized and partialled out: A = S'MS, B = S'MY over training wells; c(alpha) = A^1/2 (A^1/2 K A^1/2 + alpha)^-1 A^+1/2 B, reference effect of well w = Kw[w, train] c
struct Lvl3Kernel
    wtr::Vector{Int}; Q::Matrix{Float64}; D::Vector{Float64}; sA::Matrix{Float64}; QB::Matrix{Float64}
    Cp::Matrix{Float64}; ZY::Matrix{Float64}; ZS::Matrix{Float64}; K::Matrix{Float64}; T::Int; P::Int
end
function Lvl3Kernel(t::Lvl3Task, train, Kw::AbstractMatrix)
    T = length(t.targets); P = length(t.plates); NI = T + P + T * P; G = size(t.Y, 1)
    wtr = sort(unique(t.ex_well[train])); wi = Dict(w => j for (j, w) in enumerate(wtr)); W = length(wtr)
    ne = zeros(W); Ys = zeros(G, W); ZS = zeros(NI, W); ZYt = zeros(G, NI); ZZ = zeros(NI, NI)
    for e in train
        j = wi[t.ex_well[e]]; y = view(t.Y, :, e); ne[j] += 1; Ys[:, j] .+= y
        ids = lvl3_id_rows(t, e, T, P)
        for a in ids; ZS[a, j] += 1; ZYt[:, a] .+= y; for b in ids; ZZ[a, b] += 1; end; end
    end
    Cp = pinv(Symmetric(ZZ)); ZY = Matrix(ZYt')
    A = Diagonal(ne) - ZS' * Cp * ZS; ea = eigen(Symmetric((A + A') ./ 2)); keep = ea.values .> maximum(ea.values) * W * eps(Float64)
    U = ea.vectors[:, keep]; sA = U * Diagonal(sqrt.(ea.values[keep])) * U'; sAp = U * Diagonal(1 ./ sqrt.(ea.values[keep])) * U'
    Kc = Float64.(Kw[:, wtr]); et = eigen(Symmetric(sA * Kc[wtr, :] * sA))
    return Lvl3Kernel(wtr, et.vectors, max.(et.values, 0.0), sA, et.vectors' * (sAp * (Ys' - ZS' * Cp * ZY)), Cp, ZY, ZS, Kc, T, P)
end

# per-example predictions (genes x examples) for alpha (nothing = IDs only, 0 = minimum-norm least squares)
function lvl3_kernel_predict(m::Lvl3Kernel, t::Lvl3Task, exs, alpha)
    G = size(m.ZY, 2)
    if alpha === nothing
        c = zeros(length(m.wtr), G)
    else
        inv = alpha == 0 ? (keep = m.D .> maximum(m.D) * length(m.D) * eps(Float64); [k ? 1 / v : 0.0 for (k, v) in zip(keep, m.D)]) : 1 ./ (m.D .+ alpha)
        c = m.sA * (m.Q * (inv .* m.QB))
    end
    g = m.Cp * (m.ZY - m.ZS * (m.K[m.wtr, :] * c))    # ID weights given the reference effects of the training wells
    ws = unique(t.ex_well[exs]); Fw = Dict(zip(ws, eachcol(Matrix((m.K[ws, :] * c)'))))
    out = zeros(G, length(exs))
    for (j, e) in enumerate(exs)
        out[:, j] .= Fw[t.ex_well[e]]; for a in lvl3_id_rows(t, e, m.T, m.P); out[:, j] .+= view(g, a, :); end
    end
    return out
end

# ids / ridge / linear for one split from the well Gram matrix Kw (as lvl3_linear_baselines)
function lvl3_kernel_baselines(t::Lvl3Task, s, Kw::AbstractMatrix; alphas = LVL3_ALPHAS)
    sp = lvl3_split(t, s); m = Lvl3Kernel(t, sp.train, Kw); ev = cond_exs(t, sp.val); et = cond_exs(t, sp.test); Yv = view(t.Y, :, ev)
    val = Dict(a => mean(abs2, Yv .- lvl3_kernel_predict(m, t, ev, a)) for a in alphas)
    alpha = first(sort(alphas; by = a -> (isfinite(val[a]) ? val[a] : Inf, a)))
    pred = Dict(name => lvl3_kernel_predict(m, t, et, a) for (name, a) in (("ids", nothing), ("ridge", alpha), ("linear", 0)))
    return (alpha = alpha, val = val, test = sp.test, pred = pred, base = pred["ids"], model = m)
end

# reference features of every well of t (features x wells, mean over the well's reference columns): hvg = the hvg panel; topk = median top-k values at
# their gene rows (0 elsewhere); topk_rank = (K + 1 - r) / K at the top-k genes; all = every gene; cells / cells_frac: lvl3_cell_features
function lvl3_well_features(t::Lvl3Task, kind::AbstractString; data_path::AbstractString = default_data_path(), cells_path::AbstractString = default_lvl3_cells_path(t.ref, t.source))
    kind in ("cells", "cells_frac") && return lvl3_cell_features(t, kind; cells_path)
    cols = unique(reduce(vcat, t.well_src)); ci = Dict(c => j for (j, c) in enumerate(cols))
    X = if kind == "hvg"
        jldopen(f -> f["X_panel/hvg"][:, cols], data_path, "r")
    elseif kind == "all"
        jldopen(f -> f["X"][:, cols], data_path, "r")
    elseif kind in ("topk", "topk_rank")
        ids, x = jldopen(f -> (f["topk_ids"][:, cols], f["topk_x"][:, cols]), data_path, "r"); n = jldopen(f -> length(f["medians"]), data_path, "r")
        kind == "topk" ? topk_value_features(ids, x, n) : topk_features(ids, n, cols)
    else
        error("lvl3 well features: kind must be hvg, topk, topk_rank or all, got $kind")
    end
    return reduce(hcat, [vec(mean(Float64.(X[:, [ci[c] for c in cs]]); dims=2)) for cs in t.well_src])
end

# single-cell floors: cells = mean over the well's stored reference cells of each cell's top-k values at their gene rows; cells_frac = that mean stacked on the
# fraction of those cells with the gene in their top-k (every cell of test drugs, up to the file's cap otherwise; scripts/prepare_lvl3_cells.jl)
function lvl3_cell_features(t::Lvl3Task, kind::AbstractString; cells_path::AbstractString = default_lvl3_cells_path(t.ref, t.source))
    isfile(cells_path) || error("no lvl3 cell file $cells_path: build it with scripts/prepare_lvl3_cells.jl")
    ids, x, len, ptr, fc, n = jldopen(f -> (f["ids"], f["x"], f["len"], f["ptr"], f["cols"], length(f["medians"])), cells_path, "r")
    cp = Dict(c => j for (j, c) in enumerate(fc)); cols = unique(reduce(vcat, t.well_src))
    all(c -> haskey(cp, c), cols) || error("$cells_path lacks reference columns of $(t.name)")
    frac = kind == "cells_frac"; Sx = zeros(n, length(cols)); Sf = frac ? zeros(n, length(cols)) : Sx; nc = zeros(Int, length(cols))
    Threads.@threads for j in eachindex(cols)
        r = ptr[cp[cols[j]]]:ptr[cp[cols[j]]+1]-1; nc[j] = length(r)
        @inbounds for i in r, q in 1:len[i]; g = ids[q, i]; Sx[g, j] += x[q, i]; frac && (Sf[g, j] += 1); end
    end
    ci = Dict(c => j for (j, c) in enumerate(cols)); m(S, cs) = vec(sum(S[:, [ci[c] for c in cs]]; dims=2)) ./ sum(nc[[ci[c] for c in cs]])
    return reduce(hcat, [frac ? vcat(m(Sx, cs), m(Sf, cs)) : m(Sx, cs) for cs in t.well_src])
end

# per-example features: mean of every line except the target in the example's reference wells (the reference line included; columns of X = pseudobulks)
function lvl3_all_lines_features(t::Lvl3Task, X::AbstractMatrix, meta::NamedTuple)
    bywell = Dict{String,Vector{Int}}(); for i in eachindex(meta.well); push!(get!(bywell, meta.well[i], Int[]), i); end
    out = zeros(Float32, size(X, 1), n_examples(t)); S = Dict{String,Vector{Float64}}()
    for e in 1:n_examples(t)
        tl = t.targets[ex_target(t, e)]; acc = zeros(size(X, 1)); nw = 0
        for c in t.well_src[t.ex_well[e]]
            w = meta.well[c]; cs = [i for i in bywell[w] if meta.cell_line[i] != tl]
            acc .+= get!(() -> vec(sum(Float64.(X[:, bywell[w]]); dims=2)), S, w); for i in bywell[w]; meta.cell_line[i] == tl && (acc .-= X[:, i]); end
            nw += length(cs)
        end
        out[:, e] = acc ./ nw
    end
    return out
end

# copy the reference: the ID-only prediction plus the reference's deviation from its own plate mean over the reference columns of training wells (BioPert's reference delta)
function lvl3_copy_ref(t::Lvl3Task, s, X::AbstractMatrix, col_plate::AbstractVector, ids_pred::AbstractMatrix, exs)
    sp = lvl3_split(t, s); cols = unique(reduce(vcat, t.well_src[sp.wells.train])); pm = Dict{String,Vector{Float64}}(); pn = Dict{String,Int}()
    for c in cols; p = col_plate[c]; pm[p] = get(pm, p, zeros(size(X, 1))) .+ X[:, c]; pn[p] = get(pn, p, 0) + 1; end
    dev(w) = vec(mean(reduce(hcat, [Float64.(X[:, c]) .- pm[col_plate[c]] ./ pn[col_plate[c]] for c in t.well_src[w]]); dims=2))
    D = Dict(w => dev(w) for w in unique(t.ex_well[exs]))
    return ids_pred .+ reduce(hcat, [D[t.ex_well[e]] for e in exs])
end

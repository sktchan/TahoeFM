# lvl3 linear baselines: [reference features, target / plate / target x plate one-hots]; ids = IDs only, ridge = penalty on the reference only (IDs unpenalized), linear = no penalty

struct Lvl3Linear
    xbar::Vector{Float64}     # mean of the training rows: reference features, then ID one-hots
    ybar::Vector{Float64}     # mean training target
    V::Matrix{Float64}        # eigenvectors of the reference Gram with the IDs partialled out
    values::Vector{Float64}   # its eigenvalues (clamped at 0)
    E::Matrix{Float64}        # V' times the reference-target cross-product with the IDs partialled out
    Cp::Matrix{Float64}       # pseudo-inverse of the ID Gram
    B::Matrix{Float64}        # reference x ID Gram block
    HI::Matrix{Float64}       # ID x target cross-product
    Rw::Matrix{Float64}       # features x wells: mean of each well's unit features
    T::Int                    # targets
    P::Int                    # plates
end

# rows of an example in the ID block: target, plate, (target, plate) pair
function lvl3_id_rows(task::Lvl3Task, e::Integer, n_targets::Int, n_plates::Int)
    target = ex_target(task, e)
    plate = ex_plate(task, e)
    return (target, n_targets + plate, n_targets + n_plates + (plate - 1) * n_targets + target)
end

# exact sufficient statistics of the training rows (every training example paired with every unit of its well) from well
# sums; IDs partialled out of the reference block
function Lvl3Linear(task::Lvl3Task, train, R::AbstractMatrix, unit_well::AbstractVector{<:Integer})
    n_feat = size(R, 1)
    num_genes = size(task.Y, 1)
    n_wells = length(task.wells)
    n_targets = length(task.targets)
    n_plates = length(task.plates)
    n_id_rows = n_targets + n_plates + n_targets * n_plates
    # units and unit-feature sums per well
    unit_count = zeros(n_wells)
    well_sums = zeros(n_feat, n_wells)
    R64 = Float64.(R)
    for (u, w) in enumerate(unit_well)
        unit_count[w] += 1
        well_sums[:, w] .+= view(R64, :, u)
    end
    # per well: training examples, their target sums and ID-row counts; ID Gram / cross-products weighted by the well's units
    well_ex = zeros(n_wells)
    well_y = zeros(num_genes, n_wells)
    well_z = zeros(n_id_rows, n_wells)
    ZZ = zeros(n_id_rows, n_id_rows)
    YZ = zeros(num_genes, n_id_rows)
    zsum = zeros(n_id_rows)
    ysum = zeros(num_genes)
    n_rows = 0.0
    for e in train
        w = task.ex_well[e]
        w_units = unit_count[w]
        w_units > 0 || error("lvl3 well $(task.wells[w]) has training examples but no unit")
        id_rows = lvl3_id_rows(task, e, n_targets, n_plates)
        y = view(task.Y, :, e)
        well_ex[w] += 1
        well_y[:, w] .+= y
        ysum .+= w_units .* y
        n_rows += w_units
        for a in id_rows
            well_z[a, w] += 1
            zsum[a] += w_units
            YZ[:, a] .+= w_units .* y
            for b in id_rows
                ZZ[a, b] += w_units
            end
        end
    end
    # Gram and cross-product of the rows [unit features; ID one-hots]
    XX = [R64 * (well_ex[unit_well] .* R64') well_sums * well_z'; (well_sums * well_z')' ZZ]
    XY = [well_sums * well_y'; YZ']
    return _lvl3_solve(XX, XY, vcat(well_sums * well_ex, zsum) ./ n_rows, ysum ./ n_rows, n_rows, n_feat,
                       well_sums ./ max.(unit_count, 1)', n_targets, n_plates)
end

# the same model on per-example features Fx (features x examples, all examples of task): every training example is one row
function Lvl3Linear(task::Lvl3Task, train, Fx::AbstractMatrix)
    n_feat = size(Fx, 1)
    n_targets = length(task.targets)
    n_plates = length(task.plates)
    n_id_rows = n_targets + n_plates + n_targets * n_plates
    n_rows = length(train)
    X = Float64.(Fx[:, train])
    Y = Float64.(task.Y[:, train])
    Z = zeros(n_id_rows, n_rows)
    for (j, e) in enumerate(train), a in lvl3_id_rows(task, e, n_targets, n_plates)
        Z[a, j] = 1
    end
    XX = [X * X' X * Z'; Z * X' Z * Z']
    XY = [X * Y'; Z * Y']
    return _lvl3_solve(XX, XY, vcat(vec(sum(X; dims=2)), vec(sum(Z; dims=2))) ./ n_rows, vec(sum(Y; dims=2)) ./ n_rows, n_rows,
                       n_feat, zeros(n_feat, 0), n_targets, n_plates)
end

# centred normal equations with the ID block partialled out of the reference block; eigen-decomposition for the ridge path
function _lvl3_solve(XX, XY, xbar, ybar, n_rows, n_feat, Rw, n_targets, n_plates)
    XX_c = XX .- n_rows .* (xbar * xbar')
    XY_c = XY .- n_rows .* (xbar * ybar')
    # blocks of XX_c: A = reference, Bm = reference x ID, C = ID
    A, Bm, C = XX_c[1:n_feat, 1:n_feat], XX_c[1:n_feat, n_feat+1:end], XX_c[n_feat+1:end, n_feat+1:end]
    Cp = pinv(Symmetric((C + C') ./ 2))
    HI = XY_c[n_feat+1:end, :]
    A_partial = A - Bm * Cp * Bm'   # reference block with the IDs partialled out
    eig = eigen(Symmetric((A_partial + A_partial') ./ 2))
    return Lvl3Linear(
        xbar, ybar, eig.vectors, max.(eig.values, 0.0), eig.vectors' * (XY_c[1:n_feat, :] - Bm * Cp * HI),
        Cp, Bm, HI, Rw, n_targets, n_plates,
    )
end

# weights for alpha (nothing = IDs only, 0 = minimum-norm least squares)
function lvl3_weights(model::Lvl3Linear, alpha)
    n_feat = size(model.V, 1)
    if alpha === nothing
        WR = zeros(n_feat, size(model.E, 2))
    else
        inv_evals = if alpha == 0
            # pseudo-inverse: eigenvalues below the rank cutoff get 0
            keep = model.values .> maximum(model.values) * length(model.values) * eps(Float64)
            [k ? 1 / v : 0.0 for (k, v) in zip(keep, model.values)]
        else
            1 ./ (model.values .+ alpha)
        end
        WR = model.V * (inv_evals .* model.E)
    end
    return WR, model.Cp * (model.HI - model.B' * WR)
end

# centred features of examples: mean unit features of the example's well (or the given per-example features Fx); its ID rows
function lvl3_features(model::Lvl3Linear, task::Lvl3Task, exs; Fx = nothing)
    n_feat = size(model.V, 1)
    X_ids = zeros(length(model.xbar) - n_feat, length(exs))
    for (j, e) in enumerate(exs), a in lvl3_id_rows(task, e, model.T, model.P)
        X_ids[a, j] = 1
    end
    return (
        (isnothing(Fx) ? model.Rw[:, task.ex_well[exs]] : Float64.(Fx[:, exs])) .- model.xbar[1:n_feat],
        X_ids .- model.xbar[n_feat+1:end],
    )
end

# per-example predictions (genes x examples, raw scale)
function lvl3_linear_predict(model::Lvl3Linear, task::Lvl3Task, exs, alpha; features = lvl3_features(model, task, exs))
    WR, WI = lvl3_weights(model, alpha)
    return WR' * features[1] .+ WI' * features[2] .+ model.ybar
end

const LVL3_ALPHAS = [10.0^k for k in -6:6]

# ids / ridge / linear for one split on unit features R; ridge alpha = lowest validation MSE (ties: smaller)
# (unit_well = nothing: R holds per-example features, one column per example of task)
function lvl3_linear_baselines(task::Lvl3Task, split_col, R::AbstractMatrix, unit_well::Union{Nothing,AbstractVector{<:Integer}};
                               alphas = LVL3_ALPHAS, min_test::Integer = 20)
    splits = lvl3_split(task, split_col)
    Fx = isnothing(unit_well) ? R : nothing
    model = isnothing(unit_well) ? Lvl3Linear(task, splits.train, R) : Lvl3Linear(task, splits.train, R, unit_well)
    feat_val, feat_test = lvl3_features(model, task, cond_exs(task, splits.val); Fx), lvl3_features(model, task, cond_exs(task, splits.test); Fx)
    Y_val = view(task.Y, :, cond_exs(task, splits.val))   # alpha by validation MSE over all validation examples (the training loss)
    val = Dict(a => mean(abs2, Y_val .- lvl3_linear_predict(model, task, nothing, a; features=feat_val)) for a in alphas)
    alpha = first(sort(alphas; by = a -> (isfinite(val[a]) ? val[a] : Inf, a)))
    pred = Dict(
        name => lvl3_linear_predict(model, task, nothing, a; features=feat_test)
        for (name, a) in (("ids", nothing), ("ridge", alpha), ("linear", 0))
    )
    return (alpha = alpha, val = val, test = splits.test, pred = pred, base = pred["ids"], model = model)
end

# the same ridge in dual form, for wide well features (top-k, all genes): Kw = R'R over all wells of task (one feature
# column per well); exact for any feature count.
# IDs unpenalized and partialled out: A = S'MS, B = S'MY over training wells; c(alpha) = A^1/2 (A^1/2 K A^1/2 +
# alpha)^-1 A^+1/2 B, reference effect of well w = Kw[w, train] c
struct Lvl3Kernel
    wtr::Vector{Int}          # training wells
    Q::Matrix{Float64}        # eigenvectors of A^1/2 K A^1/2 (K over the training wells)
    D::Vector{Float64}        # its eigenvalues (clamped at 0)
    sA::Matrix{Float64}       # A^1/2
    QB::Matrix{Float64}       # Q' A^+1/2 B
    Cp::Matrix{Float64}       # pseudo-inverse of the ID Gram
    ZY::Matrix{Float64}       # ID x gene cross-product
    ZS::Matrix{Float64}       # ID rows x training wells: example counts
    K::Matrix{Float64}        # Kw of every well against the training wells
    T::Int                    # targets
    P::Int                    # plates
end
function Lvl3Kernel(task::Lvl3Task, train, Kw::AbstractMatrix)
    n_targets = length(task.targets)
    n_plates = length(task.plates)
    n_id_rows = n_targets + n_plates + n_targets * n_plates
    num_genes = size(task.Y, 1)
    train_wells = sort(unique(task.ex_well[train]))
    well_idx = Dict(w => j for (j, w) in enumerate(train_wells))
    n_wells = length(train_wells)
    well_ex = zeros(n_wells)
    well_y = zeros(num_genes, n_wells)
    ZS = zeros(n_id_rows, n_wells)
    ZYt = zeros(num_genes, n_id_rows)
    ZZ = zeros(n_id_rows, n_id_rows)
    for e in train
        j = well_idx[task.ex_well[e]]
        y = view(task.Y, :, e)
        well_ex[j] += 1
        well_y[:, j] .+= y
        id_rows = lvl3_id_rows(task, e, n_targets, n_plates)
        for a in id_rows
            ZS[a, j] += 1
            ZYt[:, a] .+= y
            for b in id_rows
                ZZ[a, b] += 1
            end
        end
    end
    Cp = pinv(Symmetric(ZZ))
    ZY = Matrix(ZYt')
    # A^1/2 and A^+1/2 on the range of A
    A = Diagonal(well_ex) - ZS' * Cp * ZS
    eig_a = eigen(Symmetric((A + A') ./ 2))
    keep = eig_a.values .> maximum(eig_a.values) * n_wells * eps(Float64)
    U = eig_a.vectors[:, keep]
    sA = U * Diagonal(sqrt.(eig_a.values[keep])) * U'
    sAp = U * Diagonal(1 ./ sqrt.(eig_a.values[keep])) * U'
    Kc = Float64.(Kw[:, train_wells])
    eig_t = eigen(Symmetric(sA * Kc[train_wells, :] * sA))
    return Lvl3Kernel(
        train_wells, eig_t.vectors, max.(eig_t.values, 0.0), sA, eig_t.vectors' * (sAp * (well_y' - ZS' * Cp * ZY)),
        Cp, ZY, ZS, Kc, n_targets, n_plates,
    )
end

# per-example predictions (genes x examples) for alpha (nothing = IDs only, 0 = minimum-norm least squares)
function lvl3_kernel_predict(kernel::Lvl3Kernel, task::Lvl3Task, exs, alpha)
    num_genes = size(kernel.ZY, 2)
    if alpha === nothing
        dual_coef = zeros(length(kernel.wtr), num_genes)
    else
        inv_evals = if alpha == 0
            keep = kernel.D .> maximum(kernel.D) * length(kernel.D) * eps(Float64)
            [k ? 1 / v : 0.0 for (k, v) in zip(keep, kernel.D)]
        else
            1 ./ (kernel.D .+ alpha)
        end
        dual_coef = kernel.sA * (kernel.Q * (inv_evals .* kernel.QB))
    end
    # ID weights given the reference effects of the training wells
    id_weights = kernel.Cp * (kernel.ZY - kernel.ZS * (kernel.K[kernel.wtr, :] * dual_coef))
    wells = unique(task.ex_well[exs])
    ref_effect = Dict(zip(wells, eachcol(Matrix((kernel.K[wells, :] * dual_coef)'))))
    out = zeros(num_genes, length(exs))
    for (j, e) in enumerate(exs)
        out[:, j] .= ref_effect[task.ex_well[e]]
        for a in lvl3_id_rows(task, e, kernel.T, kernel.P)
            out[:, j] .+= view(id_weights, a, :)
        end
    end
    return out
end

# ids / ridge / linear for one split from the well Gram matrix Kw (as lvl3_linear_baselines)
function lvl3_kernel_baselines(task::Lvl3Task, split_col, Kw::AbstractMatrix; alphas = LVL3_ALPHAS)
    splits = lvl3_split(task, split_col)
    kernel = Lvl3Kernel(task, splits.train, Kw)
    val_exs = cond_exs(task, splits.val)
    test_exs = cond_exs(task, splits.test)
    Y_val = view(task.Y, :, val_exs)
    val = Dict(a => mean(abs2, Y_val .- lvl3_kernel_predict(kernel, task, val_exs, a)) for a in alphas)
    alpha = first(sort(alphas; by = a -> (isfinite(val[a]) ? val[a] : Inf, a)))
    pred = Dict(name => lvl3_kernel_predict(kernel, task, test_exs, a) for (name, a) in (("ids", nothing), ("ridge", alpha), ("linear", 0)))
    return (alpha = alpha, val = val, test = splits.test, pred = pred, base = pred["ids"], model = kernel)
end

# reference features of every well of task (features x wells, mean over the well's reference columns): hvg = the hvg
# panel; topk = median top-k values at
# their gene rows (0 elsewhere); topk_rank = (K + 1 - r) / K at the top-k genes; all = every gene; cells / cells_frac: lvl3_cell_features
function lvl3_well_features(task::Lvl3Task, kind::AbstractString; data_path::AbstractString = default_data_path(),
                            cells_path::AbstractString = default_lvl3_cells_path(task.ref, task.source))
    kind in ("cells", "cells_frac", "cells_rank") && return lvl3_cell_features(task, kind; cells_path)
    kind in ("cells_hvg", "cells_hvg_rank") && return lvl3_cell_panel_features(task, kind)
    cols = unique(reduce(vcat, task.well_src))
    col_idx = Dict(c => j for (j, c) in enumerate(cols))
    X = if kind == "hvg"
        jldopen(f -> f["X_panel/hvg"][:, cols], data_path, "r")
    elseif kind == "hvg_rank"
        X_hvg, medians = jldopen(f -> (f["X_panel/hvg"][:, cols], f["medians"][f["panels"].hvg]), data_path, "r")
        panel_rank_features(X_hvg, medians)
    elseif kind == "all"
        jldopen(f -> f["X"][:, cols], data_path, "r")
    elseif kind in ("topk", "topk_rank")
        ids, x = jldopen(f -> (f["topk_ids"][:, cols], f["topk_x"][:, cols]), data_path, "r")
        n_ids = jldopen(f -> length(f["medians"]), data_path, "r")
        kind == "topk" ? topk_value_features(ids, x, n_ids) : topk_features(ids, n_ids, cols)
    else
        error("lvl3 well features: kind must be hvg, hvg_rank, topk, topk_rank or all, got $kind")
    end
    return reduce(hcat, [vec(mean(Float64.(X[:, [col_idx[c] for c in src_cols]]); dims=2)) for src_cols in task.well_src])
end

# single-cell floors: cells = mean over the well's stored reference cells of each cell's top-k values at their gene
# rows; cells_frac = that mean stacked on the
# fraction of those cells with the gene in their top-k; cells_rank = mean of their top-k rank features (every cell of test drugs, up to the file's cap otherwise;
# scripts/prepare_lvl3_cells.jl)
function lvl3_cell_features(task::Lvl3Task, kind::AbstractString; cells_path::AbstractString = default_lvl3_cells_path(task.ref, task.source))
    isfile(cells_path) || error("no lvl3 cell file $cells_path: build it with scripts/prepare_lvl3_cells.jl")
    ids, x, lens, ptr, file_cols, n_ids = jldopen(
        f -> (f["ids"], f["x"], f["len"], f["ptr"], f["cols"], length(f["medians"])), cells_path, "r",
    )
    file_pos = Dict(c => j for (j, c) in enumerate(file_cols))
    cols = unique(reduce(vcat, task.well_src))
    all(c -> haskey(file_pos, c), cols) || error("$cells_path lacks reference columns of $(task.name)")
    with_frac = kind == "cells_frac"
    use_rank = kind == "cells_rank"
    top_k = size(ids, 1)
    # per reference column: sums of the cells' top-k values and counts of cells with each gene in their top-k
    val_sums = zeros(n_ids, length(cols))
    frac_counts = with_frac ? zeros(n_ids, length(cols)) : val_sums
    n_cells = zeros(Int, length(cols))
    Threads.@threads for j in eachindex(cols)
        cell_range = ptr[file_pos[cols[j]]]:ptr[file_pos[cols[j]]+1]-1
        n_cells[j] = length(cell_range)
        @inbounds for i in cell_range, slot in 1:lens[i]
            gene = ids[slot, i]
            val_sums[gene, j] += use_rank ? Float32((top_k + 1 - slot) / top_k) : x[slot, i]
            if with_frac
                frac_counts[gene, j] += 1
            end
        end
    end
    col_idx = Dict(c => j for (j, c) in enumerate(cols))
    # per-cell mean over the cells of the well's reference columns
    well_mean(sums, src_cols) = vec(sum(sums[:, [col_idx[c] for c in src_cols]]; dims=2)) ./ sum(n_cells[[col_idx[c] for c in src_cols]])
    return reduce(hcat, [
        with_frac ? vcat(well_mean(val_sums, src_cols), well_mean(frac_counts, src_cols)) : well_mean(val_sums, src_cols)
        for src_cols in task.well_src
    ])
end

# the same floors on the hvg panel of the same cells: cells_hvg = mean values, cells_hvg_rank = mean rank features
function lvl3_cell_panel_features(task::Lvl3Task, kind::AbstractString;
                                  cells_path::AbstractString = default_lvl3_cells_path(task.ref, task.source; genes = "panel"))
    isfile(cells_path) || error("no lvl3 cell file $cells_path: build it with scripts/prepare_lvl3_cells.jl genes=panel")
    X, ptr, file_cols, medians = jldopen(f -> (f["X"], f["ptr"], f["cols"], f["medians"]), cells_path, "r")
    file_pos = Dict(c => j for (j, c) in enumerate(file_cols))
    cols = unique(reduce(vcat, task.well_src))
    all(c -> haskey(file_pos, c), cols) || error("$cells_path lacks reference columns of $(task.name)")
    sums = zeros(size(X, 1), length(cols))
    n_cells = zeros(Int, length(cols))
    Threads.@threads for j in eachindex(cols)
        cell_range = ptr[file_pos[cols[j]]]:ptr[file_pos[cols[j]]+1]-1
        n_cells[j] = length(cell_range)
        for part in Iterators.partition(cell_range, 1000)
            values = X[:, part]
            feats = kind == "cells_hvg_rank" ? panel_rank_features(values, medians) : values
            sums[:, j] .+= vec(sum(Float64.(feats); dims=2))
        end
    end
    col_idx = Dict(c => j for (j, c) in enumerate(cols))
    return reduce(hcat, [
        vec(sum(sums[:, [col_idx[c] for c in src_cols]]; dims=2)) ./ sum(n_cells[[col_idx[c] for c in src_cols]])
        for src_cols in task.well_src
    ])
end

# per-example features: mean of every line except the target in the example's reference wells (the reference line
# included; columns of X = pseudobulks)
function lvl3_all_lines_features(task::Lvl3Task, X::AbstractMatrix, meta::NamedTuple)
    well_cols = Dict{String,Vector{Int}}()
    for i in eachindex(meta.well)
        push!(get!(well_cols, meta.well[i], Int[]), i)
    end
    out = zeros(Float32, size(X, 1), n_examples(task))
    well_sums = Dict{String,Vector{Float64}}()   # cached sum over every line of a well
    for e in 1:n_examples(task)
        target_line = task.targets[ex_target(task, e)]
        line_sum = zeros(size(X, 1))
        n_lines = 0
        for c in task.well_src[task.ex_well[e]]
            w = meta.well[c]
            other_lines = [i for i in well_cols[w] if meta.cell_line[i] != target_line]
            line_sum .+= get!(() -> vec(sum(Float64.(X[:, well_cols[w]]); dims=2)), well_sums, w)
            for i in well_cols[w]
                if meta.cell_line[i] == target_line
                    line_sum .-= X[:, i]
                end
            end
            n_lines += length(other_lines)
        end
        out[:, e] = line_sum ./ n_lines
    end
    return out
end

# copy the reference: the ID-only prediction plus the reference's deviation from its own plate mean over the reference
# columns of training wells (BioPert's reference delta)
function lvl3_copy_ref(task::Lvl3Task, split_col, X::AbstractMatrix, col_plate::AbstractVector, ids_pred::AbstractMatrix, exs)
    splits = lvl3_split(task, split_col)
    cols = unique(reduce(vcat, task.well_src[splits.wells.train]))
    plate_sums = Dict{String,Vector{Float64}}()
    plate_n = Dict{String,Int}()
    for c in cols
        plate = col_plate[c]
        plate_sums[plate] = get(plate_sums, plate, zeros(size(X, 1))) .+ X[:, c]
        plate_n[plate] = get(plate_n, plate, 0) + 1
    end
    # mean over the well's reference columns of each column minus its plate mean
    ref_delta(w) = vec(mean(reduce(hcat, [
        Float64.(X[:, c]) .- plate_sums[col_plate[c]] ./ plate_n[col_plate[c]] for c in task.well_src[w]
    ]); dims=2))
    well_delta = Dict(w => ref_delta(w) for w in unique(task.ex_well[exs]))
    return ids_pred .+ reduce(hcat, [well_delta[task.ex_well[e]] for e in exs])
end

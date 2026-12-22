# plate-position control: "project" (default) removes the span of the train plate-position means from every column; "subtract" is I_split.md's per-(position, block) subtraction (injects a class code, see DECISIONS.md)

# pos_correct config value -> method: false / 0 -> nothing, true -> "project", "project" | "subtract"
function pos_method(value)
    (value === false || value == 0) && return nothing
    value === true && return "project"
    value in ("project", "subtract") || error("pos_correct must be false, true, \"project\" or \"subtract\", got $value")
    return String(value)
end

# residuals of F centred per (plate, cell line) over the train columns, averaged per train well of blocks 1-4: (W
# features x wells, well positions, well blocks); cols = sample indices of F's columns
function well_residuals(F::AbstractMatrix, meta::NamedTuple, cols::AbstractVector{<:Integer}, train::AbstractVector{<:Integer})
    n_feat = size(F, 1)
    group_key = [meta.plate[c] * "|" * meta.cell_line[c] for c in cols]
    # per-(plate, cell line) mean of the train columns
    group_mean = Dict{String,Vector{Float64}}()
    group_n = Dict{String,Int}()
    for j in train
        sums = get!(() -> zeros(n_feat), group_mean, group_key[j])
        sums .+= view(F, :, j)
        group_n[group_key[j]] = get(group_n, group_key[j], 0) + 1
    end
    for (k, sums) in group_mean
        sums ./= group_n[k]
    end
    # train columns of each well in blocks 1-4
    wells = Dict{String,Vector{Int}}()
    for j in train
        if meta.block[cols[j]] > 0
            push!(get!(wells, meta.well[cols[j]], Int[]), j)
        end
    end
    well_names = sort(collect(keys(wells)))
    W = zeros(n_feat, length(well_names))
    for (i, w) in enumerate(well_names)
        for j in wells[w]
            W[:, i] .+= view(F, :, j) .- group_mean[group_key[j]]
        end
        W[:, i] ./= length(wells[w])
    end
    return W, [meta.pos[cols[wells[w][1]]] for w in well_names], [meta.block[cols[wells[w][1]]] for w in well_names]
end

# position effect (features x 96 positions x blocks 0-4): for each (position, block) the median train-well residual at
# that position in the other blocks (>= min_wells wells, else 0)
function position_effect(F::AbstractMatrix, meta::NamedTuple, cols::AbstractVector{<:Integer}, train::AbstractVector{<:Integer};
                         min_wells::Int = 3)
    W, well_pos, well_block = well_residuals(F, meta, cols, train)
    effect = zeros(Float32, size(F, 1), 96, 5)
    for block in 0:4, pos in 0:95
        others = findall((well_pos .== pos) .& (well_block .!= block))
        if length(others) >= min_wells
            effect[:, pos+1, block+1] .= vec(median(W[:, others], dims=2))
        end
    end
    return effect
end

# orthonormal basis (features x r) of the train-well residual means per plate position, centred over positions (r <=
# positions with a train well - 1)
function position_basis(F::AbstractMatrix, meta::NamedTuple, cols::AbstractVector{<:Integer}, train::AbstractVector{<:Integer};
                        rtol::Float64 = 1e-6)
    W, well_pos, _ = well_residuals(F, meta, cols, train)
    pos_means = reduce(hcat, [vec(mean(W[:, well_pos .== pos], dims=2)) for pos in 0:95 if any(well_pos .== pos)])
    pos_means .-= mean(pos_means, dims=2)
    decomp = svd(pos_means)
    n_keep = count(>(rtol * max(decomp.S[1], eps())), decomp.S)
    return decomp.U[:, 1:n_keep]
end

# F corrected for plate position, estimated on the train columns; project: the same linear map for every column (no
# metadata at application),
# subtract: F minus the effect at each column's own (position, block), a vector that is constant within a drug and differs between drugs
function pos_correct(F::AbstractMatrix, meta::NamedTuple, cols::AbstractVector{<:Integer}, train::AbstractVector{<:Integer};
                     method::AbstractString = "project", min_wells::Int = 3)
    if method == "project"
        U = Float32.(position_basis(F, meta, cols, train))
        F32 = Matrix{Float32}(F)
        return F32 .- U * (U' * F32)
    end
    method == "subtract" || error("position correction method must be project or subtract, got $method")
    effect = position_effect(F, meta, cols, train; min_wells)
    corrected = similar(F, Float32)
    for (j, c) in enumerate(cols)
        corrected[:, j] .= view(F, :, j) .- view(effect, :, meta.pos[c] + 1, meta.block[c] + 1)
    end
    return corrected
end

# lvl3 data: reference line's treated profile (same well or the drug's well at another dose) + target / plate ids -> the
# target line's pseudobulk of a well; seen targets, unseen drugs

struct Lvl3Task
    name::String
    ref::String
    source::String                 # "same" (the well's own reference) or "other" (the drug's reference wells at another dose)
    genes::Vector{String}          # symbols of the output rows
    drugs::Vector{String}
    doses::Vector{String}
    targets::Vector{String}
    plates::Vector{String}
    wells::Vector{String}
    well_plate::Vector{Int}
    well_drug::Vector{Int}
    well_dose::Vector{Int}
    well_src::Vector{Vector{Int}}  # pseudobulk columns of the reference line that describe each well (averaged)
    Y::Matrix{Float32}             # output genes x examples: target pseudobulks (log1p CP10k), ordered by condition
    ex_well::Vector{Int}
    ex_cond::Vector{Int}
    ex_pb::Vector{Int}
    cond_drug::Vector{Int}
    cond_dose::Vector{Int}
    cond_target::Vector{Int}
    cond_ptr::Vector{Int}
    seeds::Vector{String}
    split::Matrix{Int8}            # drugs x seeds: 1 train, 2 validation, 3 test, 0 dropped (clustered with a test drug)
end

const LVL3_DOSES = ["0.05 uM", "0.5 uM", "5.0 uM"]
# reference dose of each target dose for source = "other": one dose step down (0.05 uM: one step up), Ridge check Dec 8
const LVL3_SRC_DOSE = Dict("5.0 uM" => "0.5 uM", "0.5 uM" => "0.05 uM", "0.05 uM" => "0.5 uM")
# index file name; a dose subset is tagged, e.g. lvl3_CVCL_0459_other_5uM.jld2
lvl3_dose_tag(doses) = Set(doses) == Set(LVL3_DOSES) ? "" :
    "_" * join([replace(replace(dose, ".0 uM" => "uM"), " uM" => "uM") for dose in doses], "-")
default_lvl3_path(ref::AbstractString = "CVCL_0459", source::AbstractString = "same", doses = LVL3_DOSES) =
    joinpath(PKG_DIR, "data", "lvl3_$(ref)_$(source)$(lvl3_dose_tag(doses)).jld2")
# reference cells of a reference line and source (scripts/prepare_lvl3_cells.jl on the all-dose index; dose subsets read
# the same file); genes = panel: the same cells on the hvg panel
default_lvl3_cells_path(ref::AbstractString = "CVCL_0459", source::AbstractString = "other"; genes::AbstractString = "topk") =
    joinpath(PKG_DIR, "data", "lvl3_cells_$(ref)_$(source)$(genes == "panel" ? "_hvg" : "").jld2")

# index of the task from the pseudobulk table. Wells: treated, at one of `doses`, off `drop_plates`, at their plate's dose
# (drops the Adagrasib control wells on other-dose plates), with a reference source; examples = every other line of them.
# Conditions = (target, drug, dose). test = ood drugs (all doses), dropped = other drugs in a structure cluster with one,
# validation = whole clusters in seeded order up to val_frac of the drugs
function lvl3_index(meta::NamedTuple, ood, cluster::AbstractDict; ref::AbstractString, source::AbstractString = "same",
                    doses = LVL3_DOSES, src_dose::AbstractDict = LVL3_SRC_DOSE, drop_plates = ["plate13"], seeds = 42:46,
                    val_frac::Real = 0.15)
    source in ("same", "other") || error("lvl3 source must be same or other, got $source")
    n_pb = length(meta.well)
    treated = [meta.drug[i] != "DMSO" && !(meta.plate[i] in drop_plates) for i in 1:n_pb]
    # dose of each plate = the dose of most of its treated wells
    plate_dose = Dict{String,String}()
    for p in unique(meta.plate[treated])
        plate_dose[p] = mode(meta.dose[i] for i in 1:n_pb if treated[i] && meta.plate[i] == p)
    end
    valid = [treated[i] && meta.dose[i] == plate_dose[meta.plate[i]] for i in 1:n_pb]
    ref_col = Dict(meta.well[i] => i for i in 1:n_pb if valid[i] && meta.cell_line[i] == ref)
    # reference columns of each (drug, dose)
    ref_cols = Dict{Tuple{String,String},Vector{Int}}()
    for (w, i) in ref_col
        push!(get!(ref_cols, (meta.drug[i], meta.dose[i]), Int[]), i)
    end
    # reference columns of column i: its own well's ("same"), or the drug's at the source dose ("other")
    ref_columns(i) = if source == "same"
        haskey(ref_col, meta.well[i]) ? [ref_col[meta.well[i]]] : Int[]
    else
        sort(get(ref_cols, (meta.drug[i], src_dose[meta.dose[i]]), Int[]))
    end
    examples = [i for i in 1:n_pb if valid[i] && meta.dose[i] in doses && meta.cell_line[i] != ref && !isempty(ref_columns(i))]
    isempty(examples) && error("no lvl3 examples for reference $ref, source $source")
    drugs = sort(unique(meta.drug[examples]))
    dose_list = [String(d) for d in doses if d in meta.dose[examples]]
    targets = sort(unique(meta.cell_line[examples]))
    plates = sort(unique(meta.plate[examples]); by = p -> (length(p), p))
    wells = sort(unique(meta.well[examples]))
    drug_id = Dict(s => i for (i, s) in enumerate(drugs))
    dose_id = Dict(s => i for (i, s) in enumerate(dose_list))
    target_id = Dict(s => i for (i, s) in enumerate(targets))
    plate_id = Dict(s => i for (i, s) in enumerate(plates))
    well_id = Dict(s => i for (i, s) in enumerate(wells))
    # examples ordered by condition (target, drug, dose), then well
    examples = sort(examples; by = i -> (target_id[meta.cell_line[i]], drug_id[meta.drug[i]], dose_id[meta.dose[i]], well_id[meta.well[i]]))
    n_wells = length(wells)
    well_plate = zeros(Int, n_wells)
    well_drug = zeros(Int, n_wells)
    well_dose = zeros(Int, n_wells)
    well_src = [Int[] for _ in 1:n_wells]
    for i in examples
        w = well_id[meta.well[i]]
        codes = (plate_id[meta.plate[i]], drug_id[meta.drug[i]], dose_id[meta.dose[i]])
        well_plate[w] == 0 || (well_plate[w], well_drug[w], well_dose[w]) == codes ||
            error("well $(meta.well[i]) holds more than one drug, dose or plate")
        well_plate[w], well_drug[w], well_dose[w] = codes
        well_src[w] = ref_columns(i)
    end
    # conditions: runs of examples with the same (drug, dose, target); cond_ptr[c] = first example of condition c
    cond_drug = Int[]
    cond_dose = Int[]
    cond_target = Int[]
    cond_ptr = Int[]
    for (k, i) in enumerate(examples)
        c = (drug_id[meta.drug[i]], dose_id[meta.dose[i]], target_id[meta.cell_line[i]])
        if isempty(cond_drug) || c != (cond_drug[end], cond_dose[end], cond_target[end])
            push!(cond_drug, c[1])
            push!(cond_dose, c[2])
            push!(cond_target, c[3])
            push!(cond_ptr, k)
        end
    end
    push!(cond_ptr, length(examples) + 1)
    ex_well = [well_id[meta.well[i]] for i in examples]
    ex_cond = reduce(vcat, [fill(c, cond_ptr[c+1] - cond_ptr[c]) for c in eachindex(cond_drug)])
    # drug roles: test = ood drugs, dropped = drugs that share a cluster with a test drug, rest = train or validation
    drug_cluster = [cluster[d] for d in drugs]
    test = [d in ood for d in drugs]
    test_clusters = Set(drug_cluster[test])
    dropped = [!test[k] && drug_cluster[k] in test_clusters for k in eachindex(drugs)]
    rest = findall(.!test .& .!dropped)
    n_val = round(Int, val_frac * length(drugs))
    split = zeros(Int8, length(drugs), length(seeds))
    for (s, seed) in enumerate(seeds)
        split[test, s] .= 3
        filled = 0
        # whole clusters in seeded order go to validation until n_val drugs, the rest to train
        for c in shuffle(MersenneTwister(Int(seed)), sort(unique(drug_cluster[rest])))
            members = [k for k in rest if drug_cluster[k] == c]
            split[members, s] .= filled < n_val ? 2 : 1
            filled += length(members)
        end
        # every (target, plate) of a validation / test example needs training examples (the ID-only baseline is that pair's
        # training mean)
        role = split[well_drug[ex_well], s]
        pair = [(cond_target[ex_cond[k]], well_plate[ex_well[k]]) for k in eachindex(examples)]
        seen = Set(pair[role .== 1])
        missing_pairs = unique(p for (p, r) in zip(pair, role) if r > 1 && !(p in seen))
        isempty(missing_pairs) || error("seed $seed: $(length(missing_pairs)) (target, plate) pairs of validation / test examples \
                                         have no training example, e.g. $(targets[missing_pairs[1][1]]) on $(plates[missing_pairs[1][2]])")
    end
    return (
        ref = String(ref),
        source = String(source),
        doses = dose_list,
        drugs = drugs,
        drug_cluster = drug_cluster,
        targets = targets,
        plates = plates,
        wells = wells,
        well_plate = well_plate,
        well_drug = well_drug,
        well_dose = well_dose,
        well_src = well_src,
        ex_pb = examples,
        ex_well = ex_well,
        cond_drug = cond_drug,
        cond_dose = cond_dose,
        cond_target = cond_target,
        cond_ptr = cond_ptr,
        seeds = string.(collect(seeds)),
        split = split,
        dropped = drugs[dropped],
        drop_plates = String.(collect(drop_plates)),
        src_dose = [d => src_dose[d] for d in dose_list],
        n_pb = n_pb,
    )
end

# task from the index (scripts/prepare_lvl3.jl) and the pseudobulk file it was built on: labels = the out_panel rows of
# the example pseudobulks
function lvl3_task(path::AbstractString = default_lvl3_path(); data_path::AbstractString = default_data_path(),
                   out_panel::AbstractString = "hvg")
    isfile(path) || error("no lvl3 index $path: build it with scripts/prepare_lvl3.jl")
    index = load(path)
    meta, genes, panels, X = jldopen(data_path, "r") do f
        (f["meta"], f["genes"], f["panels"], f["X_panel/$out_panel"])
    end
    length(meta.well) == index["n_pb"] || error("lvl3 index $path was built on another pseudobulk table than $data_path")
    wells = index["wells"]
    targets = index["targets"]
    doses = index["doses"]
    drugs = index["drugs"]
    ex_well = index["ex_well"]
    ex_pb = index["ex_pb"]
    cond_ptr = index["cond_ptr"]
    ex_cond = reduce(vcat, [fill(c, cond_ptr[c+1] - cond_ptr[c]) for c in 1:length(cond_ptr)-1])
    well_src = index["well_src"]
    src_dose = Dict(index["src_dose"])
    # the reference columns of well w are its own well ("same") or the drug at the source dose ("other")
    matches_ref(w) = if index["source"] == "same"
        meta.well[only(well_src[w])] == wells[w]
    else
        all(meta.drug[c] == drugs[index["well_drug"][w]] && meta.dose[c] == src_dose[doses[index["well_dose"][w]]] for c in well_src[w])
    end
    (all(c -> all(==(index["ref"]), meta.cell_line[c]), well_src) && all(matches_ref, eachindex(wells))) ||
        error("lvl3 index: reference columns do not match $data_path")
    (meta.well[ex_pb] == wells[ex_well] && meta.cell_line[ex_pb] == targets[index["cond_target"][ex_cond]] &&
     meta.dose[ex_pb] == doses[index["cond_dose"][ex_cond]] && meta.drug[ex_pb] == drugs[index["cond_drug"][ex_cond]]) ||
        error("lvl3 index: example columns do not match $data_path")
    return Lvl3Task(
        splitext(basename(path))[1], index["ref"], index["source"], genes.symbol[panels[Symbol(out_panel)]],
        drugs, doses, targets, index["plates"], wells,
        index["well_plate"], index["well_drug"], index["well_dose"], well_src,
        X[:, ex_pb], ex_well, ex_cond, ex_pb,
        index["cond_drug"], index["cond_dose"], index["cond_target"], cond_ptr, index["seeds"], index["split"],
    )
end

n_examples(task::Lvl3Task) = length(task.ex_well)
n_conditions(task::Lvl3Task) = length(task.cond_drug)
cond_ex(task::Lvl3Task, c::Integer) = task.cond_ptr[c]:task.cond_ptr[c+1]-1
cond_exs(task::Lvl3Task, conds) = reduce(vcat, [collect(cond_ex(task, c)) for c in conds]; init = Int[])
ex_target(task::Lvl3Task, e) = task.cond_target[task.ex_cond[e]]
ex_plate(task::Lvl3Task, e) = task.well_plate[task.ex_well[e]]
# column of split s in task.split: s is a column index or a seed (0 = no such seed)
split_index(task::Lvl3Task, s) = s isa Integer && s <= length(task.seeds) ? s : something(findfirst(==(string(s)), task.seeds), 0)

# one train / validation partition: training examples, validation / test conditions, and the wells of each role (drugs
# never cross)
function lvl3_split(task::Lvl3Task, s)
    col = split_index(task, s)
    col in axes(task.split, 2) || error("split must be one of 1:$(size(task.split, 2)) or a seed of $(task.seeds), got $s")
    drug_role = task.split[:, col]
    cond_role = drug_role[task.cond_drug]
    well_role = drug_role[task.well_drug]
    return (
        train = findall(==(Int8(1)), cond_role[task.ex_cond]),
        val = findall(==(Int8(2)), cond_role),
        test = findall(==(Int8(3)), cond_role),
        wells = (train = findall(==(Int8(1)), well_role), val = findall(==(Int8(2)), well_role), test = findall(==(Int8(3)), well_role)),
    )
end

# pseudobulk units: one per well, the mean of its reference columns (replicate reference wells averaged, as LINCS averages
# replicates)
lvl3_unit_matrix(X::AbstractMatrix, cols::AbstractVector{<:AbstractVector{<:Integer}}) = reduce(hcat, [
    length(unit_cols) == 1 ? Float32.(X[:, only(unit_cols)]) : vec(mean(Float32.(X[:, unit_cols]); dims=2))
    for unit_cols in cols
])

# units = the reference profiles a model reads: pseudobulks or cells; the units of each well
function well_units(unit_well::AbstractVector{<:Integer}, n_wells::Integer)
    units = [Int[] for _ in 1:n_wells]
    for (u, w) in enumerate(unit_well)
        push!(units[w], u)
    end
    return units
end

# per-condition means of per-example columns V (columns = cond_exs(task, conds)) over the kept examples; has_kept =
# conditions with a kept example
function cond_means(task::Lvl3Task, conds, V::AbstractMatrix; keep = nothing)
    means = zeros(Float64, size(V, 1), length(conds))
    has_kept = falses(length(conds))
    col = 0   # column of V
    for (j, c) in enumerate(conds)
        n_kept = 0
        for e in cond_ex(task, c)
            col += 1
            (isnothing(keep) || keep[e]) || continue
            means[:, j] .+= view(V, :, col)
            n_kept += 1
        end
        if n_kept > 0
            means[:, j] ./= n_kept
            has_kept[j] = true
        end
    end
    return means, has_kept
end

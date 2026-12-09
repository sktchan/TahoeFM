# lvl3 data: reference line's treated profile (same well or the drug's well at another dose) + target / plate ids -> the target line's pseudobulk of a well; seen targets, unseen drugs

struct Lvl3Task
    name::String
    ref::String
    source::String                 # "same" (the well's own reference) or "other" (the drug's reference wells at another dose)
    genes::Vector{String}          # symbols of the output rows
    drugs::Vector{String}; doses::Vector{String}; targets::Vector{String}; plates::Vector{String}; wells::Vector{String}
    well_plate::Vector{Int}; well_drug::Vector{Int}; well_dose::Vector{Int}
    well_src::Vector{Vector{Int}}  # pseudobulk columns of the reference line that describe each well (averaged)
    Y::Matrix{Float32}             # output genes x examples: target pseudobulks (log1p CP10k), ordered by condition
    ex_well::Vector{Int}; ex_cond::Vector{Int}; ex_pb::Vector{Int}
    cond_drug::Vector{Int}; cond_dose::Vector{Int}; cond_target::Vector{Int}; cond_ptr::Vector{Int}
    seeds::Vector{String}
    split::Matrix{Int8}            # drugs x seeds: 1 train, 2 validation, 3 test, 0 dropped (clustered with a test drug)
end

const LVL3_DOSES = ["0.05 uM", "0.5 uM", "5.0 uM"]
# reference dose of each target dose for source = "other": one dose step down (0.05 uM: one step up), Ridge check Dec 8
const LVL3_SRC_DOSE = Dict("5.0 uM" => "0.5 uM", "0.5 uM" => "0.05 uM", "0.05 uM" => "0.5 uM")
# index file name; a dose subset is tagged, e.g. lvl3_CVCL_0459_other_5uM.jld2
lvl3_dose_tag(doses) = Set(doses) == Set(LVL3_DOSES) ? "" : "_" * join([replace(replace(d, ".0 uM" => "uM"), " uM" => "uM") for d in doses], "-")
default_lvl3_path(ref::AbstractString = "CVCL_0459", source::AbstractString = "same", doses = LVL3_DOSES) = joinpath(PKG_DIR, "data", "lvl3_$(ref)_$(source)$(lvl3_dose_tag(doses)).jld2")
# reference cells of a reference line and source (scripts/prepare_lvl3_cells.jl on the all-dose index; dose subsets read the same file)
default_lvl3_cells_path(ref::AbstractString = "CVCL_0459", source::AbstractString = "other") = joinpath(PKG_DIR, "data", "lvl3_cells_$(ref)_$(source).jld2")

# index of the task from the pseudobulk table. Wells: treated, at one of `doses`, off `drop_plates`, at their plate's dose (drops the Adagrasib control
# wells on other-dose plates), with a reference source; examples = every other line of them. Conditions = (target, drug, dose).
# test = ood drugs (all doses), dropped = other drugs in a structure cluster with one, validation = whole clusters in seeded order up to val_frac of the drugs
function lvl3_index(meta::NamedTuple, ood, cluster::AbstractDict; ref::AbstractString, source::AbstractString = "same", doses = LVL3_DOSES,
                    src_dose::AbstractDict = LVL3_SRC_DOSE, drop_plates = ["plate13"], seeds = 42:46, val_frac::Real = 0.15)
    source in ("same", "other") || error("lvl3 source must be same or other, got $source")
    N = length(meta.well); tr = [meta.drug[i] != "DMSO" && !(meta.plate[i] in drop_plates) for i in 1:N]
    pdose = Dict{String,String}()   # dose of each plate = the dose of most of its treated wells
    for p in unique(meta.plate[tr]); pdose[p] = mode(meta.dose[i] for i in 1:N if tr[i] && meta.plate[i] == p); end
    ok = [tr[i] && meta.dose[i] == pdose[meta.plate[i]] for i in 1:N]
    refcol = Dict(meta.well[i] => i for i in 1:N if ok[i] && meta.cell_line[i] == ref)
    refdd = Dict{Tuple{String,String},Vector{Int}}()   # reference columns of (drug, dose)
    for (w, i) in refcol; push!(get!(refdd, (meta.drug[i], meta.dose[i]), Int[]), i); end
    src(i) = source == "same" ? (haskey(refcol, meta.well[i]) ? [refcol[meta.well[i]]] : Int[]) : sort(get(refdd, (meta.drug[i], src_dose[meta.dose[i]]), Int[]))
    ex = [i for i in 1:N if ok[i] && meta.dose[i] in doses && meta.cell_line[i] != ref && !isempty(src(i))]
    isempty(ex) && error("no lvl3 examples for reference $ref, source $source")
    drugs = sort(unique(meta.drug[ex])); dl = [String(d) for d in doses if d in meta.dose[ex]]; targets = sort(unique(meta.cell_line[ex]))
    plates = sort(unique(meta.plate[ex]); by = p -> (length(p), p)); wells = sort(unique(meta.well[ex]))
    di = Dict(s => i for (i, s) in enumerate(drugs)); si = Dict(s => i for (i, s) in enumerate(dl)); ti = Dict(s => i for (i, s) in enumerate(targets))
    pi_ = Dict(s => i for (i, s) in enumerate(plates)); wi = Dict(s => i for (i, s) in enumerate(wells))
    ex = sort(ex; by = i -> (ti[meta.cell_line[i]], di[meta.drug[i]], si[meta.dose[i]], wi[meta.well[i]]))
    W = length(wells); well_plate = zeros(Int, W); well_drug = zeros(Int, W); well_dose = zeros(Int, W); well_src = [Int[] for _ in 1:W]
    for i in ex
        w = wi[meta.well[i]]; v = (pi_[meta.plate[i]], di[meta.drug[i]], si[meta.dose[i]])
        well_plate[w] == 0 || (well_plate[w], well_drug[w], well_dose[w]) == v || error("well $(meta.well[i]) holds more than one drug, dose or plate")
        well_plate[w], well_drug[w], well_dose[w] = v; well_src[w] = src(i)
    end
    cond_drug = Int[]; cond_dose = Int[]; cond_target = Int[]; cond_ptr = Int[]
    for (k, i) in enumerate(ex)
        c = (di[meta.drug[i]], si[meta.dose[i]], ti[meta.cell_line[i]])
        (isempty(cond_drug) || c != (cond_drug[end], cond_dose[end], cond_target[end])) && (push!(cond_drug, c[1]); push!(cond_dose, c[2]); push!(cond_target, c[3]); push!(cond_ptr, k))
    end
    push!(cond_ptr, length(ex) + 1)
    ex_well = [wi[meta.well[i]] for i in ex]; ex_cond = reduce(vcat, [fill(c, cond_ptr[c+1] - cond_ptr[c]) for c in eachindex(cond_drug)])
    cl = [cluster[d] for d in drugs]; test = [d in ood for d in drugs]; tcl = Set(cl[test])
    dropped = [!test[k] && cl[k] in tcl for k in eachindex(drugs)]
    rest = findall(.!test .& .!dropped); nval = round(Int, val_frac * length(drugs))
    split = zeros(Int8, length(drugs), length(seeds))
    for (s, seed) in enumerate(seeds)
        split[test, s] .= 3; filled = 0
        for c in shuffle(MersenneTwister(Int(seed)), sort(unique(cl[rest])))
            m = [k for k in rest if cl[k] == c]; split[m, s] .= filled < nval ? 2 : 1; filled += length(m)
        end
        # every (target, plate) of a validation / test example needs training examples (the ID-only baseline is that pair's training mean)
        role = split[well_drug[ex_well], s]; pair = [(cond_target[ex_cond[k]], well_plate[ex_well[k]]) for k in eachindex(ex)]
        seen = Set(pair[role .== 1]); miss = unique(p for (p, r) in zip(pair, role) if r > 1 && !(p in seen))
        isempty(miss) || error("seed $seed: $(length(miss)) (target, plate) pairs of validation / test examples have no training example, e.g. $(targets[miss[1][1]]) on $(plates[miss[1][2]])")
    end
    return (ref = String(ref), source = String(source), doses = dl, drugs = drugs, drug_cluster = cl, targets = targets, plates = plates, wells = wells,
            well_plate = well_plate, well_drug = well_drug, well_dose = well_dose, well_src = well_src, ex_pb = ex, ex_well = ex_well,
            cond_drug = cond_drug, cond_dose = cond_dose, cond_target = cond_target, cond_ptr = cond_ptr, seeds = string.(collect(seeds)), split = split,
            dropped = drugs[dropped], drop_plates = String.(collect(drop_plates)), src_dose = [d => src_dose[d] for d in dl], n_pb = N)
end

# task from the index (scripts/prepare_lvl3.jl) and the pseudobulk file it was built on: labels = the out_panel rows of the example pseudobulks
function lvl3_task(path::AbstractString = default_lvl3_path(); data_path::AbstractString = default_data_path(), out_panel::AbstractString = "hvg")
    isfile(path) || error("no lvl3 index $path: build it with scripts/prepare_lvl3.jl")
    ix = load(path)
    meta, genes, panels, X = jldopen(f -> (f["meta"], f["genes"], f["panels"], f["X_panel/$out_panel"]), data_path, "r")
    length(meta.well) == ix["n_pb"] || error("lvl3 index $path was built on another pseudobulk table than $data_path")
    wells = ix["wells"]; targets = ix["targets"]; doses = ix["doses"]; drugs = ix["drugs"]; ew = ix["ex_well"]; ep = ix["ex_pb"]; ptr = ix["cond_ptr"]
    ec = reduce(vcat, [fill(c, ptr[c+1] - ptr[c]) for c in 1:length(ptr)-1]); ws = ix["well_src"]; sd = Dict(ix["src_dose"])
    want(w) = ix["source"] == "same" ? meta.well[only(ws[w])] == wells[w] : all(meta.drug[c] == drugs[ix["well_drug"][w]] && meta.dose[c] == sd[doses[ix["well_dose"][w]]] for c in ws[w])
    (all(c -> all(==(ix["ref"]), meta.cell_line[c]), ws) && all(want, eachindex(wells))) || error("lvl3 index: reference columns do not match $data_path")
    (meta.well[ep] == wells[ew] && meta.cell_line[ep] == targets[ix["cond_target"][ec]] && meta.dose[ep] == doses[ix["cond_dose"][ec]] &&
     meta.drug[ep] == drugs[ix["cond_drug"][ec]]) || error("lvl3 index: example columns do not match $data_path")
    return Lvl3Task(splitext(basename(path))[1], ix["ref"], ix["source"], genes.symbol[panels[Symbol(out_panel)]], drugs, doses, targets, ix["plates"], wells,
                    ix["well_plate"], ix["well_drug"], ix["well_dose"], ws, X[:, ep], ew, ec, ep, ix["cond_drug"], ix["cond_dose"], ix["cond_target"], ptr, ix["seeds"], ix["split"])
end

n_examples(t::Lvl3Task) = length(t.ex_well)
n_conditions(t::Lvl3Task) = length(t.cond_drug)
cond_ex(t::Lvl3Task, c::Integer) = t.cond_ptr[c]:t.cond_ptr[c+1]-1
cond_exs(t::Lvl3Task, conds) = reduce(vcat, [collect(cond_ex(t, c)) for c in conds]; init = Int[])
ex_target(t::Lvl3Task, e) = t.cond_target[t.ex_cond[e]]
ex_plate(t::Lvl3Task, e) = t.well_plate[t.ex_well[e]]
split_index(t::Lvl3Task, s) = s isa Integer && s <= length(t.seeds) ? s : something(findfirst(==(string(s)), t.seeds), 0)

# one train / validation partition: training examples, validation / test conditions, and the wells of each role (drugs never cross)
function lvl3_split(t::Lvl3Task, s)
    k = split_index(t, s); k in axes(t.split, 2) || error("split must be one of 1:$(size(t.split, 2)) or a seed of $(t.seeds), got $s")
    lab = t.split[:, k]; cl = lab[t.cond_drug]; wl = lab[t.well_drug]
    return (train = findall(==(Int8(1)), cl[t.ex_cond]), val = findall(==(Int8(2)), cl), test = findall(==(Int8(3)), cl),
            wells = (train = findall(==(Int8(1)), wl), val = findall(==(Int8(2)), wl), test = findall(==(Int8(3)), wl)))
end

# pseudobulk units: one per well, the mean of its reference columns (replicate reference wells averaged, as LINCS averages replicates)
lvl3_unit_matrix(X::AbstractMatrix, cols::AbstractVector{<:AbstractVector{<:Integer}}) =
    reduce(hcat, [length(c) == 1 ? Float32.(X[:, only(c)]) : vec(mean(Float32.(X[:, c]); dims=2)) for c in cols])

# units = the reference profiles a model reads: pseudobulks or cells; the units of each well
well_units(unit_well::AbstractVector{<:Integer}, W::Integer) = (v = [Int[] for _ in 1:W]; for (u, w) in enumerate(unit_well); push!(v[w], u); end; v)

# per-condition means of per-example columns V (columns = cond_exs(t, conds)) over the kept examples; ok = conditions with a kept example
function cond_means(t::Lvl3Task, conds, V::AbstractMatrix; keep = nothing)
    out = zeros(Float64, size(V, 1), length(conds)); ok = falses(length(conds)); k = 0
    for (j, c) in enumerate(conds)
        n = 0
        for e in cond_ex(t, c)
            k += 1; (isnothing(keep) || keep[e]) || continue
            out[:, j] .+= view(V, :, k); n += 1
        end
        n > 0 && (out[:, j] ./= n; ok[j] = true)
    end
    return out, ok
end

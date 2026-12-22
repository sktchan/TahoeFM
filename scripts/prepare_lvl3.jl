# builds the lvl3 index data/lvl3_<ref>_<source>.jld2 from the pseudobulk file: wells, examples, conditions, structure clusters, 5 train / validation partitions
using Pkg; Pkg.activate(joinpath(dirname(@__DIR__), "env", Sys.ARCH == :aarch64 ? "aarch64" : "x86_64"); io=devnull)
using TahoeFM, JLD2, Printf, Statistics
const M = TahoeFM

# key=value arguments
args = Dict{String,String}(String.(split(a, "="; limit=2)) for a in ARGS)
ref = get(args, "ref", "CVCL_0459")
source = get(args, "source", "same")
doses = haskey(args, "doses") ? String.(strip.(split(args["doses"], ","))) : M.LVL3_DOSES
# reference dose per target dose for source = other, e.g. "src_dose=5.0 uM:0.05 uM,0.5 uM:0.05 uM" (default LVL3_SRC_DOSE: one step down)
src_dose = if haskey(args, "src_dose")
    Dict(String.(strip.(split(p, ":"))) |> v -> v[1] => v[2] for p in split(args["src_dose"], ","))
else
    M.LVL3_SRC_DOSE
end
pb_path = get(args, "data_path", M.default_data_path())
raw_dir = get(args, "raw_dir", M.RAW_DIR)
out_path = get(args, "out", M.default_lvl3_path(ref, source, doses))
# a python with rdkit (the lvl3_testing/lincs environment)
python = get(args, "python", joinpath(dirname(M.PKG_DIR), "lvl3_testing", "lincs", ".venv", "bin", "python"))

meta, splits, ood_drugs = jldopen(f -> (f["meta"], f["split"], f["ood_drugs"]), pb_path, "r")
drugs = sort(unique(meta.drug[meta.drug .!= "DMSO"]))

# canonical SMILES of the drug table (names stripped, as prepare_data.jl matches them)
drug_table = M.parquet().read_table(joinpath(raw_dir, "metadata", "drug_metadata.parquet"),
                                    columns=["drug", "canonical_smiles"]).to_pydict()
smiles = Dict(strip(String(d)) => (s isa AbstractString ? String(s) : "")
              for (d, s) in zip(drug_table["drug"], drug_table["canonical_smiles"]))
# structure cluster of each drug (1-based), from scripts/lvl3_clusters.py
tmp_dir = mktempdir()
drugs_tsv = joinpath(tmp_dir, "drugs.tsv")
clusters_tsv = joinpath(tmp_dir, "clusters.tsv")
open(drugs_tsv, "w") do io
    foreach(d -> println(io, d, '\t', get(smiles, strip(d), "")), drugs)
end
run(`$python $(joinpath(M.PKG_DIR, "scripts", "lvl3_clusters.py")) $drugs_tsv $clusters_tsv`)
cluster = Dict(String(a) => parse(Int, b) + 1 for (a, b) in (split(line, '\t') for line in readlines(clusters_tsv)))

index = M.lvl3_index(meta, Set(ood_drugs), cluster; ref, source, doses, src_dose)
# every test example is on the ood side of the split, so no test well was pretrained on
issubset(index.ex_pb[index.split[index.well_drug[index.ex_well], 1] .== 3], splits.ood) ||
    error("a lvl3 test example is outside split.ood")
jldsave(out_path; index..., drug_smiles = [get(smiles, strip(d), "") for d in index.drugs], source_path = pb_path, git = M.git_hash())

# number of drugs with the given role (1 train, 2 validation, 3 test) in split column split_idx
role_count(split_idx, role_code) = count(==(Int8(role_code)), index.split[:, split_idx])
example_roles = index.split[index.well_drug[index.ex_well], :]
well_roles = index.split[index.well_drug, :]
@printf("lvl3 %s, reference %s | %d wells on %d plates (dropped %s), %d drugs in %d clusters, %d targets, %d examples, %d conditions\n",
        ref, source, length(index.wells), length(index.plates), join(index.drop_plates, ","), length(index.drugs),
        length(unique(index.drug_cluster)), length(index.targets), length(index.ex_pb), length(index.cond_drug))
if source == "other"
    println("reference dose of each target dose: ", join(["$a <- $b" for (a, b) in index.src_dose], ", "))
end
@printf("test %d drugs, %d wells, %d examples | dropped (clustered with a test drug) %d: %s\n",
        role_count(1, 3), count(==(3), well_roles[:, 1]), count(==(3), example_roles[:, 1]),
        length(index.dropped), join(index.dropped, ", "))
for (s, seed) in enumerate(index.seeds)
    @printf("  split %d (seed %s): train %d drugs %d wells %d examples | val %d drugs %d wells %d examples\n",
            s, seed, role_count(s, 1), count(==(1), well_roles[:, s]), count(==(1), example_roles[:, s]),
            role_count(s, 2), count(==(2), well_roles[:, s]), count(==(2), example_roles[:, s]))
end
for (k, d) in enumerate(index.doses)
    # test conditions of each target at this dose
    test_conds = [count(c -> index.cond_target[c] == g && index.cond_dose[c] == k && index.split[index.cond_drug[c], 1] == 3,
                        eachindex(index.cond_drug))
                  for g in eachindex(index.targets)]
    @printf("  %-8s wells %d | test conditions per target: min %d median %d max %d\n",
            d, count(==(k), index.well_dose), minimum(test_conds), median(test_conds), maximum(test_conds))
end
println(out_path)

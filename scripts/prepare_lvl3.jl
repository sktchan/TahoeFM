# builds the lvl3 index data/lvl3_<ref>_<source>.jld2 from the pseudobulk file: wells, examples, conditions, structure clusters, 5 train / validation partitions
using Pkg; Pkg.activate(joinpath(dirname(@__DIR__), "env", Sys.ARCH == :aarch64 ? "aarch64" : "x86_64"); io=devnull)
using TahoeFM, JLD2, Printf, Statistics
const M = TahoeFM

args = Dict{String,String}(String.(split(a, "="; limit=2)) for a in ARGS)
ref = get(args, "ref", "CVCL_0459"); source = get(args, "source", "same")
doses = haskey(args, "doses") ? String.(strip.(split(args["doses"], ","))) : M.LVL3_DOSES
# reference dose per target dose for source = other, e.g. "src_dose=5.0 uM:0.05 uM,0.5 uM:0.05 uM" (default LVL3_SRC_DOSE: one step down)
src_dose = haskey(args, "src_dose") ? Dict(String.(strip.(split(p, ":"))) |> v -> v[1] => v[2] for p in split(args["src_dose"], ",")) : M.LVL3_SRC_DOSE
pb = get(args, "data_path", M.default_data_path()); raw_dir = get(args, "raw_dir", M.RAW_DIR)
out = get(args, "out", M.default_lvl3_path(ref, source, doses))
# a python with rdkit (the lvl3_testing/lincs environment)
python = get(args, "python", joinpath(dirname(M.PKG_DIR), "lvl3_testing", "lincs", ".venv", "bin", "python"))

meta, sp, ood = jldopen(f -> (f["meta"], f["split"], f["ood_drugs"]), pb, "r")
drugs = sort(unique(meta.drug[meta.drug .!= "DMSO"]))

# canonical SMILES of the drug table (names stripped, as prepare_data.jl matches them)
t = M.parquet().read_table(joinpath(raw_dir, "metadata", "drug_metadata.parquet"), columns=["drug", "canonical_smiles"]).to_pydict()
smiles = Dict(strip(String(d)) => (s isa AbstractString ? String(s) : "") for (d, s) in zip(t["drug"], t["canonical_smiles"]))
tmp = mktempdir(); fin = joinpath(tmp, "drugs.tsv"); fout = joinpath(tmp, "clusters.tsv")
open(io -> foreach(d -> println(io, d, '\t', get(smiles, strip(d), "")), drugs), fin, "w")
run(`$python $(joinpath(M.PKG_DIR, "scripts", "lvl3_clusters.py")) $fin $fout`)
cluster = Dict(String(a) => parse(Int, b) + 1 for (a, b) in (split(l, '\t') for l in readlines(fout)))

ix = M.lvl3_index(meta, Set(ood), cluster; ref, source, doses, src_dose)
# every test example is on the ood side of the split, so no test well was pretrained on
issubset(ix.ex_pb[ix.split[ix.well_drug[ix.ex_well], 1] .== 3], sp.ood) || error("a lvl3 test example is outside split.ood")
jldsave(out; ix..., drug_smiles = [get(smiles, strip(d), "") for d in ix.drugs], source_path = pb, git = M.git_hash())

role(s, k) = count(==(Int8(k)), ix.split[:, s])
exr = ix.split[ix.well_drug[ix.ex_well], :]; wr = ix.split[ix.well_drug, :]
@printf("lvl3 %s, reference %s | %d wells on %d plates (dropped %s), %d drugs in %d clusters, %d targets, %d examples, %d conditions\n", ref, source, length(ix.wells),
        length(ix.plates), join(ix.drop_plates, ","), length(ix.drugs), length(unique(ix.drug_cluster)), length(ix.targets), length(ix.ex_pb), length(ix.cond_drug))
source == "other" && println("reference dose of each target dose: ", join(["$a <- $b" for (a, b) in ix.src_dose], ", "))
@printf("test %d drugs, %d wells, %d examples | dropped (clustered with a test drug) %d: %s\n", role(1, 3), count(==(3), wr[:, 1]), count(==(3), exr[:, 1]),
        length(ix.dropped), join(ix.dropped, ", "))
for (s, seed) in enumerate(ix.seeds)
    @printf("  split %d (seed %s): train %d drugs %d wells %d examples | val %d drugs %d wells %d examples\n", s, seed, role(s, 1), count(==(1), wr[:, s]),
            count(==(1), exr[:, s]), role(s, 2), count(==(2), wr[:, s]), count(==(2), exr[:, s]))
end
for (k, d) in enumerate(ix.doses)
    tc = [count(c -> ix.cond_target[c] == g && ix.cond_dose[c] == k && ix.split[ix.cond_drug[c], 1] == 3, eachindex(ix.cond_drug)) for g in eachindex(ix.targets)]
    @printf("  %-8s wells %d | test conditions per target: min %d median %d max %d\n", d, count(==(k), ix.well_dose), minimum(tc), median(tc), maximum(tc))
end
println(out)

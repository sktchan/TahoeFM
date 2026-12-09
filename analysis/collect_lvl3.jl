# lvl3 table: mean ± sd over splits of the 5 uM headline (plate-adjusted r, share of ceiling, RMSE), raw 5 uM r and drug part, for network runs and the closed-form floors
using Statistics, Printf

const TAHOE = dirname(@__DIR__)
rdir = length(ARGS) >= 1 ? abspath(ARGS[1]) : joinpath(TAHOE, "results")
out = length(ARGS) >= 2 ? ARGS[2] : joinpath(rdir, "lvl3_table.tsv")

function read_tsv(path)
    isfile(path) || return Dict{String,String}[]
    lines = filter(!isempty, readlines(path)); isempty(lines) && return Dict{String,String}[]
    head = split(lines[1], '\t')
    return [Dict(String(h) => String(v) for (h, v) in zip(head, f)) for f in split.(lines[2:end], '\t') if f != head && length(f) == length(head)]
end
num(s) = something(tryparse(Float64, s), NaN)
pm(v) = (v = filter(!isnan, v); isempty(v) ? "NaN" : length(v) > 1 ? @sprintf("%.3f ± %.3f", mean(v), std(v)) : @sprintf("%.3f", mean(v)))
rows = [["task", "dataset", "model", "n", "plate_r", "share", "rmse", "raw5", "drug5"]]

# network runs (best-validation-loss checkpoint): the latest row per (dataset, task, name, seed, split)
for ds in ("", "sc")
    latest = Dict{NTuple{5,String},Dict{String,String}}()
    for r in read_tsv(joinpath(rdir, ds, "finetune_lvl3.tsv")); latest[(r["dataset"], r["task"], r["name"], r["seed"], r["split"])] = r; end
    groups = Dict{NTuple{3,String},Vector{Dict{String,String}}}()
    for ((d, t, n, _, _), r) in latest; push!(get!(groups, (t, d, n), Dict{String,String}[]), r); end
    for (k, rs) in sort(collect(groups); by = first)
        push!(rows, [k..., string(length(rs)), (pm([num(r[c]) for r in rs]) for c in ("best_plate_r", "best_share", "best_rmse", "best_raw5", "best_drug5"))...])
    end
end

# floors: per split, mean over 5 uM targets (share = mean r / mean ceiling over targets with a ceiling), then mean ± sd over splits
for task in (isdir(joinpath(rdir, "lvl3")) ? sort(readdir(joinpath(rdir, "lvl3"))) : String[]), f in ("baselines.tsv", "baselines_cells.tsv")
    bs = filter(r -> get(r, "dose", "") == "5.0 uM" && haskey(r, "median_r_plate"), read_tsv(joinpath(rdir, "lvl3", task, f))); isempty(bs) && continue   # older files: no headline
    for m in unique(r["model"] for r in bs)
        per = Dict(s => [r for r in bs if r["model"] == m && r["split"] == s] for s in unique(r["split"] for r in bs))
        stat(g) = [g(rs) for rs in values(per)]
        pr = stat(rs -> mean(filter(!isnan, num.(getindex.(rs, "median_r_plate")))))
        sh = stat(rs -> (c = [r for r in rs if !isnan(num(r["ceiling_plate"])) && !isnan(num(r["median_r_plate"]))]; mean(num.(getindex.(c, "median_r_plate"))) / mean(num.(getindex.(c, "ceiling_plate")))))
        push!(rows, [task, f == "baselines.tsv" ? "pb" : "sc", m, string(length(per)), pm(pr), pm(sh), pm(stat(rs -> mean(sqrt.(num.(getindex.(rs, "mse")))))),
                     pm(stat(rs -> mean(num.(getindex.(rs, "median_r"))))), pm(stat(rs -> (v = filter(!isnan, num.(getindex.(rs, "median_r_drug"))); isempty(v) ? NaN : mean(v))))])
    end
end
open(io -> foreach(r -> println(io, join(r, '\t')), rows), out, "w")
foreach(r -> println(join(rpad.(r, [27, 8, 20, 3, 16, 14, 16, 16, 16]))), rows)
println(out)

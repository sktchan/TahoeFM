# lvl3 table: mean ± sd over splits of the 5 uM headline (plate-adjusted r, share of ceiling, RMSE), raw 5 uM r and drug part, for network runs and the closed-form floors
using Statistics, Printf

const TAHOE = dirname(@__DIR__)
results_dir = length(ARGS) >= 1 ? abspath(ARGS[1]) : joinpath(TAHOE, "results")
out_path = length(ARGS) >= 2 ? ARGS[2] : joinpath(results_dir, "lvl3_table.tsv")

# tsv -> vector of Dict(column => string), without repeated headers and malformed rows
function read_tsv(path)
    isfile(path) || return Dict{String,String}[]
    lines = filter(!isempty, readlines(path))
    isempty(lines) && return Dict{String,String}[]
    header = split(lines[1], '\t')
    return [Dict(String(h) => String(v) for (h, v) in zip(header, fields))
            for fields in split.(lines[2:end], '\t') if fields != header && length(fields) == length(header)]
end
num(s) = something(tryparse(Float64, s), NaN)
# mean ± sd of the non-NaN values
function mean_sd(v)
    v = filter(!isnan, v)
    if isempty(v)
        return "NaN"
    elseif length(v) > 1
        return @sprintf("%.3f ± %.3f", mean(v), std(v))
    else
        return @sprintf("%.3f", mean(v))
    end
end
rows = [["task", "dataset", "model", "n", "plate_r", "share", "rmse", "raw5", "drug5"]]

# network runs (best-validation-loss checkpoint): the latest row per (dataset, task, name, seed, split)
for subdir in ("", "sc")
    latest = Dict{NTuple{5,String},Dict{String,String}}()
    for r in read_tsv(joinpath(results_dir, subdir, "finetune_lvl3.tsv"))
        latest[(r["dataset"], r["task"], r["name"], r["seed"], r["split"])] = r
    end
    # (task, dataset, name) -> its rows over seeds and splits
    groups = Dict{NTuple{3,String},Vector{Dict{String,String}}}()
    for ((dataset, task_name, run_name, _, _), r) in latest
        push!(get!(groups, (task_name, dataset, run_name), Dict{String,String}[]), r)
    end
    for (key, group_rows) in sort(collect(groups); by = first)
        push!(rows, [key..., string(length(group_rows)),
                     (mean_sd([num(r[c]) for r in group_rows]) for c in ("best_plate_r", "best_share", "best_rmse", "best_raw5", "best_drug5"))...])
    end
end

# closed-form floors: per split, mean over 5 uM targets (share = mean r / mean ceiling over targets with a ceiling),
# then mean ± sd over splits
for task in (isdir(joinpath(results_dir, "lvl3")) ? sort(readdir(joinpath(results_dir, "lvl3"))) : String[]),
        file in ("baselines.tsv", "baselines_cells.tsv")
    headline_rows = filter(r -> get(r, "dose", "") == "5.0 uM" && haskey(r, "median_r_plate"),
                           read_tsv(joinpath(results_dir, "lvl3", task, file)))
    isempty(headline_rows) && continue   # older files: no headline
    for model in unique(r["model"] for r in headline_rows)
        per_split = Dict(split_id => [r for r in headline_rows if r["model"] == model && r["split"] == split_id]
                         for split_id in unique(r["split"] for r in headline_rows))
        # metric(rows of one split) for every split
        over_splits(metric) = [metric(group_rows) for group_rows in values(per_split)]
        plate_r = over_splits(split_rows -> mean(filter(!isnan, num.(getindex.(split_rows, "median_r_plate")))))
        share = over_splits() do split_rows
            # c = the rows with a ceiling
            c = [r for r in split_rows if !isnan(num(r["ceiling_plate"])) && !isnan(num(r["median_r_plate"]))]
            mean(num.(getindex.(c, "median_r_plate"))) / mean(num.(getindex.(c, "ceiling_plate")))
        end
        push!(rows, [task, file == "baselines.tsv" ? "pb" : "sc", model, string(length(per_split)),
                     mean_sd(plate_r),
                     mean_sd(share),
                     mean_sd(over_splits(split_rows -> mean(sqrt.(num.(getindex.(split_rows, "mse")))))),
                     mean_sd(over_splits(split_rows -> mean(num.(getindex.(split_rows, "median_r"))))),
                     mean_sd(over_splits(split_rows -> begin
                         drug_r = filter(!isnan, num.(getindex.(split_rows, "median_r_drug")))
                         isempty(drug_r) ? NaN : mean(drug_r)
                     end))])
    end
end
open(out_path, "w") do io
    foreach(r -> println(io, join(r, '\t')), rows)
end
# fixed-width columns on stdout
foreach(r -> println(join(rpad.(r, [27, 8, 20, 3, 16, 14, 16, 16, 16]))), rows)
println(out_path)

# lvl3 closed-form baselines for every split: ids, copy the reference, ridge / linear on each reference input (dual form), ridge on all lines' mean (hvg) -> results/lvl3/<index>/<lvl3_out>
using Pkg; Pkg.activate(joinpath(dirname(@__DIR__), "env", Sys.ARCH == :aarch64 ? "aarch64" : "x86_64"); io=devnull)
using TahoeFM, Statistics, Printf, JLD2, LinearAlgebra
const M = TahoeFM

cfg = M.cli_config(ARGS)
task = M.lvl3_load(cfg)
inputs = String.(strip.(split(get(cfg, "lvl3_inputs", "topk,topk_rank,hvg,all"), ",")))
all_lines = get(cfg, "lvl3_all_lines", true)
meta, X_panel = jldopen(f -> (f["meta"], f["X_panel/$(get(cfg, "lvl3_out_panel", "hvg"))"]), cfg["data_path"], "r")
# well-by-well linear kernel of each reference input
kernels = Dict(
    input => begin
        well_feats = M.lvl3_well_features(task, input; data_path = cfg["data_path"])
        well_feats' * well_feats
    end
    for input in inputs)
F_all_lines = all_lines ? M.lvl3_all_lines_features(task, X_panel, meta) : nothing
ceiling = M.lvl3_ceiling(task)
out_dir = joinpath(cfg["results_dir"], "lvl3", task.name)
mkpath(out_dir)
rows = Any[["split", "model", "input", "target", "dose", "n_test", "median_r", "median_r_drug", "mse", "median_r_plate", "ceiling_plate", "alpha"]]
# (model, column) -> one value per split
split_scores = Dict{Tuple{String,String},Vector{Float64}}()
record!(key, v) = push!(get!(split_scores, key, Float64[]), v)
model_names = String[]
for split_idx in eachindex(task.seeds)
    # model name -> (prediction, input, alpha)
    preds = Dict{String,Tuple{Matrix{Float64},String,Float64}}()
    base = nothing
    test_conds = nothing
    for input in inputs
        kernel_fit = M.lvl3_kernel_baselines(task, split_idx, kernels[input])
        base = kernel_fit.base
        test_conds = kernel_fit.test
        preds["ridge_$input"] = (kernel_fit.pred["ridge"], input, kernel_fit.alpha)
        preds["linear_$input"] = (kernel_fit.pred["linear"], input, 0.0)
    end
    test_exs = M.cond_exs(task, test_conds)
    preds["ids"] = (base, "-", NaN)
    preds["copy_ref"] = (M.lvl3_copy_ref(task, split_idx, X_panel, meta.plate, base, test_exs), "hvg", NaN)
    if all_lines
        all_lines_fit = M.lvl3_linear_baselines(task, split_idx, F_all_lines, nothing)
        preds["ridge_all_lines"] = (all_lines_fit.pred["ridge"], "hvg", all_lines_fit.alpha)
    end
    if split_idx == 1
        append!(model_names, ["ids", "copy_ref", ["ridge_$input" for input in inputs]..., ["linear_$input" for input in inputs]...,
                              (all_lines ? ["ridge_all_lines"] : [])...])
    end
    for name in model_names
        pred, pred_input, alpha = preds[name]
        scores = M.score_lvl3(task, test_conds, pred; base)
        plate_scores = M.score_lvl3_plate(task, test_conds, pred; ceiling = ceiling)
        plate_r = Dict(entry["target"] => entry["median_r_plate"] for entry in plate_scores)
        for entry in scores
            # the headline (plate-adjusted r and its ceiling) is scored at 5 uM only
            is_headline = entry["dose"] == "5.0 uM"
            push!(rows, Any[task.seeds[split_idx], name, pred_input, entry["target"], entry["dose"], entry["n"], entry["median_r"],
                            name == "ids" ? NaN : entry["median_r_drug"], entry["mse"],
                            is_headline ? get(plate_r, entry["target"], NaN) : NaN,
                            is_headline ? get(ceiling, entry["target"], NaN) : NaN, alpha])
        end
        record!((name, "plate_r"), M.score_summary(plate_scores, "median_r_plate"))
        record!((name, "share"), M.plate_share(plate_scores))
        record!((name, "all"), M.score_summary(scores))
        record!((name, "rmse"), mean(sqrt(entry["mse"]) for entry in scores if entry["dose"] == "5.0 uM"))
        record!((name, "drug"), M.score_summary(filter(entry -> entry["dose"] == "5.0 uM", scores), "median_r_drug"))
        for dose in task.doses
            record!((name, dose), M.score_summary(scores; dose = dose))
        end
    end
    @printf("split %s | 5 uM plate-adjusted r: %s\n", task.seeds[split_idx],
            join(["$n $(round(split_scores[(n, "plate_r")][end]; digits=3))" for n in model_names if startswith(n, "ridge") || n == "ids"], ", "))
    flush(stdout)
end
mean_sd(v) = @sprintf("%.3f ± %.3f", mean(v), std(v))
@printf("%s | ceiling at 5 uM: %d targets, mean %.3f\n", task.name, length(ceiling), isempty(ceiling) ? NaN : mean(values(ceiling)))
println("mean ± sd over splits | headline at 5 uM: plate-adjusted per-gene Pearson, share of the ceiling, RMSE | \
         raw per-gene Pearson by dose | drug part at 5 uM:")
for name in model_names
    @printf("  %-17s plate r %s share %.2f rmse %.4f | raw %s | drug part %s\n",
            name, mean_sd(split_scores[(name, "plate_r")]), mean(split_scores[(name, "share")]), mean(split_scores[(name, "rmse")]),
            join(["$dose $(mean_sd(split_scores[(name, dose)]))" for dose in task.doses], " | "),
            name == "ids" ? "-" : mean_sd(split_scores[(name, "drug")]))
end
out_path = joinpath(out_dir, get(cfg, "lvl3_out", "baselines.tsv"))
open(out_path, "w") do io
    foreach(r -> println(io, join(r, '\t')), rows)
end
println(out_path)

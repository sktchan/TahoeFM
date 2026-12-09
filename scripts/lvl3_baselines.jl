# lvl3 closed-form baselines for every split: ids, copy the reference, ridge / linear on each reference input (dual form), ridge on all lines' mean (hvg) -> results/lvl3/<index>/<lvl3_out>
using Pkg; Pkg.activate(joinpath(dirname(@__DIR__), "env", Sys.ARCH == :aarch64 ? "aarch64" : "x86_64"); io=devnull)
using TahoeFM, Statistics, Printf, JLD2, LinearAlgebra
const M = TahoeFM

cfg = M.cli_config(ARGS)
t = M.lvl3_load(cfg)
inputs = String.(strip.(split(get(cfg, "lvl3_inputs", "topk,topk_rank,hvg,all"), ",")))
all_lines = get(cfg, "lvl3_all_lines", true)
meta, Xh = jldopen(f -> (f["meta"], f["X_panel/$(get(cfg, "lvl3_out_panel", "hvg"))"]), cfg["data_path"], "r")
Kw = Dict(k => (R = M.lvl3_well_features(t, k; data_path = cfg["data_path"]); R' * R) for k in inputs)
Fall = all_lines ? M.lvl3_all_lines_features(t, Xh, meta) : nothing
ceil = M.lvl3_ceiling(t)
out = joinpath(cfg["results_dir"], "lvl3", t.name); mkpath(out)
rows = Any[["split", "model", "input", "target", "dose", "n_test", "median_r", "median_r_drug", "mse", "median_r_plate", "ceiling_plate", "alpha"]]
S = Dict{Tuple{String,String},Vector{Float64}}()   # (model, column) -> one value per split
put!(k, v) = push!(get!(S, k, Float64[]), v)
names = String[]
for s in eachindex(t.seeds)
    P = Dict{String,Tuple{Matrix{Float64},String,Float64}}()   # name -> (prediction, input, alpha)
    base = nothing; test = nothing
    for k in inputs
        b = M.lvl3_kernel_baselines(t, s, Kw[k]); base = b.base; test = b.test
        P["ridge_$k"] = (b.pred["ridge"], k, b.alpha); P["linear_$k"] = (b.pred["linear"], k, 0.0)
    end
    exs = M.cond_exs(t, test)
    P["ids"] = (base, "-", NaN); P["copy_ref"] = (M.lvl3_copy_ref(t, s, Xh, meta.plate, base, exs), "hvg", NaN)
    if all_lines
        ba = M.lvl3_linear_baselines(t, s, Fall, nothing); P["ridge_all_lines"] = (ba.pred["ridge"], "hvg", ba.alpha)
    end
    s == 1 && append!(names, ["ids", "copy_ref", ["ridge_$k" for k in inputs]..., ["linear_$k" for k in inputs]..., (all_lines ? ["ridge_all_lines"] : [])...])
    for name in names
        Pn, inp, a = P[name]
        sc = M.score_lvl3(t, test, Pn; base); sp = M.score_lvl3_plate(t, test, Pn; ceiling = ceil)
        pr = Dict(x["target"] => x["median_r_plate"] for x in sp)
        for x in sc
            h = x["dose"] == "5.0 uM"
            push!(rows, Any[t.seeds[s], name, inp, x["target"], x["dose"], x["n"], x["median_r"], name == "ids" ? NaN : x["median_r_drug"], x["mse"],
                            h ? get(pr, x["target"], NaN) : NaN, h ? get(ceil, x["target"], NaN) : NaN, a])
        end
        put!((name, "plate_r"), M.score_summary(sp, "median_r_plate")); put!((name, "share"), M.plate_share(sp))
        put!((name, "all"), M.score_summary(sc)); put!((name, "rmse"), mean(sqrt(x["mse"]) for x in sc if x["dose"] == "5.0 uM"))
        put!((name, "drug"), M.score_summary(filter(x -> x["dose"] == "5.0 uM", sc), "median_r_drug"))
        for dz in t.doses; put!((name, dz), M.score_summary(sc; dose = dz)); end
    end
    @printf("split %s | 5 uM plate-adjusted r: %s\n", t.seeds[s], join(["$n $(round(S[(n, "plate_r")][end]; digits=3))" for n in names if startswith(n, "ridge") || n == "ids"], ", "))
    flush(stdout)
end
fm(v) = @sprintf("%.3f ± %.3f", mean(v), std(v))
@printf("%s | ceiling at 5 uM: %d targets, mean %.3f\n", t.name, length(ceil), isempty(ceil) ? NaN : mean(values(ceil)))
println("mean ± sd over splits | headline at 5 uM: plate-adjusted per-gene Pearson, share of the ceiling, RMSE | raw per-gene Pearson by dose | drug part at 5 uM:")
for name in names
    @printf("  %-17s plate r %s share %.2f rmse %.4f | raw %s | drug part %s\n", name, fm(S[(name, "plate_r")]), mean(S[(name, "share")]), mean(S[(name, "rmse")]),
            join(["$dz $(fm(S[(name, dz)]))" for dz in t.doses], " | "), name == "ids" ? "-" : fm(S[(name, "drug")]))
end
fout = joinpath(out, get(cfg, "lvl3_out", "baselines.tsv"))
open(io -> foreach(r -> println(io, join(r, '\t')), rows), fout, "w")
println(fout)

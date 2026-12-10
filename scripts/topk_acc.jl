# top-1 / 5 / 10 test accuracy (best-val checkpoint) of every lvl2 final in results/finetune.tsv, from the saved top-10 predictions
using JLD2, DelimitedFiles, Statistics, Printf

const L = normpath(joinpath(@__DIR__, ".."))
min_steps = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 200000

tab, hdr = readdlm(joinpath(L, "results/finetune.tsv"), '\t', Any; header = true)
col(n) = findfirst(==(n), vec(hdr))
ci = (name = col("name"), level = col("level"), seed = col("seed"), steps = col("steps"), best = col("best_test"), dir = col("dir"))

rows = []
for r in eachrow(tab)
    (string(r[ci.level]) == "lvl2" && r[ci.steps] isa Number && r[ci.steps] >= min_steps) || continue
    f = joinpath(string(r[ci.dir]), "predstrues.jld2")
    isfile(f) || (println("missing $f"); continue)
    t10, y = jldopen(g -> (haskey(g, "top10_best") ? g["top10_best"] : nothing, g["trues"]), f)
    t10 === nothing && (println("no top10 in $f"); continue)
    acc(k) = mean(any(view(t10, 1:k, i) .== y[i]) for i in eachindex(y))
    push!(rows, (string(r[ci.name]), r[ci.seed], r[ci.steps], acc(1), acc(5), acc(10), r[ci.best], string(r[ci.dir])))
end

open(joinpath(L, "results/topk_acc.tsv"), "w") do io
    println(io, join(["name", "seed", "steps", "top1", "top5", "top10", "best_test", "dir"], '\t'))
    for r in rows; println(io, join(r, '\t')); end
end

println(rpad("name", 40), " n   top1   top5   top10  (best_test)")
for n in sort(unique(first.(rows)))
    s = filter(r -> r[1] == n, rows)
    @printf("%-40s %-3d %.3f  %.3f  %.3f  (%.3f)\n", n, length(s), mean(r[4] for r in s), mean(r[5] for r in s), mean(r[6] for r in s), mean(r[7] for r in s))
end

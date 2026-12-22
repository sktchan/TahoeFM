# top-1 / 5 / 10 test accuracy (best-val checkpoint) of every lvl2 final in results/finetune.tsv, from the saved top-10 predictions
using JLD2, DelimitedFiles, Statistics, Printf

const ROOT = normpath(joinpath(@__DIR__, ".."))
min_steps = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 200000

table, col_names = readdlm(joinpath(ROOT, "results/finetune.tsv"), '\t', Any; header = true)
col(n) = findfirst(==(n), vec(col_names))
cols = (name = col("name"), level = col("level"), seed = col("seed"), steps = col("steps"), best = col("best_test"), dir = col("dir"))

rows = []
for row in eachrow(table)
    (string(row[cols.level]) == "lvl2" && row[cols.steps] isa Number && row[cols.steps] >= min_steps) || continue
    path = joinpath(string(row[cols.dir]), "predstrues.jld2")
    if !isfile(path)
        println("missing $path")
        continue
    end
    top10, truth = jldopen(file -> (haskey(file, "top10_best") ? file["top10_best"] : nothing, file["trues"]), path)
    if top10 === nothing
        println("no top10 in $path")
        continue
    end
    # share of samples whose true class is among the top k predictions
    acc(k) = mean(any(view(top10, 1:k, i) .== truth[i]) for i in eachindex(truth))
    push!(rows, (string(row[cols.name]), row[cols.seed], row[cols.steps], acc(1), acc(5), acc(10),
                 row[cols.best], string(row[cols.dir])))
end

open(joinpath(ROOT, "results/topk_acc.tsv"), "w") do io
    println(io, join(["name", "seed", "steps", "top1", "top5", "top10", "best_test", "dir"], '\t'))
    for row in rows
        println(io, join(row, '\t'))
    end
end

println(rpad("name", 40), " n   top1   top5   top10  (best_test)")
for n in sort(unique(first.(rows)))
    runs = filter(row -> row[1] == n, rows)
    @printf("%-40s %-3d %.3f  %.3f  %.3f  (%.3f)\n", n, length(runs),
            mean(row[4] for row in runs), mean(row[5] for row in runs), mean(row[6] for row in runs), mean(row[7] for row in runs))
end

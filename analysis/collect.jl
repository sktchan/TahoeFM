# main results table: mean ± sd test accuracy per arm and level, with reloc and per-dose accuracy (Tahoe) and the trivial baselines
using Statistics, Printf

const TAHOE = dirname(@__DIR__)
results_dir = length(ARGS) >= 1 ? abspath(ARGS[1]) : joinpath(TAHOE, "results")
out_path = length(ARGS) >= 2 ? ARGS[2] : joinpath(results_dir, "main_table.tsv")

# tsv -> vector of Dict(column => string)
function read_tsv(path)
    isfile(path) || return Dict{String,String}[]
    lines = filter(!isempty, readlines(path))
    isempty(lines) && return Dict{String,String}[]
    header = split(lines[1], '\t')
    rows = Dict{String,String}[]
    for line in lines[2:end]
        fields = split(line, '\t')
        fields == header && continue                      # repeated header
        if length(fields) != length(header)
            @warn "skipping malformed row in $path: $line"
            continue
        end
        push!(rows, Dict(String(h) => String(v) for (h, v) in zip(header, fields)))
    end
    return rows
end

num(s) = something(tryparse(Float64, s), NaN)
num_col(row, key) = num(get(row, key, "NaN"))   # NaN when the column is absent
sd(v) = length(v) > 1 ? std(v) : NaN
plus_minus(m, s) = isnan(s) ? @sprintf("%.4f", m) : @sprintf("%.4f ± %.4f", m, s)

runs = read_tsv(joinpath(results_dir, "finetune.tsv"))
isempty(runs) && @warn "no runs in $(joinpath(results_dir, "finetune.tsv"))"

# a rerun of the same arm and seed replaces the earlier row
latest = Dict{Tuple{String,String,String},Dict{String,String}}()
# select = final rows (no validation selection) are their own arm, <name>_selfinal
arm_of(r) = r["name"] * (get(r, "select", "val") == "final" ? "_selfinal" : "")
for r in runs
    latest[(get(r, "dataset", "pb") * "|" * r["level"], arm_of(r), r["seed"])] = r
end

arms = Dict{Tuple{String,String},Vector{Dict{String,String}}}()
for ((lvl, name, _), r) in latest
    push!(get!(arms, (lvl, name), Dict{String,String}[]), r)
end

const MODE_ORDER = Dict("baseline" => 1, "scratch" => 2, "random" => 3, "pretrained" => 4)
table = NamedTuple[]
for ((lvl, name), arm_runs) in arms
    final = num.(getindex.(arm_runs, "final_test"))
    best = num.(getindex.(arm_runs, "best_test"))
    best_val = num.(getindex.(arm_runs, "best_val_acc"))
    first_run = arm_runs[1]
    push!(table, (level = lvl, arm = name, mode = first_run["mode"], objective = first_run["objective"], input = first_run["input"],
                  tokens = get(first_run, "tokens", "-"), n_seeds = length(arm_runs),
                  seeds = join(sort(getindex.(arm_runs, "seed")), ","), steps = join(unique(getindex.(arm_runs, "steps")), ","),
                  final_mean = mean(final), final_sd = sd(final), best_mean = mean(best), best_sd = sd(best),
                  best_val_acc = mean(best_val),
                  final_val_acc = mean(num_col.(arm_runs, "final_val_acc")), lookup_val_acc = mean(num_col.(arm_runs, "lookup_val_acc")),
                  final_reloc = mean(num_col.(arm_runs, "final_reloc")),
                  final_005 = mean(num_col.(arm_runs, "final_test_005")), final_05 = mean(num_col.(arm_runs, "final_test_05")),
                  final_5 = mean(num_col.(arm_runs, "final_test_5"))))
end

# trivial label baselines (one row each; latest wins)
trivial = Dict{Tuple{String,String},Dict{String,String}}()
for r in read_tsv(joinpath(results_dir, "trivial.tsv"))
    trivial[(get(r, "dataset", "pb") * "|" * r["level"], r["baseline"])] = r
end
for ((lvl, kind), r) in trivial
    acc = num(r["acc"])
    push!(table, (level = lvl, arm = kind, mode = "trivial", objective = kind, input = "-", tokens = "-", n_seeds = 1, seeds = "-",
                  steps = "-", final_mean = acc, final_sd = NaN, best_mean = acc, best_sd = NaN, best_val_acc = NaN,
                  final_val_acc = NaN, lookup_val_acc = NaN, final_reloc = num_col(r, "reloc_acc"),
                  final_005 = num_col(r, "acc_005"), final_05 = num_col(r, "acc_05"), final_5 = num_col(r, "acc_5")))
end

if isempty(table)
    println("nothing to collect in $results_dir")
    exit()
end
sort!(table, by = t -> (t.level, get(MODE_ORDER, t.mode, 0), t.objective, t.input, t.arm))

open(out_path, "w") do io
    println(io, join(string.(keys(table[1])), '\t'))
    for t in table
        println(io, join([v isa AbstractFloat ? @sprintf("%.6g", v) : string(v) for v in values(t)], '\t'))
    end
end

for lvl in unique(getfield.(table, :level))
    println("\n== $lvl")
    @printf("%-34s %-10s %-9s %-5s %-5s %5s  %-18s %-18s %-7s %-20s\n",
            "arm", "mode", "objective", "input", "toks", "seeds", "final test", "best-val test", "reloc", "dose .05/.5/5")
    for t in filter(t -> t.level == lvl, table)
        @printf("%-34s %-10s %-9s %-5s %-5s %5d  %-18s %-18s %-7.4f %.3f/%.3f/%.3f\n",
                t.arm, t.mode, t.objective, t.input, t.tokens, t.n_seeds,
                plus_minus(t.final_mean, t.final_sd), plus_minus(t.best_mean, t.best_sd),
                t.final_reloc, t.final_005, t.final_05, t.final_5)
    end
end
println("\nwrote $out_path")

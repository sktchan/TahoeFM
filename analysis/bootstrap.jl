# paired bootstrap comparison of finished runs (clusters = drug|dose groups, i.e. wells, by default)
using Pkg; Pkg.activate(joinpath(dirname(@__DIR__), "env", Sys.ARCH == :aarch64 ? "aarch64" : "x86_64"); io=devnull)
using TahoeFM
out_path = isabspath(ARGS[1]) ? ARGS[1] : joinpath(TahoeFM.PKG_DIR, "results", "bootstrap", ARGS[1])
# remaining arguments: name=source arms, --contrast A:B[:pt], --did A:B:C:D[:pt], --seed_gap x, --all_pairs 0|1, --B n,
# --cluster group|class
arms = Pair{String,String}[]
contrasts = Tuple{Vector{String},Bool}[]
seed_gap = 0.0
all_pairs = false
B = 2000
cluster = "group"
i = 2
while i <= length(ARGS)
    arg = ARGS[i]
    if arg == "--contrast" || arg == "--did"
        parts = String.(split(ARGS[i+1], ':'))
        k = arg == "--did" ? 4 : 2
        length(parts) >= k || error("$arg needs $(k == 2 ? "A:B" : "A:B:C:D")")
        push!(contrasts, (parts[1:k], length(parts) > k && parts[k+1] == "pt"))
        global i += 2
    elseif arg == "--seed_gap"
        global seed_gap = parse(Float64, ARGS[i+1])
        global i += 2
    elseif arg == "--all_pairs"
        global all_pairs = ARGS[i+1] == "1"
        global i += 2
    elseif arg == "--B"
        global B = parse(Int, ARGS[i+1])
        global i += 2
    elseif arg == "--cluster"
        global cluster = ARGS[i+1]
        global i += 2
    else
        k = findfirst('=', arg)
        isnothing(k) && error("arm must be name=source: $arg")
        push!(arms, arg[1:k-1] => arg[k+1:end])
        global i += 1
    end
end
TahoeFM.run_bootstrap(out_path, arms; contrasts, seed_gap, all_pairs, B, cluster)

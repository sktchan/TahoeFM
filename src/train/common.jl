# config, schedules and run directories shared by pretraining and finetuning

const DEFAULTS = Dict{String,Any}(
    # encoder and input
    "embed_dim" => 128, "hidden_dim" => 128, "n_heads" => 2, "n_layers" => 2, "norm" => "pre_final", "etf_scale" => "raw",
    # training, logging, data and results
    "batch_size" => 100, "seed" => 1, "wandb_project" => "", "wandb_group" => "",
    "results_dir" => joinpath(PKG_DIR, "results"),
    "data_path" => joinpath(PKG_DIR, "data", "tahoe_pb.jld2"),
    # Tahoe: dataset (pb = pseudobulks, sc = single cells), gene panel of the panel token set, top-k token count; tokens
    # default by input (inputs.jl token_set)
    "dataset" => "pb", "panel" => "hvg", "top_k" => 1024, "rank_shuffle" => false,
    # dataset = sc: raw files read in place, the cell index (scripts/prepare_cells.jl), the in-memory cell sample (shards
    # per plate, cells per split side; the test side = sc_test_per_pb cells of every test pseudobulk, 0 = sc_test_cells as
    # the other sides), and the training stream over every train cell (shards per plate and cells per pool; sc_stream =
    # false trains on the in-memory train cells)
    "raw_dir" => RAW_DIR,
    "sc_path" => joinpath(PKG_DIR, "data", "tahoe_sc.jld2"),
    "sc_shards" => 2, "sc_train_cells" => 50000, "sc_val_cells" => 20000, "sc_test_cells" => 100000,
    "sc_test_per_pb" => 50, "sc_reloc_cells" => 20000,
    "sc_stream" => true, "sc_pool_shards" => 3, "sc_pool_cells" => 30000, "sc_prefetch" => 1,
    # lvl3: the index (scripts/prepare_lvl3.jl), the train / validation partition (1-5), the output genes; dataset = sc:
    # cells per reference set, cells per training step, fixed validation cells per set (reference cells:
    # scripts/prepare_lvl3_cells.jl)
    "lvl3_path" => joinpath(PKG_DIR, "data", "lvl3_CVCL_0459_other.jld2"), "split" => 1, "lvl3_out_panel" => "hvg",
    "lvl3_set_size" => 16, "lvl3_cells_per_step" => 1000, "lvl3_val_cells" => 1000,
)

# toml file merged over its base = "<file>" (path relative to the file), if set
function read_toml(path::AbstractString)
    toml = TOML.parsefile(path)
    base_file = pop!(toml, "base", nothing)
    return isnothing(base_file) ? toml : merge(read_toml(joinpath(dirname(path), base_file)), toml)
end

# config = defaults < base toml < toml file < overrides (key = value pairs)
function load_config(path::Union{Nothing,AbstractString} = nothing, overrides::AbstractDict = Dict{String,Any}(); kw...)
    cfg = copy(DEFAULTS)
    isnothing(path) || merge!(cfg, read_toml(path))
    for (k, v) in Iterators.flatten((overrides, kw))
        cfg[string(k)] = v
    end
    # single-cell runs keep their own results tree (rows have extra columns; checkpoint pointers must not collide with the
    # pseudobulk ones)
    if cfg["dataset"] == "sc" && cfg["results_dir"] == DEFAULTS["results_dir"]
        cfg["results_dir"] = joinpath(PKG_DIR, "results", "sc")
    end
    # ckpt = @name: the final checkpoint of pretrain run <name>
    ckpt = get(cfg, "ckpt", nothing)
    if ckpt isa AbstractString && startswith(ckpt, "@")
        cfg["ckpt"] = resolve_ckpt(ckpt[2:end], cfg["results_dir"])
    end
    return cfg
end

# parse "key=value" command-line overrides (numbers and bools parsed, else strings)
function parse_overrides(args)
    overrides = Dict{String,Any}()
    for arg in args
        key, value = split(arg, "="; limit=2)
        lower = lowercase(value)
        overrides[key] = something(tryparse(Int, value), tryparse(Float64, value),
                                   lower == "true" ? true : lower == "false" ? false : String(value))
    end
    return overrides
end

# script config from the command line: [<config.toml>] key=value ...; prints the trial line under a wandb sweep agent
function cli_config(args)
    if haskey(ENV, "WANDB_SWEEP_ID")
        println("sweep trial $(ENV["WANDB_SWEEP_ID"]) run $(get(ENV, "WANDB_RUN_ID", "?")) | $(join(args, ' '))")
    end
    has_file = !isempty(args) && !occursin('=', args[1])
    return load_config(has_file ? args[1] : nothing, parse_overrides(has_file ? args[2:end] : args))
end

# checkpoint pointers: <results_dir>/ckpt/<name> holds the final checkpoint of a finished pretrain run (ckpt=@name)
ckpt_pointer(results_dir, name) = joinpath(results_dir, "ckpt", name)
function resolve_ckpt(name::AbstractString, results_dir::AbstractString)
    pointer_path = ckpt_pointer(results_dir, name)
    isfile(pointer_path) || error("no checkpoint pointer $pointer_path (written when pretrain run $name finishes)")
    return String(strip(read(pointer_path, String)))
end

# linear warmup to base, then cosine decay to 0 at step total
function cosine_lr(step::Int, total::Int, base::Float64, warmup::Int)
    if step <= warmup
        return base * step / warmup
    else
        return base * 0.5 * (1 + cos(pi * min(1.0, (step - warmup) / max(1, total - warmup))))
    end
end

# global gradient norm: sqrt of the sum of squares of every array in the gradient tree
function grad_norm(g)
    sq_sum = Ref(0.0)
    fmap(g; exclude = x -> x isa AbstractArray) do x
        if x isa AbstractArray{<:Number}
            sq_sum[] += Float64(sum(abs2, x))
        end
        return x
    end
    return sqrt(sq_sum[])
end

function seed_all!(seed::Int)
    Random.seed!(seed)
    CUDA.functional() && CUDA.seed!(seed)
    return nothing
end

# results/<stage>/<name>/<timestamp>_s<seed>_j<job>
function run_dir(cfg::Dict, stage::String, name::String)
    timestamp = Dates.format(now(), "yyyy-mm-dd_HH-MM-SS")
    job = get(ENV, "SLURM_JOB_ID", "local")
    dir = joinpath(cfg["results_dir"], stage, name, "$(timestamp)_s$(cfg["seed"])_j$(job)")
    mkpath(dir)
    return dir
end

gpu_name() = CUDA.functional() ? CUDA.name(CUDA.device()) : "cpu"

function git_hash()
    try
        readchomp(pipeline(`git -C $PKG_DIR rev-parse --short HEAD`; stderr=devnull))
    catch
        "nogit"
    end
end

# columns of X in batches of batch_size, as device inputs
batches(f, X, batch_size) = (f(X[:, start:min(start + batch_size - 1, size(X, 2))]) for start in 1:batch_size:size(X, 2))

# TF32 matmuls (as the Nov 2026 fastobj runs); cfg tf32 = false keeps full Float32; no-op without a functional GPU (CPU runs)
function set_math!(cfg::Dict)
    if CUDA.functional()
        if get(cfg, "tf32", true)
            CUDA.math_mode!(CUDA.FAST_MATH; precision=:TensorFloat32)
        else
            CUDA.math_mode!(CUDA.DEFAULT_MATH)
        end
    end
    return nothing
end

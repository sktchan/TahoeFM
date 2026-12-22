# checkpoints: encoder state + heads + the config needed to rebuild them

function save_checkpoint(dir::String, encoder::Encoder, cfg::Dict; heads = nothing, extra = Dict{String,Any}())
    mkpath(dir)
    jldsave(
        joinpath(dir, "checkpoint.jld2");
        encoder=Flux.state(cpu(encoder)),
        heads=isnothing(heads) ? nothing : Flux.state(cpu(heads)),
        config=cfg,
        extra=extra,
    )
    open(
        io -> TOML.print(io, Dict(k => v for (k, v) in cfg if v isa Union{Number,String,Bool})),
        joinpath(dir, "config.toml"), "w",
    )
    return dir
end

# rebuild the encoder of a pretraining run (weights loaded unless random = true; random uses the run's init scheme)
function load_encoder(dir::String; random::Bool = false, init_seed::Int = 0)
    ckpt = load(joinpath(dir, "checkpoint.jld2"))
    cfg = ckpt["config"]
    run_extra = ckpt["extra"]
    input = parse_input(cfg["input"])
    random && Random.seed!(init_seed)
    enc = Encoder(
        input; n_genes=run_extra["n_genes"], n_ranks=get(run_extra, "n_ranks", run_extra["n_genes"]),
        embed_dim=cfg["embed_dim"], hidden_dim=cfg["hidden_dim"], n_heads=cfg["n_heads"], n_layers=cfg["n_layers"],
        drop_prob=Float64(cfg["drop_prob"]), norm=get(cfg, "norm", "pre"),
    )
    if random
        init_encoder!(
            enc, Symbol(run_extra["init_scheme"]);
            seed=init_seed, x_mean=run_extra["x_mean"], x_sd=run_extra["x_sd"],
        )
    else
        Flux.loadmodel!(enc, ckpt["encoder"])
    end
    return enc, cfg, run_extra
end

# config of a pretraining checkpoint, and the input settings that finetune / probe / health take from it
ckpt_config(dir::AbstractString) = load(joinpath(dir, "checkpoint.jld2"), "config")
ckpt_input_cfg(pretrain_cfg::AbstractDict) = merge(
    Dict{String,Any}("input" => pretrain_cfg["input"], "tokens" => token_set(pretrain_cfg)),
    Dict{String,Any}(
        k => pretrain_cfg[k]
        for k in ("top_k", "topk_rule", "panel", "rank_shuffle", "etf_scale", "norm") if haskey(pretrain_cfg, k)
    ),
)

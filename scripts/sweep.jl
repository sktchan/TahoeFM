# writes a wandb sweep yaml from configs/sweeps/<stage>.yaml and creates the sweep
using Pkg; Pkg.activate(joinpath(dirname(@__DIR__), "env", Sys.ARCH == :aarch64 ? "aarch64" : "x86_64"); io=devnull)
using TahoeFM, Printf

name = ARGS[1]
# key=value arguments: fixed parameters of every trial (dry, project, sweep_steps and eval_every are options of this script)
fixed = Dict{String,String}(String.(split(a, "="; limit=2)) for a in ARGS[2:end])
dry_run = lowercase(pop!(fixed, "dry", "false")) == "true"
# W&B project for the sweep and its trials (finals go to tahoe-pb-lvl1-runs / tahoe-pb-lvl2-runs, tests to tahoe-test);
# dataset=sc sweeps single cells (tahoe-sc-*); lvl3: tahoe-<dataset>-lvl3-sweeps
project = pop!(fixed, "project", "tahoe-$(get(fixed, "dataset", "pb"))-$(endswith(name, "_lvl3") ? "lvl3" : "lvl2")-sweeps")
# trial length: sweep_steps=<n>; default lvl1 10k, lvl3 20k, else 40k (the LincsFM protocol), TBD on Tahoe by the sweep-length check
max_steps = pop!(fixed, "sweep_steps", "")
# validation interval: eval_every=<n>; default ft 1000, bl 500 (lvl1 1000), pt as its template
eval_every = pop!(fixed, "eval_every", "")

stage, arm = String.(split(name, '_'; limit=2))
level = stage == "pt" ? "" : String(split(arm, '_')[end])
# ft names: <mode>_<input>[_<tokens>][_<objective>]_<level>; ft_pretrained_rtf_mlm_lvl2 ->
# configs/finetune/pretrained_rtf.toml, ckpt=@mlm_rtf;
# ft_pretrained_rtf_panel_lrecon_lvl2 -> pretrained_rtf_panel.toml, ckpt=@lrecon_rtf_panel (no objective: erecon)
ft_parts = stage == "ft" ? String.(split(chopsuffix(arm, "_" * level), '_')) : String[]
has_objective = !isempty(ft_parts) && ft_parts[end] in ("mlm", "erecon", "lrecon")
objective = has_objective ? ft_parts[end] : "erecon"
ft_base = has_objective ? ft_parts[1:end-1] : ft_parts
ft_arm = join(ft_base, '_')
config = if stage == "pt"
    "configs/pretrain/$arm.toml"
elseif stage == "ft"
    "configs/finetune/$ft_arm.toml"
elseif stage == "bl"
    "configs/baselines/$arm.toml"
else
    error("sweep name must start with pt_, ft_ or bl_")
end
stage == "pt" || level in ("lvl1", "lvl2", "lvl3") || error("sweep name must end in _lvl1, _lvl2 or _lvl3")
stage == "bl" && !occursin("mlp", arm) && !occursin("log", arm) && error("bl sweeps are for the mlp and logistic baselines")
isfile(joinpath(TahoeFM.PKG_DIR, config)) || error("no config $config")

# pretrained / random finetunes default to the checkpoint of the named objective (erecon if none) and the same input and token set
if stage == "ft" && !startswith(ft_arm, "scratch_")
    get!(fixed, "ckpt", "@$(objective)_" * join(ft_base[2:end], '_'))
end

lr = TahoeFM.read_toml(joinpath(TahoeFM.PKG_DIR, config))["lr"]
# single-cell sweeps get an sc_ prefix (lvl3: sc<set size>_) on the wandb name and yaml file,
# so they do not overwrite the pseudobulk yaml of the same arm
tag = if get(fixed, "dataset", "pb") == "sc"
    if level == "lvl3"
        "sc$(get(fixed, "lvl3_set_size", TahoeFM.DEFAULTS["lvl3_set_size"]))_"
    else
        "sc_"
    end
else
    ""
end
# values of the ${...} placeholders in the template
placeholders = Dict(
    "NAME" => tag * name, "CONFIG" => config, "PROJECT" => project, "LEVEL" => level,
    "MAX_STEPS" => if isempty(max_steps)
        level == "lvl1" ? "10000" : level == "lvl3" ? "20000" : "40000"
    else
        max_steps
    end,
    "EVAL_EVERY" => if !isempty(eval_every)
        eval_every
    elseif stage == "ft" || level == "lvl1"
        "1000"
    else
        "500"
    end,
    # lvl3 trials are ranked by the lowest validation loss (MSE on per-gene z), lvl1 / lvl2 by the best validation accuracy
    "METRIC" => level == "lvl3" ? "best_val_loss" : "best_val_acc",
    "GOAL" => level == "lvl3" ? "minimize" : "maximize",
    "LR_GRID" => @sprintf("[%.3g, %.3g, %.3g]", lr / 3, lr, lr * 3),
    "FIXED" => join(["  $k:\n    value: \"$v\"\n" for (k, v) in sort(collect(fixed))]))
template = stage == "bl" && occursin("log", arm) ? "bl_log" : stage
yaml = replace(read(joinpath(TahoeFM.PKG_DIR, "configs", "sweeps", "$template.yaml"), String),
               ("\${$k}" => v for (k, v) in placeholders)...)
yaml_path = joinpath(TahoeFM.PKG_DIR, "logs", "sweeps", "$(tag)$name.yaml")
mkpath(dirname(yaml_path))
write(yaml_path, yaml)
println(yaml_path)
if !dry_run
    cd(() -> run(`wandb sweep $yaml_path`), TahoeFM.PKG_DIR)
end

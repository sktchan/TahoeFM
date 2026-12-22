# trivial label baselines on the test (and reloc) set: chance, majority class, majority train class per plate / cell line / (plate, dose), and for lvl2 the (block, position) lookup

# most frequent value, ties -> smallest class id
function _majority(v::AbstractVector{<:Integer})
    freq = countmap(v)
    return minimum(c for (c, n) in freq if n == maximum(values(freq)))
end

# per-key majority train class for keys_eval; unseen keys -> fallback prediction (default: the global train majority);
# returns predictions and the fraction of keys seen in train
function key_majority(y_train, keys_train, keys_eval; fallback = fill(_majority(y_train), length(keys_eval)))
    groups = Dict{eltype(keys_train),Vector{Int}}()
    for (y, key) in zip(y_train, keys_train)
        push!(get!(groups, key, Int[]), y)
    end
    best = Dict(key => _majority(group_y) for (key, group_y) in groups)
    return (
        [get(best, key, fallback_pred) for (key, fallback_pred) in zip(keys_eval, fallback)],
        isempty(keys_eval) ? NaN : mean(haskey(best, key) for key in keys_eval),
    )
end

# cfg = a config whose dataset is loaded when no data is given (dataset = sc: the in-memory cell sample)
function trivial_baselines(level::AbstractString = "lvl2"; data::Union{Nothing,TahoeData} = nothing, cfg::Union{Nothing,AbstractDict} = nothing,
                           results_dir::AbstractString = joinpath(PKG_DIR, "results"), data_path::AbstractString = default_data_path())
    tahoe = if !isnothing(data)
        data
    elseif isnothing(cfg)
        load_data(data_path)
    else
        cfg_data(merge(Dict{String,Any}("input" => "etf"), cfg))
    end
    dataset = dataset_name(tahoe)
    idx, y, classes = labels(tahoe, level; reloc = true)
    splits = finetune_split(tahoe, idx)
    meta = tahoe.meta
    # per-sample keys
    plate = meta.plate[idx]
    cell = meta.cell_line[idx]
    plate_dose = collect(zip(meta.plate[idx], meta.dose[idx]))
    block_pos = collect(zip(meta.block[idx], meta.pos[idx]))
    plate_pos = meta.pos[idx]
    y_train, y_test, y_reloc = y[splits.train], y[splits.test], y[splits.reloc]
    test_dose = meta.dose[idx[splits.test]]
    n_classes = length(classes)
    n_test = length(y_test)
    majority = _majority(y_train)
    rows = NamedTuple[]
    acc(pred, truth) = isempty(truth) ? NaN : mean(pred .== truth)
    # results row of one baseline: test accuracy overall and per dose, reloc accuracy
    function add(kind, pred_test, pred_reloc, seen)
        row = (dataset = dataset, level = level, baseline = kind, n_classes = n_classes, n_train = length(y_train), n_test = n_test,
               acc = acc(pred_test, y_test), test_key_in_train = seen)
        by_dose = NamedTuple{Tuple(Symbol.("acc_" .* DOSE_TAGS))}(
            Tuple(acc(pred_test[test_dose .== dose_level], y_test[test_dose .== dose_level]) for dose_level in DOSE_LEVELS),
        )
        push!(rows, merge(row, by_dose, (n_reloc = length(y_reloc), reloc_acc = acc(pred_reloc, y_reloc))))
    end
    push!(rows, (dataset = dataset, level = level, baseline = "chance", n_classes = n_classes, n_train = length(y_train), n_test = n_test,
                 acc = 1 / n_classes, test_key_in_train = NaN, acc_005 = 1 / n_classes, acc_05 = 1 / n_classes, acc_5 = 1 / n_classes,
                 n_reloc = length(y_reloc), reloc_acc = 1 / n_classes))
    add("majority", fill(majority, n_test), fill(majority, length(y_reloc)), NaN)
    for (kind, sample_keys) in (("plate_majority", plate), ("cell_majority", cell), ("plate_dose_majority", plate_dose))
        pred_test, seen = key_majority(y_train, sample_keys[splits.train], sample_keys[splits.test])
        pred_reloc, _ = key_majority(y_train, sample_keys[splits.train], sample_keys[splits.reloc])
        add(kind, pred_test, pred_reloc, seen)
    end
    # (block, position) lookup: majority train drug at the sample's block and plate position; unseen (e.g. plate 13) ->
    # majority at the position over all blocks
    if level == "lvl2"
        pos_test, _ = key_majority(y_train, plate_pos[splits.train], plate_pos[splits.test])
        pos_reloc, _ = key_majority(y_train, plate_pos[splits.train], plate_pos[splits.reloc])
        pred_test, seen = key_majority(y_train, block_pos[splits.train], block_pos[splits.test]; fallback = pos_test)
        pred_reloc, _ = key_majority(y_train, block_pos[splits.train], block_pos[splits.reloc]; fallback = pos_reloc)
        add("block_pos_lookup", pred_test, pred_reloc, seen)
    end
    path = joinpath(results_dir, "trivial.tsv")
    foreach(row -> append_row(path, row), rows)
    foreach(row -> @printf("%s %-20s acc %.4f (test keys in train %.3f) | by dose %.4f %.4f %.4f | reloc %.4f\n",
                           row.level, row.baseline, row.acc, row.test_key_in_train, row.acc_005, row.acc_05, row.acc_5, row.reloc_acc),
            rows)
    return rows
end

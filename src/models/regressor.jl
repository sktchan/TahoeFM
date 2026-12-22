# lvl3 regressors: the reference units of a well (pseudobulks or cells) + target / plate ids -> the target line's treated
# profile (one value per output gene)

# transformer: each unit encoded and mean-pooled (as the Classifier), units averaged per reference set, concatenated with
# the target and plate embeddings -> ft_head; plus a per-(target, plate) output offset (lvl3_init_ids! starts it at the
# ID-only fit)
struct Regressor{E<:Encoder,T,P,H,O}
    encoder::E
    target::T
    plate::P
    head::H
    out_ids::O
    n_targets::Int
end
Flux.@layer Regressor

function Regressor(enc::Encoder, n_targets::Int, n_plates::Int, n_out::Int; hidden_dim::Int = 128, drop_prob::Float64 = 0.1)
    D = embed_dim(enc)
    return Regressor(
        enc, Flux.Embedding(n_targets => D), Flux.Embedding(n_plates => D),
        ft_head(3D, hidden_dim, n_out, drop_prob),                     # input: [pooled reference; target; plate] (3D)
        Flux.Embedding(zeros(Float32, n_out, n_targets * n_plates)),   # out_ids: an output offset per (target, plate)
        n_targets,
    )
end

# MLP baseline: per-unit hidden layer (relu), hidden vectors averaged per set (single cells: a per-cell MLP), + target and
# plate embeddings -> relu MLP -> genes, plus the same output offset; n_layers hidden layers of width hidden_dim
struct MLPRegressor{C,T,P,B,O,I}
    cell::C
    target::T
    plate::P
    body::B
    out::O
    out_ids::I
    n_targets::Int
end
Flux.@layer MLPRegressor

function MLPRegressor(n_in::Int, n_targets::Int, n_plates::Int, n_out::Int; hidden_dim::Int = 1024, n_layers::Int = 2,
                      drop_prob::Float64 = 0.1)
    body = Any[]   # n_layers = 1: identity body (an empty Chain returns nothing under Zygote)
    for _ in 2:n_layers
        push!(body, Flux.Dense(hidden_dim => hidden_dim, relu), Flux.Dropout(drop_prob))
    end
    return MLPRegressor(
        Flux.Chain(Flux.Dense(n_in => hidden_dim, relu), Flux.Dropout(drop_prob)),   # cell
        Flux.Embedding(n_targets => hidden_dim),                                    # target
        Flux.Embedding(n_plates => hidden_dim),                                     # plate
        isempty(body) ? identity : Flux.Chain(body...),                             # body
        Flux.Dense(hidden_dim => n_out),                                            # out
        Flux.Embedding(zeros(Float32, n_out, n_targets * n_plates)),                # out_ids
        n_targets,
    )
end

# the forward pass in two parts so each reference set is encoded once: unit encodings (D x units), then the head on set
# encodings (columns picked per example)
unit_encode(m::Regressor, x) = pooled(m.encoder, x)
unit_encode(m::MLPRegressor, x) = m.cell(x)
ids_offset(m, target, plate) = m.out_ids((plate .- 1) .* m.n_targets .+ target)
set_head(m::Regressor, h, target, plate) = m.head(vcat(h, m.target(target), m.plate(plate))) .+ ids_offset(m, target, plate)
set_head(m::MLPRegressor, h, target, plate) = m.out(m.body(h .+ m.target(target) .+ m.plate(plate))) .+ ids_offset(m, target, plate)

# step 0 = the ID-only fit: (target, plate) offsets at the training means of the (z) targets, last layer zero; the drug
# part is what training adds
function lvl3_init_ids!(m::Union{Regressor,MLPRegressor}, task::Lvl3Task, train, ys)
    offsets = m.out_ids.weight   # genes x (target, plate) ids
    n_train = zeros(Int, size(offsets, 2))
    offsets .= 0
    for e in train
        pair_id = (ex_plate(task, e) - 1) * m.n_targets + ex_target(task, e)
        offsets[:, pair_id] .+= (view(task.Y, :, e) .- ys.mu) ./ ys.sd
        n_train[pair_id] += 1
    end
    offsets ./= max.(permutedims(n_train), 1)
    last_layer = m isa Regressor ? m.head.layers[end] : m.out
    last_layer.weight .= 0
    last_layer.bias .= 0
    return m
end

# x = units, A = units x sets (each column averages one set's units), set = the set of each example (gather: repeated
# sets sum their gradients, also on the gpu)
(m::Union{Regressor,MLPRegressor})(x, A, set, target, plate) = set_head(m, NNlib.gather(unit_encode(m, x) * A, set), target, plate)

# heads and pooling

# pretext heads (as the original pretrain models): dim = embedding size, hidden = hidden width, n_out = classes
class_head(dim::Int, n_out::Int) =
    Flux.Chain(Flux.Dense(dim => dim, gelu), Flux.LayerNorm(dim), Flux.Dense(dim => n_out))
reg_head(dim::Int, hidden::Int) =
    Flux.Chain(Flux.Dense(dim => hidden, gelu), Flux.LayerNorm(hidden), Flux.Dense(hidden => 1))
latent_head(dim::Int, hidden::Int) =
    Flux.Chain(Flux.Dense(dim => hidden, gelu), Flux.LayerNorm(hidden), Flux.Dense(hidden => dim))

# finetune classification head
ft_head(dim::Int, hidden::Int, n_out::Int, drop_prob::Float64) =
    Flux.Chain(Flux.Dense(dim => hidden, gelu), Flux.Dropout(drop_prob), Flux.Dense(hidden => n_out))

meanpool(h) = dropdims(mean(h, dims=2), dims=2)
# padded tokens: w = pool weights (1 x K x B, 1 / len on real tokens); nothing = plain mean
meanpool(h, ::Nothing) = meanpool(h)
meanpool(h, w) = dropdims(sum(h .* w, dims=2), dims=2)

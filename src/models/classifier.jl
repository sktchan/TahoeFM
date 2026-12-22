# finetune classifier: encoder (pretraining tokens) + mean pool + head

struct Classifier{E<:Encoder,H}
    encoder::E
    head::H
end
Flux.@layer Classifier

Classifier(enc::Encoder, n_classes::Int; hidden_dim::Int = 128, drop_prob::Float64 = 0.18) =
    Classifier(enc, ft_head(embed_dim(enc), hidden_dim, n_classes, drop_prob))

features(m::Classifier, x) = pooled(m.encoder, x)
(m::Classifier)(x) = m.head(features(m, x))

# head_init: rescale the first head layer so it sees z-scored pooled features at step 0
function head_init!(m::Classifier, batches)
    Flux.testmode!(m)
    feats = reduce(hcat, [Array(features(m, x)) for x in batches])   # embed_dim x samples
    Flux.trainmode!(m)
    mu = mean(feats, dims=2)
    sd = std(feats, dims=2)
    sd[sd .< 1f-6] .= 1f0
    first_layer = m.head.layers[1]
    # W z + b with z = (x - mu) / sd  ==  W_scaled x + (b - W_scaled mu), W_scaled = W ./ sd'
    W_scaled = Array(first_layer.weight) ./ permutedims(sd)
    copyto!(first_layer.weight, W_scaled)
    copyto!(first_layer.bias, Array(first_layer.bias) .- W_scaled * vec(mu))
    return median(vec(sd))
end

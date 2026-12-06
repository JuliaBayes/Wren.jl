# [Bayesian image classification](@id bayesian-cnn)

We'll build a convolutional neural network with [Lux.jl](https://lux.csail.mit.edu/stable/) that classifies images from all ten CIFAR-10 classes.
That includes distinguishing automobiles from frogs (an impossible task for humans).
We'll put priors on the network's weights and biases and use Wren to sample from their posterior.

## Prepare the data

Download the binary version of [CIFAR-10](https://cave.cs.toronto.edu/kriz/cifar.html) and extract `cifar-10-binary.tar.gz`.
Run the code below in a Julia session with Wren, Lux, Reactant, Enzyme, and FlexiChains installed.
Set `data_dir` to the path to the extracted `cifar-10-batches-bin` directory.

```julia
using Wren, Wren.Dists
using Random: Xoshiro, shuffle, shuffle!
using Statistics: mean, std, quantile
using FlexiChains: parameters_at
import Lux, Reactant, Enzyme

data_dir = "cifar-10-batches-bin"
class_names = readlines(joinpath(data_dir, "batches.meta.txt"))
```

CIFAR-10 stores a class label and three 32×32 colour channels for each image.
We'll use 40 images per class from the training batches and 50 per class from the test batch.
To keep the example small, we'll average each 2×2 block of pixels to get 16×16 images.

```julia
function load_images(rng, paths, per_class)
    batches = [reshape(read(path), 3073, :) for path in paths]
    records = hcat(batches...)
    # CIFAR-10 labels start at zero, whereas Categorical starts at one.
    labels = Int.(records[1, :]) .+ 1
    selected = Int[]
    for label in 1:10
        indices = shuffle(rng, findall(==(label), labels))
        append!(selected, indices[1:per_class])
    end
    shuffle!(rng, selected)

    images = Array{Float64}(undef, 16, 16, 3, length(selected))
    for (i, column) in enumerate(selected)
        pixels = reshape(view(records, 2:3073, column), 32, 32, 3)
        for channel in 1:3, row in 1:16, col in 1:16
            block = @view pixels[(2col-1):(2col), (2row-1):(2row), channel]
            images[col, row, channel, i] = sum(block) / (4 * 255)
        end
    end
    return images, labels[selected]
end

rng = Xoshiro(42)
train_paths = [joinpath(data_dir, "data_batch_$i.bin") for i in 1:5]
x, y = load_images(rng, train_paths, 40)
x_test, y_test = load_images(rng, [joinpath(data_dir, "test_batch.bin")], 50)

channel_mean = mean(x; dims=(1, 2, 4))
channel_std = std(x; dims=(1, 2, 4), corrected=false)
x = (x .- channel_mean) ./ channel_std
x_test = (x_test .- channel_mean) ./ channel_std
```

We use the training means and standard deviations to standardise both sets of images.

## Define the model

The network has two convolutional layers, global mean pooling, and a dense layer that outputs ten logits per image.
Global mean pooling has no weights, so it escapes the priors.
Lux takes the parameters and layer state as separate arguments.
We keep the state from `Lux.setup` and supply the parameters from our Wren model.

```julia
net = Lux.Chain(;
    conv1=Lux.Conv((3, 3), 3 => 4, tanh; stride=2),
    conv2=Lux.Conv((3, 3), 4 => 8, tanh; stride=2),
    pool=Lux.GlobalMeanPool(),
    flatten=Lux.FlattenLayer(),
    head=Lux.Dense(8 => 10),
)
_, state = Lux.setup(Xoshiro(42), net)
state = Lux.testmode(state)

function cnn_probabilities(net, state, x, w1, b1, w2, b2, w3, b3)
    ps = (
        conv1=(weight=w1 ./ sqrt(27.0), bias=0.3 .* b1),
        conv2=(weight=w2 ./ sqrt(36.0), bias=0.3 .* b2),
        pool=NamedTuple(),
        flatten=NamedTuple(),
        head=(weight=w3 ./ sqrt(8.0), bias=b3),
    )
    logits, _ = Lux.apply(net, x, ps, state)
    scores = exp.(logits .- maximum(logits; dims=1))
    return scores ./ sum(scores; dims=1)
end
```

We use [`@iid`](@ref iid) to give each entry of the parameter arrays a standard normal prior.
`cnn_probabilities` scales the weights by the inverse square root of the number of inputs to each output unit.
It also applies a softmax to each column of logits to get one probability vector per image.
We pass these vectors to `Categorical` in a [`@batch`](@ref batched) loop.

```julia
@wren function bayesian_cnn(x, y, net, state)
    @iid w1 ~ Normal() size=(3, 3, 3, 4)
    @iid b1 ~ Normal() size=4
    @iid w2 ~ Normal() size=(3, 3, 4, 8)
    @iid b2 ~ Normal() size=8
    @iid w3 ~ Normal() size=(10, 8)
    @iid b3 ~ Normal() size=10
    probabilities = cnn_probabilities(net, state, x, w1, b1, w2, b2, w3, b3)
    @batch for i in eachindex(y)
        @observe y[i] ~ Categorical(probabilities[:, i])
    end
end
```

## Sample from the posterior

With `AutoReactant`, Wren uses `Reactant.@compile` for the log density and its gradient, including the calls to Lux.
The sampler calls these compiled functions at each step.
Use `"gpu"` for a CUDA GPU, or set the backend to `"cpu"` to compile for the CPU.
See [Working with Reactant](@ref reactant) for more about this backend.

```julia
Reactant.set_default_backend("gpu")
model = bayesian_cnn(x, y, net, state)
adtype = AutoReactant(AutoEnzyme(; mode=Reverse))
chain = nuts(Xoshiro(42), model, 200, 2; adtype, progress=false)
sum(chain[:is_divergent])
```

## Predict on the test set

We can run the network on the test images for each posterior draw.
Averaging over the draws gives the posterior predictive probability of each class for each image.
We predict the class with the highest probability and compare it with the test label.

```julia
draws = vec(collect(parameters_at(chain)))
class_probs = stack(draws) do draw
    return cnn_probabilities(
        net,
        state,
        x_test,
        draw[@vn(w1)],
        draw[@vn(b1)],
        draw[@vn(w2)],
        draw[@vn(b2)],
        draw[@vn(w3)],
        draw[@vn(b3)],
    )
end

mean_probs = dropdims(mean(class_probs; dims=3); dims=3)
predicted_class = [argmax(p) for p in eachcol(mean_probs)]
correct = count(predicted_class .== y_test)

first_class = predicted_class[1]
interval = quantile(view(class_probs, first_class, 1, :), [0.05, 0.95])
(;
    correct,
    total=length(y_test),
    first_prediction=class_names[first_class],
    first_label=class_names[y_test[1]],
    first_probability=mean_probs[first_class, 1],
    interval,
)
```

The interval describes how the predicted class probability for the first image varies across posterior draws.

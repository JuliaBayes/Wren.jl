# [Bayesian image classification](@id bayesian-cnn)

We'll build a convolutional neural network with [Lux.jl](https://lux.csail.mit.edu/stable/) that classifies images from all ten CIFAR-10 classes.
That includes distinguishing automobiles from frogs (an impossible task for humans).
We'll put priors on the network's weights and biases and use Wren to sample from their posterior.

## Prepare the data

Download the binary version of [CIFAR-10](https://cave.cs.toronto.edu/kriz/cifar.html) and extract `cifar-10-binary.tar.gz`.
Run the code below in a Julia session with Wren, Lux, Optimisers, Reactant, Enzyme, FlexiChains, and DynamicHMC installed.
Set `data_dir` to the path to the extracted `cifar-10-batches-bin` directory.

```julia
using Wren, Wren.Dists
using Random: Xoshiro, shuffle, shuffle!
using Statistics: mean, std, quantile
using DynamicHMC: default_warmup_stages
using FlexiChains: parameters_at
using Optimisers: destructure
import Lux, Reactant, Enzyme

data_dir = "cifar-10-batches-bin"
class_names = filter(!isempty, readlines(joinpath(data_dir, "batches.meta.txt")))
```

CIFAR-10 stores a class label and three 32×32 colour channels for each image.
We'll use 40 images per class from the training batches and 50 per class from the test batch.
To keep the example small, we'll average each 2×2 block of pixels to get 16×16 images.
The original 32×32 pixels were apparently a luxury.
Lux expects the images in width, height, channel, and batch order.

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

    blocks = reshape(records[2:end, selected], 2, 16, 2, 16, 3, :)
    images = dropdims(mean(blocks; dims=(1, 3)); dims=(1, 3)) ./ 255.0
    return images, labels[selected]
end

rng = Xoshiro(0x706c6170_706c6170_706c6170)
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

The network has two convolutional layers, global mean pooling, and a dense layer that outputs ten logits per image (cutting edge, I know).
Lux takes the parameters and layer state as separate arguments.
After `Lux.setup`, we switch the state to test mode.
We convert the parameter template to `Float64` to match the images and the coordinates used by NUTS.
[`destructure`](https://fluxml.ai/Optimisers.jl/stable/) returns `flat`, a vector of the weights and biases, and `rebuild`.
Pass a vector to `rebuild` to restore the shapes Lux expects.
With `alias=true`, those arrays are views of the vector passed to `rebuild`.

```julia
net = Lux.Chain(;
    conv1=Lux.Conv((3, 3), 3 => 4, tanh; stride=2),
    conv2=Lux.Conv((3, 3), 4 => 8, tanh; stride=2),
    pool=Lux.GlobalMeanPool(),
    flatten=Lux.FlattenLayer(),
    head=Lux.Dense(8 => 10),
)
ps, state = Lux.setup(rng, net)
state = Lux.testmode(state)
flat, rebuild = destructure(Lux.f64(ps); alias=true)
```

In the Wren model, `theta` takes the place of `flat`.
[`@iid`](@ref iid) gives each entry of `theta` an independent normal prior, and `rebuild(theta)` puts the parameters into the shapes Lux expects.
The network returns one column of logits per image.
We apply a softmax to each column and use `Categorical` in a [`@batch`](@ref batched) loop to score the observed labels.

```julia
@wren function bayesian_cnn(x, y, x_test, net, state, rebuild, nparams)
    @iid theta ~ Normal(0.0, 0.3) size=nparams
    weights = rebuild(theta)
    logits, _ = net(x, weights, state)
    probabilities = Lux.softmax(logits; dims=1)
    @batch for i in eachindex(y)
        @observe y[i] ~ Categorical(probabilities[:, i])
    end
    @track test_probabilities = let
        test_logits, _ = net(x_test, weights, state)
        Lux.softmax(test_logits; dims=1)
    end
end
```

## Check the prior

Before fitting, let's see what the network predicts for the first training image under the prior.
We draw from the prior with [`parameters`](@ref) and run each draw through the network.
Any strong views the network has about frogs at this stage come courtesy of the prior.

```julia
model = bayesian_cnn(x, y, x_test, net, state, rebuild, length(flat))
first_image = x[:, :, :, 1:1]
prior_probs = stack(1:20) do _
    draw = parameters(model, rng)
    logits, _ = net(first_image, rebuild(draw[@vn(theta)]), state)
    return vec(Lux.softmax(logits; dims=1))
end

(; classes=class_names, mean_probability=vec(mean(prior_probs; dims=2)))
```

## Sample from the posterior

We use `AutoReactant` to compile the log density and its gradient.
Use `"gpu"` for a CUDA GPU, or set the backend to `"cpu"` to compile for the CPU.
See [Working with Reactant](@ref reactant) for more about this backend.

We run 1,000 warmup iterations and keep 1,000 draws per chain.

```julia
Reactant.set_default_backend("gpu")
adtype = AutoReactant(AutoEnzyme(; mode=Reverse))
warmup_stages = default_warmup_stages(;
    init_steps=75,
    middle_steps=25,
    doubling_stages=5,
    terminating_steps=150,
)
chain = nuts(rng, model, 1000, 2; adtype, warmup_stages, progress=false)
nothing # hide
```

A really useful part about HMC (and thus NUTS) is that it screams at us when something goes obviously wrong during the computation.
We can listen to these screams by checking a few diagnostics; these are thankfully already stored in the chain we just created:

- The divergences flag trajectories with large integration error and usually indicate difficult posterior geometry.
- A max-depth hit means NUTS reached its trajectory length limit before finding a U-turn.

As a general rule, we should always investigate divergences before relying on model results or predictions.
When sampling takes unexpectedly long, NUTS frequently hitting its max-depth might be to blame.
A max-depth hit means NUTS reached its trajectory length limit before finding a U-turn.
Investigate divergences before relying on the predictions below.
Frequent max-depth hits can explain why sampling takes longer than expected.

## Predict on the test set

`parameters_at` recovers the test probabilities saved by [`@track`](@ref track) for each draw.
The probability array has dimensions for classes, images, draws, and chains, in that order.

```julia
class_probs = stack(draw -> draw[@vn(test_probabilities)], collect(parameters_at(chain)))
mean_probs = dropdims(mean(class_probs; dims=(3, 4)); dims=(3, 4))
predicted_class = argmax.(eachcol(mean_probs))
correct = count(predicted_class .== y_test)

first_class = predicted_class[1]
first_class_draws = view(class_probs, first_class, 1, :, :)
interval = quantile(vec(first_class_draws), [0.05, 0.95])
(;
    correct,
    total=length(y_test),
    first_prediction=class_names[first_class],
    first_label=class_names[y_test[1]],
    first_probability=mean_probs[first_class, 1],
    first_probability_by_chain=vec(mean(first_class_draws; dims=1)),
    interval,
)
```

The result includes the mean probability by chain and a 90% interval across draws for the first prediction.

## See which classes the model confuses

The confusion matrix has true classes in rows and predictions in columns.
The entry in row `cat`, column `dog` counts cats our model claims are dogs.

```julia
classes = eachindex(class_names)
actual = classes .== y_test'
predicted = classes .== predicted_class'
confusion = actual * predicted'
(; classes=class_names, confusion)
```

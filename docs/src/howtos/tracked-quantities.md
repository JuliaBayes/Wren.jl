# [Tracked quantities](@id tracked-quantities)

It's common that our model computes quantities that—despite not being model parameters—we would like to further process.
We might for example be interested in returning the predicted mean from a simple linear regression:

```@example tracked-quantities
using Wren, Wren.Dists

@wren function linear_regression(x, y)
    alpha ~ Normal(0, 1)
    beta ~ Normal(0, 1)
    sigma ~ Exponential(1)
    @track mu = alpha .+ beta .* x
    @batch for i in eachindex(y)
        y[i] ~ Normal(mu[i], sigma)
    end
end
```

The quantity marked with `@track` will now be part of the `ModelResult` returned by `simulate`, and `tracked_quantities`:

```@example tracked-quantities
model = linear_regression(rand(3), rand(3))
simulate(model)
```

The same is the case for the `FlexiChain` returned by `nuts` and `prior`:

```@example tracked-quantities
y = rand(3)
nuts(model | (; y), 1000, 4)
```

So far so good, but what's so special about this?
What's wrong with having `return mu` in the model and then using `return_value`?

The additional capabilities that `@track` offers over `return_value` are best illustrated when the tracked quantity is expensive to calculate.
Let's use a [hidden Markov model](https://en.wikipedia.org/wiki/Hidden_Markov_model) (HMM) for this purpose with the result of `viterbi` being our tracked quantity.

But first, in order to enable all of Wren's workflow tools (like simulating from the prior), we need to be able to call `rand` on the HMM object.
The problem is that `rand` itself doesn't work out of the box!
The method defined in HiddenMarkovModels.jl needs `rand(hmm, seq_length)`, but we can easily get around that with a wrapper struct (for a more detailed explanation, see the docs on [custom distributions](@ref custom-distributions)):

```@example tracked-quantities
using HiddenMarkovModels

struct LengthAwareHMM{H<:AbstractHMM}
    hmm::H
    seq_length::Int
end

Base.rand(x::LengthAwareHMM) = rand(x.hmm, x.seq_length).obs_seq
Wren.logdensityof(x::LengthAwareHMM, obs_seq) = logdensityof(x.hmm, obs_seq)
```

And now we're ready to set up the model with `viterbi` as our tracked quantity:

```@example tracked-quantities
@wren function model_track_viterbi(obs_seq, K)
    seq_length = length(obs_seq)
    init ~ Dirichlet(ones(K))
    @iid theta ~ Dirichlet(ones(K)) size=K
    @iid mu ~ Normal(0, 1) size=K
    sigma ~ Exponential(1)
    trans = permutedims(theta)
    dists = Normal.(mu, sigma)
    hmm = HMM(init, trans, dists)
    @track viterbi_seq = first(viterbi(hmm, obs_seq))
    obs_seq ~ LengthAwareHMM(hmm, seq_length)
end
```

Before we can demo how tracked quantities work, we first have to simulate some data to condition our model on.

```@example tracked-quantities
init = [0.6, 0.4]
trans = [0.7 0.3; 0.2 0.8]
dists = [Normal(-1.0), Normal(1.0)]
hmm = HMM(init, trans, dists)
state_seq, obs_seq = rand(hmm, 20)

model = model_track_viterbi(obs_seq, 2) | (; obs_seq=obs_seq)
nothing # hide
```

Just as before, calling `simulate`, `prior`, and `nuts` on this model will now include our tracked quantity `viterbi_seq` in the result by default:

```@example tracked-quantities
simulate(model)
```

However, this differs from the previous example in one important regard.
When running NUTS, Wren makes sure that a tracked quantity not needed during the log-density and gradient evaluation—such as `viterbi_seq` in our example—is only calculated once per MCMC iteration, instead of during each gradient evaluation.
For expensive calculations such as the Viterbi algorithm, this can save _a lot_ of time!

However, at some stages of our modelling workflow, we may even want to avoid the tracked quantity being computed on each iteration: after all, skipping it still leaves the core machinery of our model fully intact.

You can do so by passing `track=false`.
We demonstrate this with `simulate` here, but the samplers `nuts` and `prior` also accept this argument:

```@example tracked-quantities
using Chairmarks
@b simulate(model; track=false)
```

Let's see how much this saved us by comparing to the default, which is `track=true`:

```@example tracked-quantities
@b simulate(model)
```

Cool! That's a noticeable speed-up.

But what happens when skipping a tracked quantity would _not_ leave the model intact?
Skipping `mu` in the very first `linear_regression` example model represents such a case, but we can also imagine this in the context of our HMM:

```@example tracked-quantities
@wren function model_track_viterbi_hmm(obs_seq, K)
    init ~ Dirichlet(ones(K))
    @iid theta ~ Dirichlet(ones(K)) size=K
    @iid mu ~ Normal(0, 1) size=K
    sigma ~ Exponential(1)
    trans = permutedims(theta)
    dists = Normal.(mu, sigma)
    @track hmm = HMM(init, trans, dists)
    @track viterbi_seq = first(viterbi(hmm, obs_seq))
    obs_seq ~ hmm
end

model = model_track_viterbi_hmm(obs_seq, 2) | (; obs_seq=obs_seq)
```

This model tracks both the result of the Viterbi algorithm and the HMM object itself; tracking it could be very useful for all sorts of post-processing.

Let's once again benchmark this model with and without tracked quantities:

```@example tracked-quantities
@b simulate(model)
```

And without:

```@example tracked-quantities
@b simulate(model; track=false)
```

Thanks to dataflow analysis, even though we turned off tracking, the model doesn't just skip the line entirely because it can tell that `hmm` is still needed later on.
So in a case like this, `track=false` simply means that `hmm` won't be collected and thus not included in our chain.

Wren can figure out that it's not allowed to skip the `hmm` tracked quantity!
Likewise, it also cannot avoid constructing `hmm` on each log-density evaluation of NUTS because it's part of our likelihood.

When working with several tracked quantities, we may find ourselves in a situation where we want to skip only _some_ of them.
To include only a selection of tracked quantities, you can pass their names as a tuple of symbols (or a single symbol) to track:

```@example tracked-quantities
@b simulate(model; track=:hmm)
```

## And what about `return_value`?

At this point you might want to know how this differs between from simply using `return_value`.

The simple answer is that `return_value` is strictly less powerful than `@track`.
Using `return_value` entails that

  - we cannot control which variables to skip for a given function call.
  - the respective quantities are calculated during each gradient evaluation when running NUTS.
  - we have to work with `Extra(:return_value)`, where several returned values may be stored as a NamedTuple at best, making these results much more tedious to process further.
    In summary, `return` statements should generally be seen purely as a way to induce control flow in the model (e.g. by returning early if a condition is not met), instead of a way to extract information from a model.

!!! note "Submodel return values"

    However, providing a return value from a _submodel_ can indeed be quite useful.
    See [the submodel docs](@ref submodels) for more information.

## Performance considerations

The examples above showed how to use `Bool`s and `Symbol`s to specify which tracked quantities to return, but this comes with type-stability issues because they have to be converted to a `TrackedQuantitySpec` under the hood.
A more performant way to get the same results would be to use `NoQuantities()`, `SomeQuantities(:viterbi_seq)`, and `AllQuantities()` in place of `false`, `:viterbi_seq`, and `true`, respectively.

While the associated dynamic dispatch will not impact single evaluations as in the examples above, you may want to use the type-stable version if you run, for example, `simulate` in a performance-sensitive loop.

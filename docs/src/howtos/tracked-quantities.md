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

The quantity marked with `@track` will now be part of the `ModelResult` returned by [`simulate`](@ref) (and also [`tracked_quantities`](@ref)):

```@example tracked-quantities
model = linear_regression(rand(3), rand(3))
simulate(model)
```

The same is true for the `FlexiChain` returned by MCMC samplers, like [`nuts`](@ref):

```@example tracked-quantities
y = rand(3)
nuts(model | (; y), 1000, 4)
```

So far so good, but what's so special about this?
What's wrong with having `return mu` in the model and then using [`return_value`](@ref)?

The additional capabilities that `@track` offers over `return_value` are best illustrated when the tracked quantity is expensive to calculate.
Let's use a hidden Markov model (HMM) for this purpose with the result of `viterbi` being our tracked quantity.
The HMMs we use here are from the [HiddenMarkovModels.jl](https://github.com/JuliaStats/HiddenMarkovModels.jl) package.

```@raw html
<!-- In the below a Mermaid diagram would have been preferable, but it doesn't work inside a details block -->
```

!!! details "Hidden Markov models: the basics"

    A [hidden Markov model](https://en.wikipedia.org/wiki/Hidden_Markov_model) is a model that has a sequence of hidden states which we can't observe (the `z`'s), plus a sequence of observations (the `y`'s) which are generated from the hidden states.
    The first hidden state `z1` is drawn from `init`, each next one from `trans`, and each observation from `dists`.

    ```text
                 trans      trans      trans       trans
    init --> z1 ------> z2 ------> z3 ------> ... ------> zT
             |          |          |                      |
       dists |          |          |                      |
             v          v          v                      v
             y1         y2         y3                     yT
    ```

    Calling `rand` on our wrapper here performs a forward simulation of the model, returning only the observations (you can see this from the fact that the wrapper retains only the `obs_seq` field).
    `logdensityof` computes the log-density of the observations given the HMM's parameters, summing over all possible hidden state sequences.

    When we later perform inference on our model, we only have the observations (the `y`'s) to work with: we'll condition the model on them.
    The [Viterbi algorithm](https://en.wikipedia.org/wiki/Viterbi_algorithm) is used to find, given a sequence of observations, the most likely sequence of hidden states that could have generated them.
    This allows us to recover information about the hidden states even though we don't have direct access to them.

Before we can define our model, in order to enable all of Wren's workflow tools (like simulating from the prior), we need to be able to call `rand` on the HMM object.
The problem is that `rand(::HiddenMarkovModel)` itself doesn't work out of the box!
The method defined in HiddenMarkovModels.jl needs a second argument, i.e. `rand(hmm, seq_length)`.
However, we can get around that with a wrapper struct (for a more detailed explanation, see the docs on [custom distributions](@ref custom-distributions)):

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
obs_length = 500
state_seq, obs_seq = rand(hmm, obs_length)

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

## How does this work?

Whenever a Wren model is evaluated, you can choose which quantities marked with `@track` you actually want to collect.
By default, `simulate` will collect all tracked quantities, but you can disable this with `track=false`:

```@example tracked-quantities
simulate(model; track=false)
```

This is useful as at some stages of our modelling workflow, we may want to avoid the tracked quantity being computed on each model evaluation.
Let's see how much this saved us by comparing to the default of `track=true`:

```@example tracked-quantities
using Chairmarks

@b simulate(model)
```

```@example tracked-quantities
@b simulate(model; track=false)
```

Cool! That's a noticeable speed-up.

This happens because Wren can skip the calculation entirely whenever the tracked quantity is not needed for the rest of the model.
In the HMM example, `viterbi_seq` is not used anywhere else in the model (if we were to treat the model as a graph, it would be a 'leaf' of the graph), and thus skipping it leaves the rest of the model completely intact.

But what happens when skipping a tracked quantity would _not_ leave the model intact?
Our very first `linear_regression` example model has such a case: the quantity `mu` is needed for the likelihood calculation.
In such a case, passing `track=false` will stop Wren from saving the tracked quantity, but it will still be calculated on each model evaluation.

For a more complicated example, we can add the HMM object itself as a tracked quantity to our HMM model:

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

This model tracks both the result of the Viterbi algorithm and the HMM object itself; tracking the latter could be very useful for all sorts of post-processing.
When we pass `track=false`, we can see that neither `hmm` nor `viterbi_seq` are included in the result:

```@example tracked-quantities
simulate(model; track=false)
```

Let's once again benchmark this model with and without tracked quantities:

```@example tracked-quantities
@b simulate(model)
```

```@example tracked-quantities
@b simulate(model; track=false)
```

We can still see here that skipping the tracked quantities saves us time (because `viterbi_seq` is not evaluated).
However, the model still runs successfully, which demonstrates that even though `hmm` is not _saved_, it is still being _calculated_.
Thanks to dataflow analysis, even though we turned off tracking, the model doesn't just skip the line entirely because it can tell that `hmm` is still needed later on.

Finally, to return to the question of how NUTS avoids calculating tracked quantities: it essentially amounts to using `track=false` for log-density and gradient evaluations.
However, at the end of each MCMC iteration, Wren does reevaluate the model once with `track=true` to collect the tracked quantities for that iteration.
That's why tracked quantities end up in the chain without slowing down the actual inference.
If you want to disable the tracking of quantities for _all_ model evaluations, you can pass `track=false` to `nuts` (and `prior`) as well.

## Tracking only some quantities

When working with several tracked quantities, we may find ourselves in a situation where we want to skip only _some_ of them.
To include only a selection of tracked quantities, you can pass their names as a tuple of symbols (or a single symbol) to track:

```@example tracked-quantities
@b simulate(model; track=:hmm)
```

This also works for the MCMC samplers.

## And what about `return_value`?

At this point you might want to know how this differs between from simply using `return_value`.

The simple answer is that `return_value` is strictly less powerful than `@track`.
Using `return_value` entails that

  - we cannot control which variables to skip for a given function call.
  - the respective quantities are calculated during each gradient evaluation when running NUTS.
  - if we want to track several different values, we have to bundle all of them into `Extra(:return_value)`, making these results more tedious to process further.

In summary, `return` statements should generally be seen purely as a way to induce control flow in the model (e.g. by returning early if a condition is not met), instead of a way to extract information from a model.

!!! note "Submodel return values"

    However, providing a return value from a _submodel_ can indeed be quite useful.
    See [the submodel docs](@ref submodels) for more information.

## Performance considerations

The examples above showed how to use `Bool`s and `Symbol`s to specify which tracked quantities to return, but this in fact leads to type instability because they have to be converted to a `TrackedQuantitySpec` under the hood.
The type-stable way to get the same results would be to directly use [`NoQuantities()`](@ref WrenCore.NoQuantities), [`SomeQuantities{:viterbi_seq}()`](@ref WrenCore.SomeQuantities), and [`AllQuantities()`](@ref WrenCore.AllQuantities) in place of `false`, `:viterbi_seq`, and `true`, respectively.

```@example tracked-quantities
using Test: @inferred

function simulate_is_type_stable(track)
    return try
        @inferred simulate(model; track=track)
        true # Yes, it's type stable
    catch e
        false # No, it isn't
    end
end

# All of these are type stable.
y1 = simulate_is_type_stable(NoQuantities())
y2 = simulate_is_type_stable(SomeQuantities{(:viterbi_seq,)}())
y3 = simulate_is_type_stable(AllQuantities())
(y1, y2, y3)
```

```@example tracked-quantities
# None of these are.
n1 = simulate_is_type_stable(false)
n2 = simulate_is_type_stable(:viterbi_seq)
n3 = simulate_is_type_stable(true)
(n1, n2, n3)
```

While the associated dynamic dispatch will only have a small impact on single evaluations as in the examples above, you may want to use the type-stable version if you run, for example, `simulate` in a performance-sensitive loop.

Note that this is not a problem for functions like `nuts` because the type instability is only incurred once before sampling even begins.
The cost is therefore negligible, and using the shorter forms makes for code that is easier to read and write.

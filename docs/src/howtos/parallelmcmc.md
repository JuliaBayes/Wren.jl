# [MALA with ParallelMCMC](@id parallelmcmc)

The Metropolis-adjusted Langevin algorithm (MALA) is a gradient-based MCMC method, like NUTS, but with much simpler steps. Each MALA step moves a little way along the gradient of the log density, adds some noise, and then accepts or rejects the result.

Wren provides MALA through the [`mala`](@ref) function, which requires you to load [ParallelMCMC.jl](https://juliabayes.org/ParallelMCMC.jl/stable/).
What makes ParallelMCMC special is that it can run many steps of a *single* chain at the same time.
It does this by guessing a whole block of the chain, and then repeatedly correcting the guess until all of the steps are consistent with one another.
This is most useful when evaluating the model at many points at once is much cheaper than doing so one at a time, for example on a GPU.
If you want to know how this works, please see [the ParallelMCMC docs](https://juliabayes.org/ParallelMCMC.jl/stable/).

Let's start with a simple linear regression, using some simulated data where the true values are `α = 1`, `β = 2`, and `σ = 0.5`:

```@example parallelmcmc
using Wren, Wren.Dists
using ParallelMCMC
using Random: Xoshiro
import Enzyme

@wren function regression(x, y)
    α ~ Normal(0, 10)
    β ~ Normal(0, 10)
    σ ~ LogNormal(0, 1)
    μ = α .+ β .* x
    @batch for i in eachindex(y)
        @observe y[i] ~ Normal(μ[i], σ)
    end
end

rng = Xoshiro(468)
x = randn(rng, 100)
y = 1 .+ 2 .* x .+ 0.5 .* randn(rng, 100)
model = regression(x, y)
nothing # hide
```

We can then sample from it in much the same way as with [`nuts`](@ref).
Here we also load Reactant and pass `adtype=AutoReactant()`.
This is optional, but we recommend it, since Reactant can compile the evaluation of an entire block of steps into a single program.

```@example parallelmcmc
using Reactant

chain = mala(Xoshiro(468), model, 1000; adtype=AutoReactant(), progress=false)
summarystats(chain)
```

The estimates are close to the values that we simulated the data with.
Just like `nuts`, this returns a `FlexiChain{VarName}` with the parameters in their original space.

!!! note "Multiple chains"

    `mala` can currently only sample one chain at a time.
    If you want several chains, you will have to call it several times.

## Step size

How well MALA works depends heavily on its step size.
If the steps are too large, most of them get rejected; if they are too small, the chain barely moves.

By default, `mala` finds a good step size for you by running 1000 warmup steps before it starts sampling.
You can change this number with the `nwarmup` keyword argument, or skip the warmup by passing your own `step_size`.
The step size that was used is stored in the chain:

```@example parallelmcmc
first(chain[:step_size])
```

If you plan to sample from the same model several times, you probably don't want to repeat the warmup each time.
You can instead run it once with [`mala_warmup`](@ref):

```@example parallelmcmc
tuned = mala_warmup(Xoshiro(468), model; progress=false)
```

and then splat the result into `mala`, which will use that step size and carry on from where the warmup finished:

```@example parallelmcmc
chain = mala(Xoshiro(469), model, 1000; tuned..., adtype=AutoReactant(), progress=false)
summarystats(chain)
```

Notice that we didn't use Reactant for the warmup here.
The warmup has to run one step at a time, so it has less to gain from it.
If you do want to use it, you can pass `adtype` to `mala_warmup` as well.

## Running one step at a time

If you don't want the parallel sampler, you can pass `parallel=false` to get ordinary MALA.
In this case the chain also records whether each step was accepted:

```@example parallelmcmc
chain = mala(Xoshiro(470), model, 1000; tuned..., parallel=false, progress=false)
mean(chain[:accepted])
```

The warmup aims for an acceptance rate of 0.574, so you should see something close to that.

## Limitations with Reactant

To use `mala` with Reactant, your model has to be compatible with Reactant in the first place: please see [the Reactant page](@ref reactant) for advice on this.
On top of that, there are a few things which work with `nuts` but not (yet) with `mala`:

  - **`REACTANT_AD`.**
    You have to write `adtype=AutoReactant()` instead, as in the examples above.

  - **Loops marked with `@trace`.**
    Please use `@batch` or `@iid` instead, if you can (see [here](@ref batch-vs-trace) for more on the difference).

  - **Models that write into their own arguments.**
    For example, you might be used to passing in a preallocated array for `μ` and filling it with `μ .= α .+ β .* x`.
    With `mala` and Reactant this will throw an error.
    You should create a new array instead, as we did above with `μ = α .+ β .* x`.

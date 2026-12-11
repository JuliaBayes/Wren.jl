# [ParallelMCMC](@id parallelmcmc)

[ParallelMCMC.jl](https://juliabayes.org/ParallelMCMC.jl/stable/) provides a `ParallelMALASampler` that can parallelise a single chain across its length.
Because `ParallelMALASampler` is a MALA sampler, ParallelMCMC also provides the usual sequential MALA samplers, e.g., `AdaptiveMALASampler` and `MALASampler`.
`AdaptiveMALASampler` is useful for tuning the step size of `ParallelMALASampler`, as will be described below, or just for regular MALA sampling where a good step size is not known _a priori_.
We recommend reading the above linked docs for a more thorough explanation of these features.

Load ParallelMCMC and Reactant to sample Wren models with it:

```@example parallelmcmc; continued=true
using Wren
using Wren.Dists: Normal, LogNormal
using Random: Xoshiro
using ParallelMCMC
using Reactant # Needed for adtype=AutoReactant().
import Enzyme # Wren's default AD backend.
import FlexiChains
```

We will use a simple linear regression model to illustrate how to use ParallelMCMC.

```@example parallelmcmc; continued=true
@wren function regression(x, y)
    α ~ Normal(0.0, 10.0)
    β ~ Normal(0.0, 10.0)
    σ ~ LogNormal(0.0, 1.0)
    μ = α .+ β .* x
    @batch for i in eachindex(y)
        @observe y[i] ~ Normal(μ[i], σ)
    end
end

rng = Xoshiro(1)
x = randn(rng, 100)
y = 1.0 .+ 2.0 .* x .+ 0.5 .* randn(rng, 100)
model = regression(x, y)
```

As mentioned above, we can use `AdaptiveMALASampler` to tune the step size. This is an important first step, given that MALA is sensitive to its choice of step size.

```@example parallelmcmc
tuning = sample(
    Xoshiro(43),
    model,
    AdaptiveMALASampler(1e-4),
    1;
    num_warmup=1000,
    progress=false,
)
epsilon = only(tuning[:step_size])
```

We can now pass the tuned step size to `ParallelMALASampler`, with `adtype=AutoReactant()`.
Start it where the tuning run ended:

```@example parallelmcmc
init = only(FlexiChains.parameters_at(tuning))
chain = sample(
    Xoshiro(44),
    model,
    ParallelMALASampler(epsilon),
    1000;
    adtype=AutoReactant(),
    init,
    progress=false,
)
mean(chain[@vn(β)])
```

[`ParallelMCMC.sample`](@ref) returns a model-space `FlexiChains.VNChain`, as [`nuts`](@ref) does.
The sampler itself works in unconstrained coordinates.
The `log_density` statistic in the chain is the log density in those coordinates, including the change-of-variables Jacobian.

## Writing models for Reactant

ParallelMCMC traces the model's log density with Reactant and differentiates it inside Reactant.
The model must be traceable, as described in [Working with Reactant](@ref reactant).
In the model above, [`@batch`](@ref batched) vectorises the loop over observations, so Reactant traces one operation instead of one per observation.

The model arguments stay ordinary arrays, and Reactant compiles them into the program as constants.
The model therefore cannot write values that depend on its parameters into its arguments.

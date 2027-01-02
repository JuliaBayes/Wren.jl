"""
    mala(
        [rng::Random.AbstractRNG=Random.default_rng()],
        model::Model,
        niters::Integer,
        nchains::Integer=1;
        step_size::Union{Nothing,Real}=nothing,
        nwarmup::Integer=1000,
        parallel::Bool=true,
        cholM=nothing,
        adtype::DI.AbstractADType=DEFAULT_AD,
        progress::Bool=true,
        reduce_copies::Bool=true,
        track=AllQuantities(),
        init=nothing,
        parallelmcmc_kwargs...
    ) -> FlexiChains.VNChain

Sample `model` with the Metropolis-adjusted Langevin algorithm (MALA).

`mala` runs on [ParallelMCMC.jl](https://juliabayes.org/ParallelMCMC.jl/stable/), so load it
with `using ParallelMCMC` first.

## Arguments

  - `niters`: the number of draws.
  - `nchains`: the number of chains. Only `1` is currently supported.

## Keyword arguments

  - `step_size`: the MALA step size. If it is not given, `mala` first tunes it as
    [`mala_warmup`](@ref) does with its default settings, then samples from where the
    warmup ended.
  - `nwarmup`: the number of warmup transitions used to tune the step size. Ignored when
    `step_size` is given.
  - `parallel`: if `true` (the default), use
    [`ParallelMCMC.ParallelMALASampler`](@extref), which computes blocks of transitions in
    parallel. If `false`, use [`ParallelMCMC.MALASampler`](@extref), which computes one
    transition at a time.
  - `cholM`: `cholesky(M)` for a positive-definite mass matrix `M` in unconstrained
    coordinates, to precondition proposals. By default, proposals are not preconditioned.
  - `adtype`: the AD backend for the gradient of the log density. With `AutoReactant()`,
    which also needs `using Reactant`, Reactant traces and differentiates the log density,
    and `ParallelMALASampler` compiles each of its iterations into one program.
  - `progress`: whether to show ParallelMCMC's progress display. Wren's progress backends
    (see [`set_progress_backend!`](@ref)) do not apply to `mala`.
  - `reduce_copies`: passed to [`VecModel`](@ref). When sampling with Enzyme, it skips copies
    of model arguments that turn out not to be needed (see [`reduce_copies`](@ref)).
  - `track`: the tracked quantities to include in the chain; all of them by default. Pass a
    Symbol or a tuple of Symbols to include only those, or `false` or `()` to include none.
    Tracked quantities are computed once per draw, not during the log-density step.
  - `init`: where the warmup, or the chain if there is no warmup, starts; a prior draw by
    default. Pass an [`AbstractInitialization`](@ref) policy. Anything else, such as a
    `VarNamedTuple` or a latent source, is treated as `FindFiniteDensity(init)`.
  - `parallelmcmc_kwargs...`: any other keyword, such as `T`, `maxiter` or `backend`, is
    passed to `ParallelMALASampler`, so it needs `parallel=true`.

## Returns

A [`FlexiChains.VNChain`](@extref) of draws in model space. Besides the parameters and
tracked quantities, each draw records these statistics:

  - `log_density`: the log density in unconstrained coordinates, where the sampler works,
    including the change-of-variables Jacobian.
  - `step_size`: the MALA step size.
  - `accepted`: whether the proposal was accepted. Only recorded with `parallel=false`.
"""
function mala end

"""
    mala_warmup(
        [rng::Random.AbstractRNG=Random.default_rng()],
        model::Model;
        nwarmup::Integer=1000,
        initial_step_size::Real=1e-3,
        target_accept::Real=0.574,
        cholM=nothing,
        adtype::DI.AbstractADType=DEFAULT_AD,
        progress::Bool=true,
        reduce_copies::Bool=true,
        init=nothing,
    ) -> NamedTuple

Tune the step size of [`mala`](@ref) for `model`.

`mala_warmup` runs [`ParallelMCMC.AdaptiveMALASampler`](@extref), which adapts the step size
by dual averaging. `mala` already does this when it is not given a `step_size`. Call
`mala_warmup` yourself to tune once and sample several times, or to tune with a different
`adtype` from the one you sample with:

```julia
tuned = mala_warmup(model)
chain = mala(model, 1000; tuned..., adtype=AutoReactant())
```

Like `mala`, it needs `using ParallelMCMC`.

## Keyword arguments

  - `nwarmup`: the number of warmup transitions.
  - `initial_step_size`: the step size that the adaptation starts from.
  - `target_accept`: the acceptance rate that the adaptation aims for.
  - `cholM`, `adtype`, `progress`, `reduce_copies` and `init`: as for [`mala`](@ref).

## Returns

A `NamedTuple` that can be splatted into [`mala`](@ref):

  - `step_size`: the tuned step size.
  - `init`: the parameters at the end of the warmup, as a `VarNamedTuple`, so that sampling
    continues from there.
  - `cholM`: the `cholM` that was passed in, so that sampling uses the same preconditioner.
"""
function mala_warmup end

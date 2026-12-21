"""
    mala(
        [rng::Random.AbstractRNG=Random.default_rng()],
        model::Model,
        niters::Integer,
        nchains::Integer=1;
        step_size::Real,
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

  - `step_size`: the MALA step size. Required.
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
  - `init`: where the chain starts; a prior draw by default. Pass an
    [`AbstractInitialization`](@ref) policy. Anything else, such as a `VarNamedTuple` or a
    latent source, is treated as `FindFiniteDensity(init)`.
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

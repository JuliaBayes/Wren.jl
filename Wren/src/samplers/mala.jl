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

Metropolis-adjusted Langevin algorithm (MALA) for a Wren model. This needs
[ParallelMCMC.jl](https://juliabayes.org/ParallelMCMC.jl/stable/), so load it with
`using ParallelMCMC` first.

With `parallel=true`, the chain is computed by
[`ParallelMCMC.ParallelMALASampler`](@extref), which solves blocks of transitions at once.
With `parallel=false`, it is computed one transition at a time by
[`ParallelMCMC.MALASampler`](@extref). All `parallelmcmc_kwargs`, such as `T`, `maxiter`
or `backend`, are passed to `ParallelMALASampler`, so they need `parallel=true`.

`step_size` is the MALA step size. Pass `cholM=cholesky(M)` to precondition proposals with
a positive-definite mass matrix `M` in unconstrained coordinates.

`adtype` is the AD backend for the gradient of the log density. With
`adtype=AutoReactant()`, which also needs `using Reactant`, Reactant traces and
differentiates the log density, and `ParallelMALASampler` compiles each of its iterations
into one program.

Only `nchains=1` is currently supported.

The chain starts from a prior draw by default. Use `init` to select an
[`AbstractInitialization`](@ref) policy. Anything else passed as `init`, such as a
`VarNamedTuple` or a latent source, is treated as `FindFiniteDensity(init)`.

`reduce_copies` is passed to [`VecModel`](@ref): when sampling with Enzyme, it skips copies
of model arguments that turn out not to be needed (see [`reduce_copies`](@ref)).

`progress` turns ParallelMCMC's progress display on or off. Wren's progress backends (see
[`set_progress_backend!`](@ref)) do not apply to `mala`.

By default, all tracked quantities will be included in the returned chain. To include only
one or a selection of tracked quantities, pass a Symbol or a tuple of Symbols; to include
none, pass `track=false` or an empty tuple. Note that tracked quantities are not evaluated
during the log-density step, but only once per iteration.

The sampler works in unconstrained coordinates. The `log_density` statistic in the chain is
the log density in those coordinates, including the change-of-variables Jacobian. The chain
also records the `step_size` and, with `parallel=false`, whether each proposal was
`accepted`.
"""
function mala end

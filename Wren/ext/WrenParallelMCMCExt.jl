module WrenParallelMCMCExt

using Wren
using WrenCore
import DifferentiationInterface as DI
using Random: Random, AbstractRNG
using ParallelMCMC:
    ParallelMCMC,
    AbstractMCMC,
    DensityModel,
    MALASampler,
    MALATransition,
    AdaptiveMALASampler,
    ParallelMALASampler,
    ParallelMALATransition

const DEFAULT_INITIAL_STEP_SIZE = 1e-3

function Wren.mala(model::Model, args...; kwargs...)
    return Wren.mala(Random.default_rng(), model, args...; kwargs...)
end

function Wren.mala(
    rng::AbstractRNG,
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
    parallelmcmc_kwargs...,
)
    nchains == 1 || throw(
        ArgumentError(
            "`mala` does not yet support several chains. Call it once per chain instead.",
        ),
    )
    # Built before warmup to check its options, and rebuilt with the tuned step size.
    initial_step_size = something(step_size, DEFAULT_INITIAL_STEP_SIZE)
    sampler = _sampler(initial_step_size, parallel, cholM; parallelmcmc_kwargs...)
    _check_hvp_backend(adtype, sampler)
    tq_spec = WrenCore.to_tq_spec(track)
    vecmodel, x = _vecmodel_and_start(rng, model, adtype, reduce_copies, init)
    density = _density_model(vecmodel, adtype, sampler)
    if step_size === nothing
        step_size, x = _warmup(rng, density, x; nwarmup, initial_step_size, cholM, progress)
        sampler = _sampler(step_size, parallel, cholM; parallelmcmc_kwargs...)
    end
    transitions = AbstractMCMC.sample(
        rng,
        density,
        sampler,
        niters;
        chain_type=Any,
        initial_params=x,
        progress,
    )
    results = [simulate(vecmodel, t.x; track=tq_spec) for t in transitions]
    stats = [_stats(t, sampler.epsilon) for t in transitions]
    return WrenCore.to_flexichain(hcat(results), hcat(stats))
end

function Wren.mala_warmup(model::Model; kwargs...)
    return Wren.mala_warmup(Random.default_rng(), model; kwargs...)
end

function Wren.mala_warmup(
    rng::AbstractRNG,
    model::Model;
    nwarmup::Integer=1000,
    initial_step_size::Real=DEFAULT_INITIAL_STEP_SIZE,
    target_accept::Real=0.574,
    cholM=nothing,
    adtype::DI.AbstractADType=DEFAULT_AD,
    progress::Bool=true,
    reduce_copies::Bool=true,
    init=nothing,
)
    vecmodel, x = _vecmodel_and_start(rng, model, adtype, reduce_copies, init)
    density = _density_model(vecmodel, adtype, MALASampler(initial_step_size))
    step_size, x = _warmup(
        rng,
        density,
        x;
        nwarmup,
        initial_step_size,
        target_accept,
        cholM,
        progress,
    )
    return (; step_size, init=parameters(simulate(vecmodel, x)), cholM)
end

function _vecmodel_and_start(rng::AbstractRNG, model::Model, adtype, reduce_copies, init)
    init = WrenCore.to_initialization(something(init, FromPrior(rng)))
    vecmodel = VecModel(
        WrenCore._copy_for_thread(model),
        _vecmodel_adtype(adtype);
        reduce_copies,
        latent_source=WrenCore._initial_source(init),
    )
    return vecmodel, WrenCore._initial_position(vecmodel, init)
end

# Adapts the step size by dual averaging. After warmup, `AdaptiveMALASampler` holds the
# averaged step size fixed, so its first transition after warmup carries the tuned step
# size and the position to sample from.
function _warmup(rng, density, x; nwarmup, initial_step_size, cholM, progress, kwargs...)
    sampler = AdaptiveMALASampler(initial_step_size; cholM, kwargs...)
    t = only(
        AbstractMCMC.sample(
            rng,
            density,
            sampler,
            1;
            num_warmup=nwarmup,
            initial_params=x,
            chain_type=Any,
            progress,
        ),
    )
    return t.step_size, t.x
end

function _sampler(step_size::Real, parallel::Bool, cholM; parallelmcmc_kwargs...)
    parallel && return ParallelMALASampler(step_size; cholM, parallelmcmc_kwargs...)
    isempty(parallelmcmc_kwargs) || throw(
        ArgumentError(
            "`$(first(keys(parallelmcmc_kwargs)))` is an option of `ParallelMALASampler`, so it needs `parallel=true`.",
        ),
    )
    return MALASampler(step_size; cholM)
end

# Only ParallelMCMC's Reactant path can use an `AutoReactant()` HVP backend
function _check_hvp_backend(adtype::DI.AbstractADType, sampler)
    hvp_backend = sampler isa ParallelMALASampler ? sampler.backend : nothing
    hvp_backend isa AutoReactant &&
        !(adtype isa AutoReactant) &&
        throw(
            ArgumentError(
                "A sampler with `backend=AutoReactant()` needs `adtype=AutoReactant()` too.",
            ),
        )
    return nothing
end

_vecmodel_adtype(adtype::DI.AbstractADType) = adtype
_vecmodel_adtype(::AutoReactant) = nothing

function _density_model(vecmodel::VecModel, ::DI.AbstractADType, sampler)
    return DensityModel(
        WrenLogDensity(vecmodel),
        WrenGradient(vecmodel),
        vecmodel.dimension;
        hvp=_hvp(vecmodel, sampler),
    )
end

#=
The batched log density lets `ParallelMALASampler` compile each whole DEER iteration into
one program. ParallelMCMC also calls both log densities on the host, outside Reactant.
=#
function _density_model(vecmodel::VecModel, adtype::AutoReactant, _)
    return DensityModel(
        vecmodel.lp_func,
        adtype,
        vecmodel.dimension;
        logdensity_batch=WrenLogDensityBatch(vecmodel.lp_func),
    )
end

# One log density per column. Reactant traces `mapslices` as one batched operation.
struct WrenLogDensityBatch{F}
    lp_func::F
end
(f::WrenLogDensityBatch)(X::AbstractMatrix) = vec(mapslices(f.lp_func, X; dims=1))

struct WrenLogDensity{V<:VecModel}
    vecmodel::V
end
(f::WrenLogDensity)(x::AbstractVector) = lp(f.vecmodel, x)

# `lp_and_grad` keeps Wren's handling of Enzyme, such as enabling runtime activity.
struct WrenGradient{V<:VecModel}
    vecmodel::V
end
(f::WrenGradient)(x::AbstractVector) = last(lp_and_grad(f.vecmodel, x))

struct WrenHVP{V<:VecModel,B<:DI.AbstractADType,C<:WrenCore.EvalContext,P}
    vecmodel::V
    backend::B
    ctx::C
    prep::P
end

function WrenHVP(vecmodel::VecModel, backend::DI.AbstractADType)
    ctx = _hvp_eval_context(backend)
    x = vecmodel.sample
    prep = DI.prepare_hvp(
        WrenCore._vecmodel_lp,
        backend,
        x,
        (zero(x),),
        _lp_contexts(vecmodel, ctx)...,
    )
    return WrenHVP(vecmodel, backend, ctx, prep)
end

function (h::WrenHVP)(x::AbstractVector, v::AbstractVector)
    T = typeof(h.vecmodel.sample)
    hv = DI.hvp(
        WrenCore._vecmodel_lp,
        h.prep,
        h.backend,
        convert(T, x),
        (convert(T, v),),
        _lp_contexts(h.vecmodel, h.ctx)...,
    )
    return only(hv)
end

# The constant arguments of `_vecmodel_lp`, as in `lp_and_grad`.
function _lp_contexts(vecmodel::VecModel, ctx::WrenCore.EvalContext)
    return (
        DI.Constant(vecmodel.model.evaluation_fn),
        DI.Constant(vecmodel.model.args),
        DI.Constant(vecmodel.model.conditioned),
        DI.Constant(vecmodel.model.enzyme_copy_argnames),
        DI.Constant(ctx),
        DI.Constant(vecmodel.lp_function),
        DI.Constant(vecmodel.parameter_space),
        DI.Constant(vecmodel.vecinfo),
        DI.Constant(vecmodel.accs),
    )
end

# Wren copies model arguments when Enzyme differentiates the model. A second-order backend
# needs the copies if either of its two passes uses Enzyme.
_hvp_eval_context(backend::DI.AbstractADType) = WrenCore._eval_context(backend)
function _hvp_eval_context(backend::DI.SecondOrder)
    copies =
        _hvp_eval_context(DI.outer(backend)) isa WrenCore.EvalContext{true} ||
        _hvp_eval_context(DI.inner(backend)) isa WrenCore.EvalContext{true}
    return WrenCore.EvalContext{copies}()
end

# Only `ParallelMALASampler` needs Hessian-vector products. The default backend is built
# from `vecmodel.adtype`, which has runtime activity enabled if Wren had to enable it.
_hvp(::VecModel, ::MALASampler) = nothing
function _hvp(vecmodel::VecModel, sampler::ParallelMALASampler)
    backend = something(sampler.backend, _default_hvp_backend(vecmodel.adtype))
    return WrenHVP(vecmodel, backend)
end

function _default_hvp_backend(adtype::DI.AbstractADType)
    return DI.SecondOrder(DI.forward_counterpart(adtype), adtype)
end

_stats(t::ParallelMALATransition, step_size) = (; step_size, log_density=t.logp)
function _stats(t::MALATransition, step_size)
    return (; step_size, accepted=t.accepted, log_density=t.logp)
end

end

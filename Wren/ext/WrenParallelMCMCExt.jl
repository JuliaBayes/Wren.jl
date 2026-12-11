module WrenParallelMCMCExt

using Wren
using WrenCore
import DifferentiationInterface as DI
using Random: AbstractRNG
using ParallelMCMC:
    ParallelMCMC,
    AbstractMCMC,
    DensityModel,
    MALASampler,
    MALATransition,
    AdaptiveMALASampler,
    AdaptiveMALATransition,
    ParallelMALASampler,
    ParallelMALATransition

const WrenMALASampler = Union{MALASampler,AdaptiveMALASampler,ParallelMALASampler}

"""
    sample(
        [rng::Random.AbstractRNG=Random.default_rng()],
        model::Model,
        sampler::Union{MALASampler,AdaptiveMALASampler,ParallelMALASampler},
        N;
        adtype::AbstractADType=DEFAULT_AD,
        reduce_copies::Bool=true,
        track=AllQuantities(),
        init=nothing,
        kwargs...
    ) -> FlexiChains.VNChain

Sample a Wren model with one of ParallelMCMC.jl's MALA samplers, in unconstrained
coordinates. Returns a chain of `N` draws in model space.
"""
function AbstractMCMC.sample(
    rng::AbstractRNG,
    model::Model,
    sampler::WrenMALASampler,
    N_or_isdone;
    adtype::DI.AbstractADType=DEFAULT_AD,
    reduce_copies::Bool=true,
    track=AllQuantities(),
    init=nothing,
    kwargs...,
)
    for (key, replacement) in (
        :initial_params => "pass `init` instead",
        :chain_type => "the chain is always a `VNChain`",
        :param_names => "names come from the model",
    )
        haskey(kwargs, key) &&
            throw(ArgumentError("`$key` is not supported: $replacement."))
    end
    _check_hvp_backend(adtype, sampler)
    tq_spec = WrenCore.to_tq_spec(track)
    init = WrenCore.to_initialization(something(init, FromPrior(rng)))
    vecmodel = VecModel(
        WrenCore._copy_for_thread(model),
        _vecmodel_adtype(adtype);
        reduce_copies,
        latent_source=WrenCore._initial_source(init),
    )
    x0 = WrenCore._initial_position(vecmodel, init)
    density = _density_model(vecmodel, adtype, sampler)
    transitions = AbstractMCMC.sample(
        rng,
        density,
        sampler,
        N_or_isdone;
        chain_type=Any,
        initial_params=x0,
        kwargs...,
    )
    results = [simulate(vecmodel, t.x; track=tq_spec) for t in transitions]
    stats = [_stats(t) for t in transitions]
    return WrenCore.to_flexichain(hcat(results), hcat(stats))
end

function AbstractMCMC.sample(
    ::AbstractRNG,
    ::Model,
    ::WrenMALASampler,
    ::AbstractMCMC.AbstractMCMCEnsemble,
    ::Integer,
    ::Integer;
    kwargs...,
)
    throw(
        ArgumentError(
            "Sampling several chains of a Wren model with ParallelMCMC is not yet supported. Call `sample` once per chain instead.",
        ),
    )
end

# Only ParallelMCMC's Reactant path can use an `AutoReactant()` HVP backend
function _check_hvp_backend(adtype::DI.AbstractADType, sampler::WrenMALASampler)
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

#=
With `AutoReactant()`, ParallelMCMC traces the log density and differentiates it itself, so
the `VecModel` needs no AD preparation. Its arguments stay ordinary arrays, which Reactant
compiles into the program as constants.
=#
_vecmodel_adtype(adtype::DI.AbstractADType) = adtype
_vecmodel_adtype(::AutoReactant) = nothing

function _density_model(vecmodel::VecModel, ::DI.AbstractADType, sampler::WrenMALASampler)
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
function _density_model(vecmodel::VecModel, adtype::AutoReactant, ::WrenMALASampler)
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

#=
Hessian-vector products of the same function that `lp_and_grad` differentiates, prepared
once. Differentiating `_vecmodel_lp` with its constant arguments, rather than the gradient
function, means that Wren copies the model arguments exactly as it does for gradients.
=#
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
_hvp(::VecModel, ::WrenMALASampler) = nothing
function _hvp(vecmodel::VecModel, sampler::ParallelMALASampler)
    backend = something(sampler.backend, _default_hvp_backend(vecmodel.adtype))
    return WrenHVP(vecmodel, backend)
end

function _default_hvp_backend(adtype::DI.AbstractADType)
    return DI.SecondOrder(DI.forward_counterpart(adtype), adtype)
end

_stats(t::ParallelMALATransition) = (; log_density=t.logp)
_stats(t::MALATransition) = (; log_density=t.logp, accepted=t.accepted)
function _stats(t::AdaptiveMALATransition)
    return (; log_density=t.logp, accepted=t.accepted, step_size=t.step_size)
end

end

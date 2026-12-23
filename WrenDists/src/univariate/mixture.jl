"""
    Mixture(weights, components)
    Mixture(weights, D, params...)

Finite mixture of univariate distributions. `weights` is a probability vector with
one entry per component. The components must all be continuous or all discrete.
For components of the same family, pass the distribution type `D` and its parameters
as in `D.(params...)`. Use this form for Reactant arrays. Compiled sampling requires
each component to support the requested draw size under Reactant.

Each draw independently selects a component. The log density sums over the possible
choices, so the weights and component parameters can be inferred without sampling labels.

```julia
Mixture([0.3, 0.7], [Normal(-1.0), Normal(2.0)])
Mixture([0.3, 0.7], Normal, [-1.0, 2.0])
```
"""
struct Mixture{T,W,C} <: UnivariateDist
    weights::W
    components::C
    function Mixture(
        weights::AbstractVector{<:Number},
        components::Union{AbstractVector{<:UnivariateDist},Tuple{Vararg{UnivariateDist}}},
    )
        length(weights) == length(components) ||
            throw(DimensionMismatch("expected one weight per component"))
        isempty(weights) && throw(ArgumentError("a mixture needs at least one component"))
        if !within_compile()
            # ForwardDiff can order a zero weight by its tangent at the boundary.
            all(w -> w >= 0 || w ≈ 0, weights) && sum(weights) ≈ 1 ||
                throw(ArgumentError("mixture weights must be nonnegative and sum to one"))
        end
        continuous = Plaice.is_continuous(first(components))
        all(c -> Plaice.is_continuous(c) == continuous, components) ||
            throw(ArgumentError("cannot mix discrete and continuous distributions"))
        T = mapreduce(eltype, promote_type, components)
        return new{T,typeof(weights),typeof(components)}(weights, components)
    end
end

_mixture_params(x) = x
function Mixture(weights, D::Type{<:UnivariateDist}, params...)
    return Mixture(weights, D.(map(_mixture_params, params)...))
end

Base.eltype(::Type{<:Mixture{T}}) where {T} = T
_promoted_paramtype(::Type{<:Mixture{T,W}}) where {T,W} = promote_type(T, eltype(W))
Plaice.is_continuous(d::Mixture) = Plaice.is_continuous(first(d.components))

function Base.rand(rng::AbstractRNG, d::Mixture)
    # The categorical quantile uses closed upper endpoints, so draw in (0, 1].
    cat = Categorical(d.weights)
    i = Int(_categorical_quantile(cat, 1 - rand(rng, rngtype(cat))))
    return rand(rng, d.components[firstindex(d.components)+i-1])
end

@inline function DensityInterface.logdensityof(d::Mixture, x::Number)
    within_compile() && return _compiled_mixture_logdensityof(d, x)
    return _mixture_logdensityof(d.weights, d.components, x)
end

@inline function _mixture_logdensityof(weights, components, x)
    s = first(weights)
    m = logdensityof(first(components), x)
    # Keep the sum scaled by the largest log density with positive weight.
    # A zero weight can still have a nonzero derivative.
    for (w, c) in Iterators.drop(zip(weights, components), 1)
        lp = logdensityof(c, x)
        if iszero(s) || (lp > m && !iszero(w))
            s, w = w, s
            m, lp = lp, m
        end
        r = exp(lp - m)
        isfinite(r) && (s += w * r)
    end
    return m + log(s)
end

function _iid_logdensityof(d::Mixture, x::AbstractArray)
    within_compile() && return _compiled_mixture_logdensityof(d, vec(x))
    z = _zero_logdensity(d, x)
    # For two components Enzyme can differentiate the unrolled sum without a loop tape.
    if length(d.weights) == 2
        p, q = d.weights
        a, b = d.components
        return _sum_or_zero(xi -> _mixture_logdensityof((p, q), (a, b), xi), x, z)
    end
    return _sum_or_zero(Base.Fix1(logdensityof, d), x, z)
end

function _compiled_mixture_logdensityof end

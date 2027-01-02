"""
    Dirichlet(α)

Dirichlet distribution with concentration parameter vector `α`.

Independent draws with the same concentration vector share one normalizing constant.
"""
struct Dirichlet{V<:AbstractVector{<:Number}} <: MultivariateDist
    α::V
end

Base.size(d::Dirichlet) = (length(d.α),)

Base.eltype(::Type{Dirichlet{V}}) where {V} = Vector{float(eltype(V))}

function checkparams(d::Dirichlet)
    isempty(d.α) && return false
    return if within_compile()
        all(αᵢ -> isfinite(αᵢ) & (αᵢ > zero(αᵢ)), d.α)
    else
        ok = true
        for αᵢ in d.α
            ok &= isfinite(αᵢ) & (αᵢ > zero(αᵢ))
        end
        ok
    end
end

function insupport(d::Dirichlet, x::AbstractVector{<:Number})
    length(x) == length(d.α) || return false
    tol = sqrt(eps(basefloat(float(eltype(x)))))
    return all(isfinite, x) & (minimum(x) >= zero(eltype(x))) &
           (abs(sum(x) - one(eltype(x))) <= tol)
end

# `loggamma` throws below zero, so evaluate it at one when the parameters are invalid.
@inline safeshape(valid, α::Number) = select(valid, () -> α, () -> one(α))

function logmvbeta(d::Dirichlet, ::Type{T}) where {T}
    valid = checkparams(d)
    value = if within_compile()
        a = ifelse.(valid, convert.(T, d.α), one(T))
        sum(loggamma.(a)) - loggamma(sum(a))
    else
        total = zero(T)
        logb = zero(T)
        for αᵢ in d.α
            a = safeshape(valid, convert(T, αᵢ))
            total += a
            logb += loggamma(a)
        end
        logb - loggamma(total)
    end
    return select(valid, () -> value, () -> convert(T, NaN))
end

function DensityInterface.logdensityof(d::Dirichlet, x::AbstractVector{<:Number})
    T = float(promote_type(eltype(d.α), eltype(x)))
    length(x) == length(d.α) || return convert(T, -Inf)
    value = -logmvbeta(d, T) + sum(xlogy.(convert.(T, d.α) .- one(T), convert.(T, x)))
    return select(insupport(d, x) & checkparams(d), () -> value, () -> convert(T, -Inf))
end

# The normalizer and the parameter checks are shared across simplex draws.
# Mask each draw separately, since another draw may have infinite density.
@inline function dirichlet_term(a, x)
    # Keep the derivative in a at one for every positive x.
    return (a - one(a)) * log(ifelse(isone(a) & iszero(x), one(x), x))
end

function _iid_logdensityof(d::Dirichlet, x::AbstractArray{<:Number})
    n = prod(Base.tail(size(x)))
    iszero(n) && return _zero_logdensity(d, x)
    T = float(promote_type(eltype(d.α), eltype(x)))
    valid = checkparams(d)
    logb = logmvbeta(d, T)
    draws = reshape(x, length(d.α), n)
    if within_compile()
        tol = sqrt(eps(basefloat(float(eltype(x)))))
        ok =
            valid .& (minimum(draws; dims=1) .>= 0) .&
            (abs.(sum(draws; dims=1) .- 1) .<= tol)
        terms = dirichlet_term.(convert.(T, d.α), convert.(T, draws))
        return sum(ifelse.(ok, sum(terms; dims=1) .- logb, convert(T, -Inf)))
    end
    return sum(eachcol(draws)) do col
        value = sum(eachindex(d.α, col)) do i
            dirichlet_term(convert(T, d.α[i]), convert(T, col[i]))
        end
        select(valid & insupport(d, col), () -> value - logb, () -> convert(T, -Inf))
    end
end

#=
  Normalized gamma draws are Dirichlet distributed. Working with the log quantiles
  keeps a small shape from underflowing, and `map` rather than a filled vector keeps
  reverse-mode backends, which reject array mutation, on the same path.
=#
function Base.rand(rng::AbstractRNG, d::Dirichlet)
    T = eltype(eltype(d))
    F = basefloat(T)
    valid = checkparams(d)
    logs = if within_compile()
        # draw the noise at one go first to ensure that its elements are all different
        u = rand(rng, F, size(d))
        shapes = ifelse.(valid, float.(d.α), one(F))
        ifelse.(valid, gammalogquantile.(shapes, u), F(NaN))
    else
        map(d.α) do αᵢ
            a = convert(T, αᵢ)
            return select(
                valid,
                () -> gammalogquantile(a, rand(rng, F)),
                () -> convert(T, NaN),
            )
        end
    end
    shift = maximum(logs)
    w = exp.(logs .- shift)
    return w ./ sum(w)
end

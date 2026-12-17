using LinearAlgebra: Symmetric, cholesky, diagind, mul!

"""
    am(
        [rng::Random.AbstractRNG=default_rng()],
        model::WrenCore.Model,
        niters::Integer,
        nchains::Integer=1;
        step_size::Union{Nothing,Real}=nothing,
        warmup::Integer=1000,
        progress::ProgressSpec=true,
        track=AllQuantities(),
        max_init_attempts::Integer=1000,
    ) -> FlexiChains.VNChain

Adaptive Metropolis for fixed, continuous latents ([Haario et al.](https://doi.org/10.2307/3318737)).

- `step_size` sets the initial proposal standard deviation in unconstrained space.
  The default is `2.38 / sqrt(d)` in `d` dimensions.
- `max_init_attempts` caps the prior draws used to find a finite starting log density.
"""
am(args...; warmup::Integer=1000, kwargs...) =
    _random_walk(Val(:am), args...; warmup, kwargs...)

struct _AMCovariance{T}
    mean::Vector{T}
    scatter::Matrix{T}
    scale_squared::T
    ridge::T
end

_am_ridge(T, variance) = max(T(1e-6), eps(T)) * variance
_am_refresh(i, last) = (i >= 25) & ((i % 25 == 0) | last)

function _walk_adaptation(::Val{:am}, x, scale, variance)
    T, d = eltype(x), length(x)
    return _AMCovariance(copy(x), zeros(T, d, d), abs2(scale), _am_ridge(T, variance))
end

function _adapt_walk!(moments::_AMCovariance, factor, x, noise, log_alpha, i, last)
    # Welford's update includes the initial state and repeats after rejection.
    T = eltype(x)
    delta = x - moments.mean
    moments.mean .+= delta ./ T(i + 1)
    mul!(moments.scatter, delta, transpose(delta), T(i) / T(i + 1), one(T))
    if _am_refresh(i, last)
        covariance = (moments.scale_squared / T(i)) .* moments.scatter
        covariance[diagind(covariance)] .+= moments.ridge
        return cholesky(Symmetric(covariance, :L))
    end
    return factor
end

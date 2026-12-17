using LinearAlgebra: Symmetric, cholesky, diagind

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
        with_reactant::Bool=false,
    ) -> FlexiChains.VNChain

Adaptive Metropolis for fixed, continuous latents ([Haario et al.](https://doi.org/10.2307/3318737)).

- `step_size` sets the initial proposal standard deviation in unconstrained space.
  The default is `2.38 / sqrt(d)` in `d` dimensions.
- `max_init_attempts` caps the prior draws used to find a finite starting log density.
- `with_reactant=true` runs transitions on the device.
"""
am(args...; warmup::Integer=1000, kwargs...) =
    _random_walk(Val(:am), args...; warmup, kwargs...)

_am_refresh(i, last) = (i >= 25) & ((i % 25 == 0) | last)

function _walk_adaptation(::Val{:am}, x, scale, variance)
    T, d = eltype(x), length(x)
    ridge = max(T(1e-6), eps(T)) * variance
    return (; mean=copy(x), scatter=zeros(T, d, d), scale_squared=abs2(scale), ridge)
end

function _adapt_walk!(moments::NamedTuple, factor, x, noise, log_alpha, i, last)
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

function _device_adaptation(backend, moments::NamedTuple)
    (; mean, scatter, scale_squared, ridge) = moments
    ridge_matrix = Matrix(Diagonal(fill(ridge, length(mean))))
    return backend._device_array((; mean, scatter, scale_squared, ridge_matrix))
end

function _device_adapt_walk(backend, moments::NamedTuple, factor, x, move, i, last)
    (; mean, scatter, scale_squared, ridge_matrix) = moments
    T = eltype(x)
    delta = x - mean
    mean += delta ./ T(i + 1)
    scatter += (T(i) / T(i + 1)) .* (delta * transpose(delta))
    args = (factor, scatter, ridge_matrix, i)
    keep = (factor, _...) -> factor
    factor = backend._device_if(keep, _am_refresh(i, last), args...) do _, s, ridge, j
        backend._device_cholesky((scale_squared / T(j)) .* s + ridge)
    end
    return factor, (; mean, scatter, scale_squared, ridge_matrix)
end

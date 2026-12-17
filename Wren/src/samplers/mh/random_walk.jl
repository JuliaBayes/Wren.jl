using LinearAlgebra: Cholesky, Diagonal, mul!

function _random_walk(
    alg,
    args...;
    step_size::Union{Nothing,Real}=nothing,
    warmup::Integer=0,
    kwargs...,
)
    warmup >= 0 || throw(ArgumentError("warmup must be nonnegative"))
    if step_size !== nothing && !(0 < step_size < Inf)
        throw(ArgumentError("step_size must be finite and positive"))
    end
    results, stats = _mh_chains(args...; kwargs...) do backend, rng, model, chain, opts
        source = _ContinuousPrior(FromPrior(rng))
        vm = VecModel(model, nothing; latent_source=source)
        vm.dimension > 0 ||
            throw(ArgumentError("Random-walk samplers require latent variables"))
        _walk_chain(backend, alg, source, vm, chain, (; opts..., step_size, warmup))
    end
    return to_flexichain(results, stats)
end

struct _ContinuousPrior{S<:FromPrior} <: AbstractLatentSource
    source::S
end

WrenCore.scope(source::_ContinuousPrior, ::VarName) = source

function WrenCore.get_latent(source::_ContinuousPrior, vn::VarName, dist, site::Val)
    continuous = WrenCore.Plaice.is_continuous
    if applicable(continuous, dist) && !continuous(dist)
        throw(ArgumentError("Random-walk samplers require continuous latents. Got `$vn`."))
    end
    return get_latent(source.source, vn, dist, site)
end

function _walk_chain(::Nothing, alg, source, vm, chain, options)
    (; niters, warmup, step_size, track, max_init_attempts) = options
    rng = source.source.rng
    logp = Base.Fix1(lp, vm)
    initial, score = _walk_start(vm, source, max_init_attempts) do x
        return x, _walk_density(logp, x)
    end
    step, scale, variance = _walk_scales(alg, initial, step_size)
    initial_factor = _random_walk_factor(alg, step, length(initial))
    adapt = warmup == 0 ? nothing : _walk_adaptation(alg, initial, scale, variance)
    noise = (; first=similar(initial), retry=alg isa _DRAM ? similar(initial) : nothing)
    state =
        (; x=copy(initial), density=score, factor=initial_factor, proposal=similar(initial))
    results = Vector{ModelResult}(undef, niters)
    stats = Vector{NamedTuple}(undef, niters)

    for (label, n, sampling) in (("Warmup", warmup, false), ("Sampling", niters, true))
        n == 0 && continue
        state = _mh_phase(chain, label, n, state) do phase, s
            (; x, density, factor, proposal) = s
            for i in 1:n
                L = _proposal_factor(factor)
                next_density, stage, logα =
                    _walk_step!(alg, rng, logp, x, density, L, proposal, noise)
                accepted = stage != 0
                if accepted
                    x, proposal = proposal, x
                    density = next_density
                end
                if sampling
                    # Saved outputs may borrow the vector that holds the latents.
                    results[i] =
                        i == 1 || accepted ? simulate(vm, copy(x); track) : results[i-1]
                    stats[i] = _walk_stats(alg, density, stage)
                else
                    factor = _adapt_walk!(adapt, factor, x, noise.first, logα, i, i == n)
                end
                phase === nothing || advance!(phase, i)
            end
            return (; x, density, factor, proposal)
        end
    end
    return results, stats
end

function _walk_scales(algorithm, x, step_size)
    T = eltype(x)
    scale = T(2.38) / sqrt(T(length(x)))
    step = step_size === nothing ? scale : T(step_size)
    variance = abs2(step)
    0 < variance < Inf || throw(ArgumentError("step_size is out of range for $T"))
    if algorithm isa _RAM && !(0 < T(algorithm.target_acceptance) < 1)
        throw(ArgumentError("target_acceptance rounds to an endpoint in $T"))
    end
    if algorithm isa _DRAM && !(0 < T(algorithm.second_scale) < 1)
        throw(ArgumentError("second_scale rounds to an endpoint in $T"))
    end
    return step, scale, variance
end

_random_walk_factor(algorithm, step, d) = Cholesky(Matrix(Diagonal(fill(step, d))), 'L', 0)

_proposal_factor(factor::Diagonal) = factor
_proposal_factor(factor::Cholesky) = factor.L

function _walk_start(score, vm, source, max_init_attempts)
    return _mh_start(max_init_attempts, "log density") do i
        candidate = i == 1 ? vm.sample : vector_parameters(vm, source)
        return score(candidate)
    end
end

function _walk_density(logp, x)
    all(isfinite, x) || return -Inf
    density = logp(x)
    density < Inf || throw(DomainError(density, "Expected finite log density or -Inf"))
    return density
end

function _propose!(proposal, x, L, noise)
    mul!(proposal, L, noise)
    proposal .+= x
    return proposal
end

function _walk_step!(algorithm, rng, log_density, x, density, L, proposal, noise)
    Random.randn!(rng, noise.first)
    _propose!(proposal, x, L, noise.first)
    first = _walk_density(log_density, proposal)
    log_alpha = min(0, first - density)
    log(rand(rng)) < log_alpha && return first, 1, log_alpha
    if algorithm isa _DRAM
        Random.randn!(rng, noise.retry)
        noise.retry .*= algorithm.second_scale
        _propose!(proposal, x, L, noise.retry)
        second = _walk_density(log_density, proposal)
        log_alpha2 = _delayed_log_acceptance(density, first, second, log_alpha, noise)
        log(rand(rng)) < log_alpha2 && return second, 2, log_alpha
    end
    return density, 0, log_alpha
end

_walk_stats(algorithm, log_density, stage) = (; accepted=stage != 0, log_density)

_adapt_walk!(::Nothing, factor, x, noise, log_alpha, i, last) = factor

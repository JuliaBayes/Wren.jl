function _walk_chain(backend::Module, alg, source, vm, chain, options)
    (; niters, warmup, step_size, track, max_init_attempts) = options
    logp = backend._device_log_density(vm)
    score = backend._device_compile(logp, backend._device_array(vm.sample))
    (x, density, initial), ll = _walk_start(vm, source, max_init_attempts) do candidate
        all(isfinite, candidate) || return nothing, -Inf
        point = backend._device_array(candidate)
        score_device = score(point)
        value = backend._to_host(score_device)
        value < Inf || throw(DomainError(value, "Expected finite log density or -Inf"))
        return (point, backend._device_scalar(score_device), candidate), value
    end

    step, scale, variance = _walk_scales(alg, initial, step_size)
    factor = backend._device_array(_device_walk_factor(alg, step, vm.dimension))
    rng = backend._device_rng(source.source.rng)
    invalid = backend._device_scalar(false)
    if warmup > 0
        adapt = _walk_adaptation(alg, initial, scale, variance)
        adaptation = _device_adaptation(backend, adapt)
        state = (; rng, x, density, factor, adaptation, invalid)
        tune = (s, i) -> _device_walk_step(backend, alg, logp, s, i, warmup)
        state, _ = _device_mh_phase(backend, tune, state, nothing, warmup, chain, "Warmup")
        (; rng, x, density, factor, invalid) = state
    end

    history = map(v -> backend._device_history(v, niters), (initial, ll, 0))
    state = (; rng, x, density, factor, adaptation=nothing, invalid)
    sample = (s, i) -> _device_walk_step(backend, alg, logp, s, i, 0)
    final, history =
        _device_mh_phase(backend, sample, state, history, niters, chain, "Sampling")
    backend._to_host(final.invalid) && throw(
        DomainError(NaN, "Expected finite log density or -Inf and finite proposal factor"),
    )
    positions, scores, stages = map(Array, history)
    results = Vector{ModelResult}(undef, niters)
    for i in 1:niters
        results[i] =
            i == 1 || stages[i] != 0 ? simulate(vm, positions[:, i]; track) : results[i-1]
    end
    return results, _walk_stats.(Ref(alg), scores, stages)
end

_device_walk_factor(alg, step, d) = Matrix(Diagonal(fill(step, d)))
_device_walk_factor(::Val{:rwm}, step, d) = fill(step, d)
_device_adaptation(backend, adapt) = adapt

_device_proposal(x, factor::AbstractMatrix, noise) = x + factor * noise
_device_proposal(x, factor::AbstractVector, noise) = x .+ factor .* noise

function _device_walk_score(logp, x)
    density = logp(x)
    return ifelse(all(isfinite, x), density, oftype(density, -Inf))
end

function _device_walk_step(backend, alg, logp, state, i, warmup)
    (; rng, x, density, factor, adaptation, invalid) = state
    noise = Random.randn(rng, eltype(x), length(x))
    proposal = _device_proposal(x, factor, noise)
    proposed = _device_walk_score(logp, proposal)
    log_alpha = min(0, proposed - density)
    accepted = log(rand(rng)) < log_alpha
    invalid |= !(proposed < Inf)
    if alg isa _DRAM
        first = (; proposal, density=proposed, noise, log_alpha)
        current = (; x, density, factor)
        args = (rng, logp, current, first)
        retry = Base.Fix1(_device_dram_retry, eltype(x)(alg.second_scale))
        proposal, proposed, stage, bad =
            backend._device_if(_device_dram_first, retry, accepted, args...)
        invalid |= bad
    else
        stage = ifelse(accepted, 1, 0)
    end

    x = ifelse.(stage != 0, proposal, x)
    density = ifelse(stage != 0, proposed, density)
    if warmup > 0
        move = (; noise, log_alpha)
        factor, adaptation =
            _device_adapt_walk(backend, adaptation, factor, x, move, i, i == warmup)
        invalid |= !all(isfinite, factor)
    end
    sample = warmup > 0 ? nothing : (x, density, stage)
    return (; rng, x, density, factor, adaptation, invalid), sample
end

_device_adapt_walk(backend, ::Nothing, factor, x, move, i, last) = factor, nothing

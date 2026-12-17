using Random: Xoshiro

_mh_chains(f, model::Model, args...; kwargs...) =
    _mh_chains(f, Random.default_rng(), model, args...; kwargs...)

function _mh_chains(
    f,
    rng::Random.AbstractRNG,
    model::Model,
    niters::Integer,
    nchains::Integer=1;
    progress::ProgressSpec=true,
    track=AllQuantities(),
    max_init_attempts::Integer=1000,
    with_reactant::Bool=false,
)
    niters > 0 || throw(ArgumentError("niters must be positive"))
    nchains > 0 || throw(ArgumentError("nchains must be positive"))
    max_init_attempts > 0 || throw(ArgumentError("max_init_attempts must be positive"))
    backend = _mh_backend(with_reactant)
    options = (; niters, max_init_attempts, track=WrenCore.to_tq_spec(track))
    seeds = rand(rng, UInt64, nchains)
    backends = progress_backends(progress)
    outputs = with_progress(backends, "Sampling $(model.name)", nchains) do run
        tasks = @sync map(1:nchains) do j
            Threads.@spawn begin
                chain = run === nothing ? nothing : chain_at(run, j)
                local_model = WrenCore._copy_for_thread(model)
                f(backend, Xoshiro(seeds[j]), local_model, chain, options)
            end
        end
        fetch.(tasks)
    end
    return stack(first.(outputs)), stack(last.(outputs))
end

function _mh_start(draw, max_init_attempts, quantity)
    for i in 1:max_init_attempts
        state, density = draw(i)
        isfinite(density) && return state, density
    end
    throw(ArgumentError("No finite $quantity after $max_init_attempts prior draws"))
end

function _mh_phase(f, chain, label, n, args...)
    chain === nothing && return f(nothing, args...)
    phase = open_phase!(chain, label, Determinate(n))
    try
        return f(phase, args...)
    finally
        close_phase!(phase)
    end
end

function _mh_backend(with_reactant::Bool)
    with_reactant || return nothing
    backend = Base.get_extension(WrenCore, :WrenCoreReactantExt)
    backend === nothing &&
        throw(ArgumentError("Load Reactant and Enzyme before setting with_reactant=true"))
    return backend
end

function _device_mh_phase(backend, step, state, history, n, chain, label)
    scalar = backend._device_scalar
    return _mh_phase(chain, label, n, state, history) do phase, state, history
        batch_size = phase === nothing ? n : min(n, max(32, cld(n, 100)))
        args = (step, state, history, scalar(batch_size), scalar(0))
        scan = backend._device_compile(backend._device_scan, args...)
        for offset in 0:batch_size:(n-1)
            count = min(batch_size, n - offset)
            state, history = scan(step, state, history, scalar(count), scalar(offset))
            phase === nothing && continue
            backend._device_wait(state)
            advance!(phase, offset + count)
        end
        return state, history
    end
end

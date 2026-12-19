using Random: Random
using MCMCProgress:
    MCMCProgress, TermBackend, ProgressLoggingBackend, PlainTextBackend, AbstractBackend
using ProgressLogging: ProgressLogging
using TerminalLoggers: TerminalLoggers
using Term: Term

const BackendTuple = Tuple{Vararg{AbstractBackend}}
const ProgressSpec = Union{Bool,AbstractBackend,Tuple{Vararg{AbstractBackend}}}

# After Wren is loaded, GLOBAL_PROGRESS is `nothing` to signal an "unset" state.
# We cannot use `detect_backend` because `const` are evaluated during precompilation
# where e.g. `PlutoRunner` won't be defined yet.
const GLOBAL_PROGRESS = Ref{Union{Nothing,BackendTuple}}(nothing)

"""
    set_progress_backend!(backend::AbstractBackend)

Change the default progress backend in this session.

In Pluto and VSCode, this will be `ProgressLoggingBackend`, in IJulia or when `stdout`
isn't a terminal it will be `PlainTextBackend`, and otherwise `TermBackend`.

You can still override the session default by passing a backend directly to the `progress`
keyword of `nuts` or `prior`.

See also: [`reset_progress_backend!`](@ref), [`disable_progress_backend!`](@ref)
"""
set_progress_backend!(backend::AbstractBackend) = set_progress_backend!((backend,))
function set_progress_backend!(backends::BackendTuple)
    GLOBAL_PROGRESS[] = backends
    return nothing
end

"""
    reset_progress_backend!(backend::AbstractBackend)

Reset the currently set default progress display to the session default.

See also: [`set_progress_backend!`](@ref), [`disable_progress_backend!`](@ref)
"""
function reset_progress_backend!()
    GLOBAL_PROGRESS[] = detect_backend()
    return nothing
end

"""
    disable_progress_backend!(backend::AbstractBackend)

Disable all progress displays in this session.

See also: [`set_progress_backend!`](@ref), [`reset_progress_backend!`](@ref)
"""
disable_progress_backend!() = set_progress_backend!(())

function detect_backend()
    if isdefined(Main, :PlutoRunner) || isdefined(Main, :VSCodeServer)
        return (ProgressLoggingBackend(),)
    elseif isdefined(Main, :IJulia) || !(stdout isa Base.TTY)
        return (PlainTextBackend(),)
    else
        return (TermBackend(),)
    end
end

function progress_backends(progress::Bool)
    progress || return ()
    GLOBAL_PROGRESS[] === nothing && return detect_backend()
    return progress_backends(GLOBAL_PROGRESS[])
end
progress_backends(backend::AbstractBackend) = (backend,)
progress_backends(backends::BackendTuple) = backends

function with_progress(f, backends::Tuple, label::AbstractString, nchains::Integer)
    isempty(backends) && return f(nothing)
    # The refresh task must not change the chains' random streams.
    caller_rng = copy(Random.TaskLocalRNG())
    return MCMCProgress.progress(; label, nchains, backend=backends) do run
        copy!(Random.TaskLocalRNG(), caller_rng)
        return f(run)
    end
end

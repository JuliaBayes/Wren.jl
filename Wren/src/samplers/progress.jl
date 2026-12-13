using Random: Random
using MCMCProgress:
    MCMCProgress, TermBackend, ProgressLoggingBackend, PlainTextBackend, AbstractBackend
using ProgressLogging: ProgressLogging
using TerminalLoggers: TerminalLoggers
using Term: Term

const ProgressSpec = Union{Bool,AbstractBackend,Tuple{Vararg{AbstractBackend}}}

const GLOBAL_PROGRESS = Ref{ProgressSpec}(true)

"""
    set_backend!(progress::Union{Bool,AbstractBackend,Tuple{Vararg{AbstractBackend}}})

Set the default progress display for this session.

To restore the default in the current environment, use `set_backend!(true)`.
In Pluto and VSCode, this will be `ProgressLoggingBackend`, in IJulia or when `stdout`
isn't a terminal it will be `PlainTextBackend`, and otherwise `TermBackend`.

To turn off progress displays, use `set_backend!(false)`.

To override the session default, pass a backend directly to the `progress` keyword of
`nuts` or `prior`.
"""
function set_backend!(progress::ProgressSpec)
    GLOBAL_PROGRESS[] = progress
    return nothing
end

function detect_backend()
    if isdefined(Main, :PlutoRunner) || isdefined(Main, :VSCodeServer)
        return ProgressLoggingBackend()
    elseif isdefined(Main, :IJulia) || !(stdout isa Base.TTY)
        return PlainTextBackend()
    else
        return TermBackend()
    end
end

function progress_backends(progress::Bool)
    progress || return ()
    global_progress = GLOBAL_PROGRESS[]
    global_progress === true && return (detect_backend(),)
    return progress_backends(global_progress)
end
progress_backends(backend::AbstractBackend) = (backend,)
progress_backends(backends::Tuple{Vararg{AbstractBackend}}) = backends

function with_progress(f, backends::Tuple, label::AbstractString, nchains::Integer)
    isempty(backends) && return f(nothing)
    # The refresh task must not change the chains' random streams.
    caller_rng = copy(Random.TaskLocalRNG())
    return MCMCProgress.progress(; label, nchains, backend=backends) do run
        copy!(Random.TaskLocalRNG(), caller_rng)
        return f(run)
    end
end

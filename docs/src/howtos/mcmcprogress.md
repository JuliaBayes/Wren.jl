# [Displaying MCMC progress](@id mcmc-progress)

Despite our best efforts to make Wren as fast as possible, sampling will still take long enough for you to experience the progress bars from [MCMCProgress.jl](https://juliabayes.org/MCMCProgress.jl/stable/).
Since Wren re-exports the relevant parts of MCMCProgress, you will not have to import anything to use the features explained below.

The goal of this short guide is to walk you through the different ways you can configure how sampling progress is displayed.

## Progress display backends

There are several different backends to display MCMC sampling progress.
Each of them has its own "niche"—a backend might look great in the terminal, but not work well in Pluto—and acts as the default in one of the environments you might be running Wren in.

`TermBackend` will be your default backend if you're using a terminal while sampling with `nuts` or `prior`.
Built on [Term.jl](https://fedeclaudi.github.io/Term.jl/stable/), it is the most visually featureful of the available backends, but also the backend that's least tested across different platforms.

```@raw html
<script src="https://asciinema.org/a/0wFbaaauLf30DhrE.js" id="asciicast-0wFbaaauLf30DhrE" async="true"></script>
```

`ProgressLoggingBackend` is the default backend for environments that provide their own progress loggers (like Pluto or VSCode).
This backend is more widely tested and robust than `TermBackend`, but slightly less fancy:

```@raw html
<script src="https://asciinema.org/a/fNKy0Ph9sTc7Y2bg.js" id="asciicast-fNKy0Ph9sTc7Y2bg" async="true"></script>
```

Finally, `PlainTextBackend` is the default backend in non-TTY environment (like on CI, or if stdout has been redirected to a file, as would be the case on a HPC cluster with a job scheduler).
Like the name suggests, it simply prints text updates:

```@raw html
<script src="https://asciinema.org/a/UXqLQ4VRJbe9jDA8.js" id="asciicast-UXqLQ4VRJbe9jDA8" async="true"></script>
```

## Picking different progress backends

If you want to change the progress display for a single sampling run, you can do so by passing any of the above backends to the `progress` keyword argument of `nuts` or `prior`.

You can also pass either `true` or `false` to `progress`: `true` resolves to the default backend for your current environment, and `false` skips progress displays.

It is also possible to change the progress display for all MCMC runs in the current session via `set_progress_backend!()`.
Should you want to disable progress for the current session, there is `disable_progress_backend!()`, and to return back to the environment's default, use `reset_progress_backend!()`.

## Multiple progress backends

It's possible to pass multiple backends in a tuple `(TermBackend(), PlainTextBackend())` to sample with multiple progress displays.
This works for both the `progress` keyword argument in `nuts` and `prior`, as well as `set_progress_backend!`.

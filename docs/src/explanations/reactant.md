# [Working with Reactant](@id reactant)

[Reactant.jl](https://enzymead.github.io/Reactant.jl/stable/) is a Julia package which compiles Julia code into lower-level representations (MLIR and XLA) that can be run on accelerators like GPUs, often with very significant speedups.

One of the core design goals of Wren is to be maximally compatible with Reactant.
We acknowledge that this can be difficult: Reactant itself is a very ambitious project, and still has some rough edges.
Furthermore, Wren models can contain almost arbitrary code, and in general it is not Wren's responsibility to ensure that all of this code is compatible with Reactant.
And finally, Wren itself is just not perfect!
There are still many things that we haven't worked out ourselves.

However, at the same time, we strongly believe that this will help to push the Julia ecosystem forward and make Reactant work better for everybody.
To this end, we ask you to please [report any issues](https://github.com/JuliaBayes/Wren.jl/issues) you encounter when using Wren with Reactant.
We can help to minimise issues, file them upstream, and in some cases even fix them.

Let's start by defining the eight-schools model again:

```@example reactant
using Wren, Wren.Dists, Reactant

y = [28, 8, -3, 7, -1, 1, 18, 12]
sigma = [15, 10, 16, 11, 9, 11, 10, 18]
J = 8

@wren function eight_schools(y, sigma, J)
    mu ~ Normal(0, 5)
    tau ~ HalfCauchy(0, 5)
    theta ~ MvNormalScale(fill(mu, J), tau * I)
    @batch for i in 1:J
        @observe y[i] ~ Normal(theta[i], sigma[i])
    end
    return (mu=mu, tau=tau)
end

model = eight_schools(y, sigma, J)
```

## Making models Reactant-compatible

Before we talk about how to actually run this with Reactant, we first discuss some prerequisites for making Wren models Reactant-compatible.

### Distributions

First of all, Reactant *will* run into many problems if you attempt to use distributions from Distributions.jl.
There are many reasons for this, but the main one is that Reactant's tracing mechanism requires that functions accept subtypes of `Number`, and virtually all functions in Distributions require `Real` arguments.

The creation of [the `Wren.Dists` module](@ref wrendists) was almost completely motivated by this.
To make Wren models compatible with Reactant, we recommend that you use Wren's built-in distributions as far as possible.
If there isn't a distribution you need, do feel free to [open an issue or a pull request](https://github.com/JuliaBayes/Wren.jl)!

### Control flow and loops

Reactant provides a `@trace` macro which can be applied to both conditionals and loops.
This can be used inside Wren models to ensure that Reactant is aware of this control flow.

```julia
@wren function conditional()
    x ~ Normal()
    @trace if x > 0
        y ~ Normal(1, 1)
    else
        y ~ Normal(-1, 1)
    end
end
```

Briefly speaking, Reactant works by _tracing_ the execution of the model one time.
This means that if you write a naive `if x > 0 ... else ... end` block, Reactant will only ever see the branch that got taken, which in turn depends on the value of `x` that was sampled.
If you then rerun the model with a different value of `x`, Reactant will still run the same branch as before, even though that branch may no longer be valid.

The same is true for loops: annotating a loop with `@trace` ensures that Reactant is aware of the loop and can handle it correctly.

```julia
@wren function loop(y)
    x ~ Normal()
    @allowscalar @trace for i in 1:10
        @observe y[i] ~ Normal(x, 1)
    end
end
```

**Note that, in addition to the correctness considerations, marking a for-loop with `@trace` can also significantly reduce Reactant compile times.**
The reason for this is because during tracing, Reactant will simply go through the loop multiple times, adding the body of the loop to its emitted code.
This leads to a massive amount of generated code and can lead to very long compile times, or in some cases even compilation failures.

### [`@batch for` vs `@trace for`](@id batch-vs-trace)

Given that Wren also has a `@batch` macro that can be applied to for-loops, you might well wonder: should one use `@batch for` or `@trace for`, or perhaps even both?

Firstly, note that `@batch` attempts to _vectorise_ the loop.
That is, in truth, a `@batch for` loop is not really a loop at all, but rather a single vectorised operation.
Thus, if your loop is already batched you should not also annotate it with `@trace`.

However, Wren's batching does not always work out perfectly.
Sometimes Wren will report that it can't perform the batching, and will fall back to a normal for-loop.
In such cases you should probably just remove the `@batch` annotation (as it's not gaining you anything) and replace it with `@trace`.
It's also worth pointing out that, when calling `@trace for`, Reactant is also often able to perform its own vectorisation of the loop, so you may not even need to use `@batch` at all.

On the other hand, `@trace for ... end` does not currently work with sampling statements inside the loop (though you should check back to see if [this issue](https://github.com/JuliaBayes/Wren.jl/issues/445) has been fixed).
(Observations work, though: either using `@observe x[i] ~ ...` or conditioning on `x` will be fine.)
You should probably use `@iid` or `@batch` for loops that contain sampling statements.
Also, when using `@trace` you will probably need to apply `@allowscalar` when writing statements such as `x[i] ~ ...` (see the next section).

There are almost certainly more subtleties to this, and some experimentation will still be needed, but hopefully this is a good starting point!

### `@allowscalar`

Any scalar indexing operations (i.e. `x[i]`, where `i` is a single index), or any functions that call these, must be annotated with `@allowscalar` in order to be compatible with Reactant.
Wren does not do this for you; it is essentially up to the user to annotate relevant parts of the model themselves.

If you want to unconditionally wrap the entire model in `@allowscalar`, you can do so with a `begin ... end` block:

```julia
@wren function model(...)
    @allowscalar begin
        # model contents go here
    end
end
```

In general, for performance, it is often better to have as few `@allowscalar` annotations as possible.
For example, you should annotate one entire for-loop instead of each individual indexing operation inside the loop.

!!! note "Enzyme and `@allowscalar`"

    Note that, unfortunately, adding `@allowscalar` to the model causes Enzyme to fail when differentiating it.
    (This refers to 'normal', non-Reactant, differentiation with Enzyme; *not* the Enzyme-within-Reactant.)
    Consequently, if you want to use both normal Enzyme and Reactant with the same model, you will need to make sure that it does not need `@allowscalar` annotations, or otherwise make two versions of the model.

    This is fundamentally an upstream issue, but we have [some plans to allow users to work around it](https://github.com/JuliaBayes/Wren.jl/issues/447).

## Using Reactant with Wren

There are two main ways to run models using Reactant:

 1. By directly using `Reactant.@compile`.
    This is essentially the most flexible form of model evaluation.
    You can use this to e.g. sample from the prior, calculate log-densities, and so on.

 2. Via the `VecModel` interface, which provides a LogDensityProblems.jl-compatible interface which can be used with samplers like NUTS.
    This is simpler to use but is more restrictive.

### Direct `@compile`

We'll demonstrate here how to accelerate `simulate(model, rng)` using Reactant.
Broadly speaking, we're going to use Reactant's `@compile` macro to get a faster, compiled, version of the `simulate` function.

The first step is to (optionally) convert the arguments `model` and `rng` into versions that are tracked by Reactant.
For most arguments, you can do this by calling `Reactant.to_rarray` on them.
This conversion is actually *not* mandatory.
The key question is whether or not you want to use the compiled function with a new value for that argument.

In the case of models, it can often be argued that you don't want to evaluate the compiled function with a different model; as long as you're careful to never do so, you can skip this conversion.
Indeed, **in general we recommend that you do not convert Wren models with `to_rarray`, and instead always treat the compiled functions as being specific to one instantiated model**.
If you want to evaluate the compiled function with a different model, you should create a new compiled function for that model.

For the RNG, though, we might very well want to substitute in a different RNG seed sometimes, so we will convert it.

```@example reactant
using Random: MersenneTwister

rng_rx = Reactant.to_rarray(MersenneTwister(468))
```

Once we've prepared our arguments, we want to call `Reactant.@compile` on the function, applied to the (perhaps) tracked arguments.

```@example reactant
simulate_rx = Reactant.@compile simulate(model, rng_rx)
```

Then, we can run the new compiled function on the (perhaps) tracked arguments:

```@example reactant
result = simulate_rx(model, rng_rx)
```

We can then extract our results using the usual helper functions:

```@example reactant
parameters(result)[@vn(theta)]
```

These can be converted back into normal Julia types using `Array(...)` in the case of arrays, or `Float64(...)` in the case of scalars.

**There are *many* subtleties involved in this and if you are new to using Reactant we really recommend that you approach this carefully.**

  - **The effect of tracking arguments.**
    In the workflow above we converted the RNG but not the model.
    This means that we can reuse `simulate_rx` with a different RNG:

    ```@example reactant
    simulate_rx(model, Reactant.to_rarray(MersenneTwister(123)))
    ```

    but if we try to use a different model (i.e. not `eight_schools`), Reactant will throw an error.

    If anything, that's actually the more 'protective' failure mode.
    If you use the same model but with different values inside it (e.g. `eight_schools` but called with different arguments, conditioned values), Reactant will just ignore them and use the values that were present when it was compiled.
    This is completely consistent with the design of Reactant, but it can be confusing if you don't know about it.

  - **Performance.**
    Even though we shouldn't _need_ to call `to_rarray` on the Wren model, sometimes you might find that _not_ tracking the Wren model can lead to performance problems.

    For example, [this issue](https://github.com/EnzymeAD/Reactant.jl/issues/3195) demonstrates a matrix multiplication where not tracking the arguments leads to dramatically worse compilation.
    In such cases, you might want to call `to_rarray` on the model _anyway_.
    If you only want to track specific arguments to the model, you can call `to_rarray` on them before constructing the model from them.

  - **RNG handling.**
    In this case, we were careful to explicitly add the RNG to the compiled function call.
    We can also run `@compile simulate(model)` without the RNG argument, in which case Wren defaults to `Random.default_rng()`.

    However, the value of the resulting RNG will be baked into the compiled function, meaning that each time we run the compiled function, it will give the same value.

    ```@example reactant
    simulate_no_rng_rx = @compile simulate(model)
    logjoint(simulate_no_rng_rx(model)) == logjoint(simulate_no_rng_rx(model))
    ```

    This is different from the behaviour outside of Reactant, where each call to `simulate(model)` will return a different result!

  - **Tracking scalars.**
    When you call `to_rarray` on a value that contains a scalar (e.g. a `Float64` or an `Int`), if you want the scalar to also be tracked, you need to pass `track_numbers=true` to `to_rarray`.

    Here's an example where we compile `logjoint(model, vnt)` for a very simple model.
    In this case, we might like to reuse the compiled function with different `vnt` parameter inputs, so we do want to call `to_rarray` on the `vnt` argument.
    However, following the guidelines above, we don't call `to_rarray` on the model.

    ```@example reactant
    @wren function simple()
        x ~ Normal()
    end
    model = simple()
    params_rx = Reactant.to_rarray(VarNamedTuple(x=0.5))
    
    logjoint_rx = @compile logjoint(model, params_rx)
    logjoint_rx(model, params_rx)
    ```

    We see that if we now pass a different `vnt` argument, the log-joint doesn't change:

    ```@example reactant
    params2_rx = Reactant.to_rarray(VarNamedTuple(x=1.0))
    logjoint_rx(model, params2_rx)
    ```

    The reason is because `x` here is a scalar, but we didn't enable `track_numbers=true`, meaning that `x` was essentially untracked.

    If we recompile the function with this, it should now behave correctly:

    ```@example reactant
    params_rx = Reactant.to_rarray(VarNamedTuple(x=0.5), track_numbers=true)
    params2_rx = Reactant.to_rarray(VarNamedTuple(x=1.0), track_numbers=true)
    logjoint_rx = @compile logjoint(model, params_rx)
    
    # Should be false, indicating that we are now correctly tracking the scalar value `x`.
    logjoint_rx(model, params_rx) == logjoint_rx(model, params2_rx)
    ```

!!! note "Why do we recommend not calling `to_rarray` on the model?"

    Given that _not_ tracking the model can silently lead to 'incorrect' behaviour, you might wonder why we recommend not calling `to_rarray` on the model.
    There are a couple of reasons for this:

     1. Often calling `to_rarray(model; track_numbers=true)` will lead to compilation failures.
        (Try it with the eight-schools model above, it will almost certainly break.)
        It's a much simpler rule of thumb to just _not_ call it at all, and make sure to only use the compiled function with the same model, as opposed to trying to call it, and then rowing back when it breaks.

     2. It's really unlikely that users want to call `@compile` on a model once and then reuse it with a different model.
        Indeed a far more likely scenario is that a _sampler_ wants to compile the model evaluation, and then reuse it with different parameter values.
        But within a single sampling run, you're approximately never going to have different models, so the 'silently reusing old values' is not really a problem in practice.

    One could argue that `@compile` takes a long time to run on a new model, but that's not totally true; it's usually the very first `@compile` in a Julia session that takes the longest time.
    Compiling a second model is likely to be much faster.

### [`VecModel` interface](@id reactant-vecmodel)

Although the direct `@compile` approach is very powerful, it can also be tricky to use (as evidenced by all the information above!).

To make things simpler, Wren allows you to also create a `VecModel`, i.e. linearised model, which uses Reactant for its log-density and gradient evaluations.
Because this struct obeys the LogDensityProblems.jl interface, this does still allow for compatibility with a wide range of packages that expect this interface!

!!! note "NUTS"

    In particular, you can use Reactant with Wren's [`nuts`](@ref) sampler (which uses DynamicHMC under the hood).
    To do so, just call `nuts(model, ...; adtype=REACTANT_AD)`; the rest will be handled for you.
    (But please *do* read the 'limitations' section below.)

To enable Reactant, you have to pass `lp=WithReactant()` to compile the log-density, and an `AutoReactant{<:AutoEnzyme}` as the `lp_and_grad` argument to compile the log-density together with its gradient.
Wren exports `REACTANT_AD` which is a convenient shorthand for `AutoReactant(DEFAULT_AD)`.
Note that the first compilation can take a while as Reactant has to trace the model execution and generate code.

```@example reactant
vm = VecModel(model; lp=WithReactant(), lp_and_grad=REACTANT_AD)
```

If you got this far, you should be able to call both `lp` and `lp_and_grad` on the `VecModel` object, with both being Reactant-compiled.

```@example reactant
p = vector_parameters(vm)  # Draw random sample
res1 = lp_and_grad(vm, p)  # Evaluate log density and gradient with Reactant
```

It's possible that you may only want to compile either the log-density, or its gradient, but not both.
In such a situation you can pass `nothing` for the argument you don't want to compile.

!!! note "LogDensityProblems.jl"

    The equivalent LogDensityProblems.jl interface functions also work the same way, so you can pass this Reactant-enabled `VecModel` object to any package that expects a LogDensityProblems.jl interface.

When using Reactant we recommend that you check the results against a non-Reactant implementation, to make sure that the results are consistent.

```@example reactant
vm_base = VecModel(model; lp_and_grad=DEFAULT_AD) # For comparison.
res2 = lp_and_grad(vm_base, p)
(res1[1] ≈ res2[1], res1[2] ≈ res2[2])
```

As you can see, nothing in this requires you to call `@compile` or to worry about tracked arguments; Wren handles all of this for you.

## Limitations of the `VecModel` approach

The `VecModel` approach to Reactant acceleration above is very convenient, but in the process of abstracting complexity away from the user, Wren *does* make some opinionated choices which we detail here.

### Host / device transfer

Reactant works by compiling the model evaluation function into XLA code which is then executed on a *device* (such as a GPU; or if you are running this locally, maybe a different part of your CPU).
However, before it can execute this code, it has to transfer the input arguments from the *host* (your CPU) to the device.
Furthermore, once it has finished evaluating this model, it has to transfer the results back from the device to the host.
(In the `@compile` example above, this happens in the final `Array(...)` or `Float64(...)` conversion step.)

The implementation of `lp` and `lp_and_grad` above encompasses all of these steps (i.e., `lp` takes a host array, transfers it to the device, evaluates the model on the device, and then transfers the float result back to the host).
This transfer can be quite expensive, and can **easily** dominate the time taken to evaluate a small model.
Eight-schools firmly falls into the small-model category:

!!! note "Using `@bmodel` with Reactant"

    When benchmarking Reactant with `@bmodel` you will need to pass `lp=WithReactant()`, otherwise it will benchmark the normal, uncompiled log-density.

```@example reactant
@bmodel model lp=WithReactant() lp_and_grad=REACTANT_AD # With Reactant.
```

```@example reactant
@bmodel model DEFAULT_AD # No Reactant
```

This means that in Wren's current state, Reactant is likely to be most useful for *large* models, such as those with large datasets / likelihood terms, where the fixed cost of transferring the data is small in comparison to the cost of evaluating the model.

It should be emphasised that this is not a fundamental limitation of Reactant.
Instead, it is a choice that is made in Wren in order to abstract away these details of host/device transfer from the user.
We would *very much like to change this in the future*, and allow `VecModel` to use device arrays as inputs and outputs.
The difficulty with this is that everything else that the `VecModel` slots into, such as a HMC or NUTS sampler, needs to be converted into a form that is also compatible with Reactant.
At present, to the best of our knowledge, we don't really have that available to us.

(Conceptually, what we would like to have is something like [the 'iterative NUTS' procedure developed for NumPyro](https://github.com/pyro-ppl/numpyro/wiki/Iterative-NUTS).
That is more or less the same thing as having a Reactant-compatible NUTS sampler, but for JAX instead of Reactant.)

### Calling `to_rarray`

In principle, as described in the `@compile` section, you shouldn't need to call `to_rarray` on the Wren model or its arguments, because the model object inside a `VecModel` is never going to change.
Unfortunately, at the present moment there are a handful of issues which cause Reactant to grind to a halt when performing matrix multiplications with untraced arrays.
(See the 'performance' bullet point in the `@compile` section above.)
Consequently, the `VecModel` interface currently unconditionally calls `to_rarray` on the model's arguments and conditioned values, which is not semantically the correct thing to do.
In contrast, the `@compile` approach allows you to choose for yourself.

It is our hope that these can be fixed soon, which will allow us to remove this unconditional `to_rarray` call and potentially improve performance.

## Troubleshooting

We hope to tabulate common issues when using Wren with Reactant here.
[You can help by telling us about issues you run into!](https://github.com/JuliaBayes/Wren.jl/issues)

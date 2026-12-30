# [Working with Enzyme](@id enzyme)

The Julia ecosystem has had (infamously) [a number of automatic differentiation packages](https://juliadiff.org/), each with their own tradeoffs.
Wren adopts a _partly_ opinionated approach to AD.
All (sensible) AD backends are supported via [DifferentiationInterface.jl](https://juliadiff.org/DifferentiationInterface.jl/DifferentiationInterface), so the user can choose their preferred backend.

However, at the same time, Wren also tries very hard to make it possible for you to use reverse-mode Enzyme as _the_ backend.
This is based on the fact that reverse Enzyme is the fastest AD backend across a wide range of problems (see, e.g., [the benchmarks on Turing.jl](https://juliabayes.org/ADTests/); we hope to have similar comparisons on Wren soon).

At the same time, we recognise that Enzyme can be difficult to use and still has a number of edge cases.
Wren does its best to make this experience as seamless as possible for users.
However, it is **greatly** appreciated if you [help us by reporting cases](https://github.com/JuliaBayes/Wren.jl/issues) where Enzyme fails to work.
We can (usually) help with minimising bugs and filing issues upstream, which will not only help you but also everyone else who uses Enzyme!

!!! warning "Internal fields and functions"

    Many of the functions and fields described in this page are internal and not part of Wren's API.

    In general, this entire page is purely for illustrative / didactic purposes.
    Wren does not formally guarantee that any of these optimisations happen; of course we try to make things as performant as possible, but exactly _how_ we do this is not meant to be something that the user can inspect or otherwise rely on programmatically.

## Runtime activity

Wren does not _generally_ require you to enable runtime activity when using Enzyme.
Thus, you can simply use `DEFAULT_AD` (an alias for `AutoEnzyme(; mode=Reverse)`) as the adtype when e.g. [sampling with NUTS](@ref nuts), or [constructing a `VecModel`](@ref vectorisation).

However, depending on how the model is written, sometimes Enzyme detects that it is necessary to use runtime activity.
If you are familiar with Enzyme, you will know that this usually causes an error to be thrown.
**However, Wren will, by default, detect such situations and automatically enable runtime activity for you**.
Note that even with runtime activity enabled, Enzyme still tends to be the fastest AD backend, so you do not really need to be concerned about this.

This behaviour can be controlled via the function `WrenCore.set_auto_runtime_activity!`:

```@docs
WrenCore.set_auto_runtime_activity!
```

### When exactly is runtime activity required?

You usually don't need to worry about this, since Wren will enable runtime activity for you when it is needed.
However, if you want to understand why a particular model needs it (or avoid it), read on.

Let's first write a short function to check whether a model requires runtime activity:

```@example enzyme-rta
using WrenCore, Enzyme

# Wren enables runtime activity automatically when it is needed, so we just
# check whether the resulting VecModel's adtype has it turned on.
function needs_runtime_activity(model)
    vm = VecModel(model; lp_and_grad=DEFAULT_AD)
    return Enzyme.runtime_activity(vm.lp_and_grad_prep.adtype.mode)
end
```

To differentiate a function, Enzyme needs to know, for every piece of memory, whether it can contain differentiable data.
If it can, Enzyme gives it a _shadow_, which is where its gradient is accumulated.
Wren always passes model arguments to Enzyme as `Enzyme.Const`, which means that they do not have a shadow.

Runtime activity is required when Enzyme cannot work out _statically_ (i.e., at compile time) whether some piece of memory needs a shadow or not.
In Wren models, the most common way for this to happen is for a struct (usually a distribution) to contain both:

  - an array that was passed in as a model argument (i.e. known `Const`), and
  - another array that Enzyme cannot prove to be constant.

Differentiable data, i.e., random variables in the model (or anything computed from them), certainly falls into the second category.
However, arrays that are allocated inside the model, such as `zeros(4)`, can also fall into this category, even if their contents never depend on the model parameters.

Now consider, for example, the following model:

```@example enzyme-rta
using WrenDists

@wren function f_rta(sigma, y)
    m ~ MvNormalScale(zeros(4), I)
    @observe y ~ MvNormalScale(m, Diagonal(sigma))
end
```

Here, the struct `MvNormalScale(m, Diagonal(sigma))` contains both a model argument (`sigma`) and differentiable data (`m`).

```@example enzyme-rta
needs_runtime_activity(f_rta(rand(4), randn(4)))
```

Perhaps more surprisingly, this next model can also require runtime activity, even though its `MvNormalScale` distribution does not contain differentiable data:

```@example enzyme-rta
@wren function f_fresh(sigma)
    m ~ MvNormalScale(zeros(4), Diagonal(sigma))
end

needs_runtime_activity(f_fresh(rand(4)))
```

The culprit here is `zeros(4)`, which is freshly allocated and therefore has a shadow (as opposed to `sigma` which is a model argument and hence constant).
Bundling those into a `MvNormalScale` struct triggers the runtime activity requirement.

In the following model, runtime activity is not needed, even though `mu` is a `Const` array and `I` is created within the model.
This is because `LinearAlgebra.I` is not an array, so `mu` is the only actual array in the struct:

```@example enzyme-rta
@wren function f_with_I(mu)
    m ~ MvNormalScale(mu, I)
end

needs_runtime_activity(f_with_I(rand(4)))
```

Likewise, replacing `zeros(4)` with an array that does not allocate, such as `Zeros(4)` from [FillArrays.jl](https://github.com/JuliaArrays/FillArrays.jl) or an `SVector` from [StaticArrays.jl](https://github.com/JuliaArrays/StaticArrays.jl), will avoid the problem:

```@example enzyme-rta
using FillArrays: Zeros

@wren function f_with_Zeros(sigma)
    m ~ MvNormalScale(Zeros(4), Diagonal(sigma))
end

needs_runtime_activity(f_with_Zeros(rand(4)))
```

If the offending struct is only used as an observation distribution, then you can also [manually write out the log-likelihood and use `@addloglikelihood`](@ref addloglike) and thus avoid making the struct, but this is less expressive and will make your model less usable.

### Runtime activity vs copying

We mentioned above that Wren passes model arguments to Enzyme as `Enzyme.Const`, which means that they do not have a shadow.
However, this is only partly true.
Sometimes Wren will copy model arguments when evaluating a model with Enzyme, and a copy is a freshly allocated array, so it _will_ have a shadow.
In such cases the above analysis may not apply.

However, in general, Wren will [try to avoid copying model arguments](@ref enzyme-copy-elision).
We do this because runtime activity is usually cheaper than copying, as we will see in the next section.

If you want to circumvent this decision, you can instead copy `sigma` yourself inside the model.
Wren won't remove a copy that's explicitly written in the model.
Because of the new copy, both `m` and `Diagonal(copy(sigma))` are freshly allocated, and this model should therefore not require runtime activity:

```@example enzyme-rta
@wren function f_copy(sigma, y)
    m ~ MvNormalScale(zeros(4), I)
    @observe y ~ MvNormalScale(m, Diagonal(copy(sigma)))
end

needs_runtime_activity(f_copy(rand(4), randn(4)))
```

Conversely, the original model (without the copy) will require runtime activity:

```@example enzyme-rta
needs_runtime_activity(f_rta(rand(4), randn(4)))
```

Is the copy or the runtime activity the better solution?
We can [benchmark](@ref benchmarking) to see which is faster:

```@example enzyme-rta
sigma, y = rand(4), randn(4)

@bmodel f_copy(sigma, y) DEFAULT_AD
```

```@example enzyme-rta
using Enzyme: set_runtime_activity

@bmodel f_rta(sigma, y) AutoEnzyme(; mode=set_runtime_activity(Reverse))
```

In this case we can see that using the copy slows things down.
In general, the cost of copies will scale with the size of the arguments and can in principle get very large, whereas runtime activity roughly scales with the number of pointer operations that Enzyme is doing.
Furthermore, eliding copies also makes the primal faster (as seen above), and also reduces GC pressure.

## [Copying model arguments on evaluation](@id enzyme-copyargs)

Wren sometimes copies model arguments when evaluating models with Enzyme.

### Why do we need copies?

As discussed in the [Working with `Model`s](@ref copying-arguments) page, Wren does not copy any model arguments during model evaluation (it copies them when _creating_ the model, but not when _evaluating_ it, since the latter is usually done many more times).

This very simple rule is actually not always true: avoiding copies can, in rare cases, silently cause incorrect results with Enzyme.
Specifically, this could happen if differentiable data was written into a model argument, and then read out again.
(Outside of Enzyme, this is not a problem and the simple rule is correct.)

Consider the following model, which is only slightly modified from the previous section's to get rid of `sigma`:

```@example enzyme-copyargs
using Wren, Wren.Dists, Enzyme

@wren function no_sigma(m, y)
    m[1:4] ~ MvNormalScale(zeros(4), I)
    @observe y[1:4] ~ MvNormalScale(m[1:4], I)
end
```

The astute reader will notice that this is actually [a batched for-loop in disguise](@ref batched):

```@example enzyme-copyargs
@wren function batched(m, y)
    @batch for i in eachindex(y)
        m[i] ~ Normal(0, 1)
        @observe y[i] ~ Normal(m[i], 1)
    end
end

model = batched(randn(4), randn(4))
```

Anyway, Wren emits a model evaluation function that conceptually looks like:

```julia
function batched_eval(params, m, y)
    lp = 0.0
    m[1:4] = params[1:4]
    lp += logpdf(MvNormal(zeros(4), I), m[1:4])
    lp += logpdf(MvNormal(m[1:4], I), y[1:4])
    return lp
end
```

Notice that here `params` is differentiable, but `m` and `y` are not.
Wren marks the latter two (the model arguments) with `DI.Constant`, which then translates into `Enzyme.Const`, so the invocation of AD is morally equivalent to

```julia
Enzyme.gradient(Reverse, batched_eval, params, Const(m), Const(y))
```

Since the log-likelihood term (`y[1:4] ~ ...`) depends on `m[1:4]`, which in turn is derived from `params[1:4]`, the log-likelihood should contribute to the gradient with respect to `params`.

However, this is unfortunately lost when we write the differentiable data from `params` into the non-differentiable `m`:

```julia
m[1:4] = params[1:4]
```

Since `m` was declared as `Const`, it doesn't have a 'shadow': in other words, it doesn't have a corresponding array to store its gradients in.
Thus, even though `d(m)/d(params)` is nonzero, this fact isn't captured anywhere.
So when we reach the log-likelihood term, Enzyme has no way of 'tracking' the gradient of the log-likelihood with respect to `params`.

This behaviour is intentional in Enzyme, so there isn't an 'upstream fix' available.
Thus, when evaluating models with Enzyme, Wren will sometimes insert calls to `_dealias` at the top of the model evaluation function.
(We detect when models are being run with Enzyme using the `EvalContext` struct, which is passed as an argument to the evaluation function.)

To see which model arguments will be copied when using Enzyme, there is an internal `WrenCore._copied_args` function:

```@example enzyme-copyargs
WrenCore._copied_args(model)
```

### [Eliding copies](@id enzyme-copy-elision)

Wren attempts to save you from this performance cost by eliding copies where possible.

It does so in two ways.
Firstly, it performs some basic dataflow analysis to try to avoid copying things that definitely don't need to be copied.
Unfortunately, this is very conservative since Wren only has access to the syntax tree.
(In fact it's arguable that even this analysis is kind of pointless given the next point; however, it still exists since it's just a strict improvement over not doing it at all.)

Secondly, `reduce_copies` tries skipping one copy at a time and checks the log density and gradient at a few points.
This includes arguments of (potentially nested) submodels passed as arguments to the model.

```@example enzyme-copyargs
new_model = WrenCore.reduce_copies(model, DEFAULT_AD)
WrenCore._copied_args(new_model)
```

This costs very little time compared to Enzyme's first compilation, and so in fact when constructing a `VecModel` with Enzyme, this will be done automatically.
In particular, for this model, we will be able to elide the copy of `y`:

```@example enzyme-copyargs
vm = VecModel(model; lp_and_grad=DEFAULT_AD)
WrenCore._copied_args(vm.lp_and_grad_prep.model)
```

It should be noted that this trial-and-error approach is in principle not guaranteed to always be correct.
However, the cases where it will fail are extremely contrived.
Essentially it requires:

  - parameter-dependent control flow, i.e., `if cond(x)` where `x` is itself a random variable;
  - the control flow must have two (or more) different paths, one of which where eliding the copy causes incorrect gradients, and one where it doesn't;
  - `reduce_copies` must be unlucky enough to only hit the latter path during its trial-and-error evaluation.

In general, parameter-dependent control flow already does not work well with vectorisation, so this is pretty unlikely to cause any problems in practice.
However, if desired, the trial-and-error copy elision can be disabled with

```@example enzyme-copyargs
vm = VecModel(model; lp_and_grad=DEFAULT_AD, reduce_copies=false)
WrenCore._copied_args(vm.lp_and_grad_prep.model)
```

or even more simply by just copying the argument yourself inside the model.
If you do this, then Wren's automated analysis will most likely elide Wren's own call to `copy`, but your `copy` will be untouched, which yields exactly the desired result.

## Troubleshooting

### Records with missing fields

For arrays of records with missing fields, give the records a concrete element type:

```julia
Record = @NamedTuple{a::Union{Missing,Float64}, b::Union{Missing,Float64}}
data = Record[(a=1.0, b=missing), (a=missing, b=2.0)]
```

These immutable records contain no references to mutable objects, so Wren can copy the
array without deep copying its elements. The untyped literal
`[(a=1.0, b=missing), (a=missing, b=2.0)]` instead has an abstract `NamedTuple` element
type; Enzyme currently cannot differentiate copies of that representation.

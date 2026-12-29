---
name: submodels
description: Use when writing, changing, or reviewing Wren models that contain submodels (`a ~ submodel`), or when investigating the performance of such models.
---

# Submodels

## `a ~ submodel` assigns the parameters, not the return value

This is **different from Turing.jl**, where `a` would be the return value.

```julia
@wren function inner()
    x ~ Normal()
    z ~ Normal(x)
    return x + z
end

@wren function outer(y)
    retval = (a ~ inner())
    # `a` is a VarNamedTuple of `inner`'s parameters: use `a[@vn(x)]`, `a[@vn(z)]`
    # `retval` is `x + z`
    @observe y ~ Normal(retval)
end
```

The inner variables are always prefixed, so in `parameters(outer(1.0))` they are `@vn(a.x)` and `@vn(a.z)`.

## Prefer return values over parameters

If the parent model needs something from the submodel, `return` it from the submodel and use `retval = (a ~ submodel)`.
Avoid reading it out of `a`:

```julia
# Avoid
a ~ inner()
@observe y ~ Normal(a[@vn(x)] + a[@vn(z)])

# Prefer
retval = (a ~ inner())
@observe y ~ Normal(retval)
```

Both give the same log density.
However, if `a` is never used later in the parent, Wren skips building it when evaluating the log density.
Any later use of `a` (including `return a`) turns this off, and AD must then differentiate through the construction of `a`.

The cost is largest when the submodel has array parameters, because these get copied: expect extra allocations, and gradients that can be 2x slower or more.
With only scalar parameters there may be no measurable difference.

Reading from `a` is still correct, and is fine if you can't change the submodel.
When benchmarking, bear in mind that a model which reads from `a` does more work than one which doesn't, so some slowdown is expected and is not necessarily a bug.

## Finer details

Read `docs/src/tutorials/submodels.md`, which also covers conditioning submodels.

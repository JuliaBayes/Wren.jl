---
name: reactant
description: Use when writing, changing, or testing Wren models or code that run under Reactant (`AutoReactant`, `REACTANT_AD`, `Reactant.@compile`).
---

# Reactant

Read `docs/src/explanations/reactant.md` first, especially the sections on `@trace` and `@allowscalar`.

## Avoid Reactant internals

As far as possible, avoid writing code that depends on Reactant's internals: it is hard to understand, hard to maintain, and breaks easily.
`WrenCoreReactantExt` already has a few such overloads (e.g. `make_tracer` for Wren's own types); don't add more without asking the user.

If something fails because of a bug or missing feature in Reactant, don't work around it in Wren.
Instead, suggest that the user opens an issue on Wren or Reactant.
Fixing Wren's own code is fine.

Type piracy is strictly forbidden: never define a method where Wren owns neither the function nor any of the argument types (e.g. a Base, Plaice.jl, or VarNmaes.jl function for Reactant types).

Workarounds that just rewrite an expression (e.g. `sum(f, x)` instead of a `for` loop) are fine.
Still suggest reporting them upstream, unless Reactant intentionally doesn't support that code.

## Check for scalar indexing before saying it works

Before running Reactant code, call `allowscalar(false)` (exported by Reactant), and treat any scalar indexing warning as a failure.

In particular, this is because the Julia MCP permits scalar indexing (albeit with a warning), whereas if you run the same code on CI, it will error.
So you should always run code under the stricter settings to make sure that you don't tell the user code works when it doesn't.

## Testing

`WrenCore/test/ext/reactant.jl` has a `test_reactant(model)` helper which checks prior draws, log densities, and gradients.
It compares gradients against ForwardDiff, because Enzyme can't differentiate `@allowscalar`.

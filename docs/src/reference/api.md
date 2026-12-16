# [API reference](@id api)

```@autodocs
Modules = [Wren, WrenCore, WrenCore.Expressions]
```

```@docs
WrenCore.tracked_quantities(::WrenCore.Model, ::Wren.VNChain)
WrenCore.simulate(::WrenCore.Model, ::Wren.VNChain)
logjoint
loglikelihood
logprior
Pathfinder.pathfinder(::Model)
Pathfinder.multipathfinder(::Model, ::Integer)
ParallelMCMC.sample(::Random.AbstractRNG, ::Model, ::ParallelMALASampler, ::Integer)
```

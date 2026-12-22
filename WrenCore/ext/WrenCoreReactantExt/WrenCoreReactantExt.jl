module WrenCoreReactantExt

using ADTypes: AutoEnzyme, AutoReactant
using Enzyme: Enzyme
using Reactant: Reactant
using WrenCore: WrenCore

include("evaluation.jl")
include("vecmodel.jl")
include("batch.jl")

end # module WrenCoreReactantExt

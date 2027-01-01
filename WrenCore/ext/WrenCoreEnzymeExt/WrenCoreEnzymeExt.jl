module WrenCoreEnzymeExt

using WrenCore
using WrenCore: _docs_link, Accessors
using DifferentiationInterface: DifferentiationInterface as DI
using Enzyme: Enzyme, Reverse, Forward, set_runtime_activity
using Random: Xoshiro

include("rules.jl")
include("errors.jl")
include("lp_and_grad.jl")

end # module

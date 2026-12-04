using WrenDists
using WrenDists: logdensityof, test_dist, gradient_scenarios
import DifferentiationInterface as DI, DifferentiationInterfaceTest
using Distributions
using ForwardDiff
using ReverseDiff
using Mooncake
using Enzyme
using Plaice
using Test

const RUN_REACTANT = !Sys.iswindows()

if RUN_REACTANT
    using Pkg
    Pkg.add("Reactant")
    using Reactant
end

test_dist(
    "Geometric",
    WrenDists.Geometric(0.3),
    Distributions.Geometric(0.3);
    plaice_zero_allocs=(from_vec, from_unconstrained_vec),
    other_ad_scenarios=gradient_scenarios(
        x -> logdensityof(WrenDists.Geometric(x[1]), 3),
        [0.3],
    ),
)

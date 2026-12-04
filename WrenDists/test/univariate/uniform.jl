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
    "Uniform",
    WrenDists.Uniform(1.0, 3.0),
    Distributions.Uniform(1.0, 3.0);
    plaice_zero_allocs=(from_vec, from_unconstrained_vec),
    other_ad_scenarios=gradient_scenarios(
        x -> logdensityof(WrenDists.Uniform(x[1], x[2]), 2.0),
        [1.0, 3.0],
    ),
)

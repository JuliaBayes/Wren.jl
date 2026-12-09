using WrenDists
using WrenDists: logdensityof, test_dist, gradient_scenario
import DifferentiationInterfaceTest
using Distributions
using ForwardDiff
using ReverseDiff
using Mooncake
using Enzyme
using Plaice
using Test

const RUN_REACTANT = !Sys.iswindows()

if RUN_REACTANT
    using Reactant
end

test_dist(
    "Geometric",
    WrenDists.Geometric(0.3),
    Distributions.Geometric(0.3);
    plaice_zero_allocs=(from_vec, from_unconstrained_vec),
    other_ad_scenarios=[
        gradient_scenario(x -> logdensityof(WrenDists.Geometric(x[1]), 3), [0.3]),
    ],
)

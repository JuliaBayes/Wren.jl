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
    "Cauchy",
    WrenDists.Cauchy(1.0, 2.0),
    Distributions.Cauchy(1.0, 2.0);
    plaice_zero_allocs=(from_vec, from_unconstrained_vec),
    other_ad_scenarios=gradient_scenarios(
        x -> logdensityof(WrenDists.Cauchy(x[1], x[2]), 1.0),
        [1.0, 2.0],
    ),
)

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
    "Dirichlet",
    WrenDists.Dirichlet([2.0, 3.0, 1.0]),
    Distributions.Dirichlet([2.0, 3.0, 1.0]);
    plaice_zero_allocs=(to_vec, from_vec),
    # α != 1 to avoid xlogy(0, x) gradient disagreement across AD backends
    other_ad_scenarios=[
        gradient_scenario(
            x -> logdensityof(WrenDists.Dirichlet(x), [0.3, 0.5, 0.2]),
            [2.0, 3.0, 1.5],
        ),
    ],
)

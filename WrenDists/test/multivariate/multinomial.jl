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
    "Multinomial",
    WrenDists.Multinomial(10, [0.2, 0.3, 0.5]),
    Distributions.Multinomial(10, [0.2, 0.3, 0.5]);
    plaice_zero_allocs=(to_vec, from_vec, to_unconstrained_vec, from_unconstrained_vec),
    other_ad_scenarios=[
        gradient_scenario(
            x -> logdensityof(WrenDists.Multinomial(10, x), [2, 3, 5]),
            [0.2, 0.3, 0.5],
        ),
    ],
)

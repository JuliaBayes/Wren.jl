using WrenDists
using WrenDists: logdensityof, test_dist, ADTestCase
import DifferentiationInterface as DI
using Distributions
using ForwardDiff
using ReverseDiff
using Mooncake
using Enzyme
using Plaice
using Random: AbstractRNG
using Test

const RUN_REACTANT = !Sys.iswindows()

if RUN_REACTANT
    using Reactant
end

# Distributions doesn't have a flat distribution, so this stands in as the reference. Its
# samples are just points to check the log-density at.
struct FlatReference end
Base.rand(rng::AbstractRNG, ::FlatReference) = 10 * randn(rng)
Distributions.logpdf(::FlatReference, x) = 0.0

test_dist(
    "Flat",
    WrenDists.Flat(),
    FlatReference();
    plaice_zero_allocs=(from_vec, from_unconstrained_vec),
)

@testset "Flat: sample type" begin
    @test rand(WrenDists.Flat()) isa Float64
    @test rand(WrenDists.Flat{Float32}()) isa Float32
    @test rand(WrenDists.Flat{Float32}(), 3) isa Vector{Float32}
end

@static if RUN_REACTANT
    # https://github.com/JuliaBayes/Wren.jl/issues/451
    @testset "Flat: iid rand with Reactant" begin
        sz = (3, 4)
        d = WrenDists.Independent(WrenDists.Repeated(WrenDists.Flat(), sz))
        rng = Reactant.ReactantRNG()
        rand_rx = Reactant.@compile rand(rng, d)
        x = Array(rand_rx(rng, d))
        @test size(x) == sz
    end
end

module WrenReactantTests

@info "testing reactant.jl"

using ADTypes: AutoReactant
using Enzyme: Enzyme
using Reactant: Reactant
using Test
using WrenCore
using WrenDists
using FillArrays: Fill

@wren function reactant_model(a)
    x ~ Normal(a, 1.0)
end
@wren function reactant_submodel(inner)
    x ~ inner
end

adtype = AutoReactant(AutoEnzyme(; mode=Reverse))
vecmodel = VecModel(reactant_model(1.0), adtype; reduce_copies=true)
params = vector_parameters(vecmodel)

@testset "Reactant" begin
    @test lp(vecmodel, params) isa Float64
    logdensity, grad = lp_and_grad(vecmodel, params)
    @test logdensity isa Float64
    @test grad isa Vector{Float64}

    nested = VecModel(reactant_submodel(reactant_model(1.0)), adtype; reduce_copies=true)
    nested_logdensity, nested_grad = lp_and_grad(nested, params)
    @test nested_logdensity ≈ logdensity
    @test nested_grad ≈ grad
end

@testset "Correct parameter preparation" begin
    @test lp(vecmodel, view(params, :)) isa Float64
    @test lp(vecmodel, Fill(1.0, 1)) isa Float64
end

end # module WrenReactantTests

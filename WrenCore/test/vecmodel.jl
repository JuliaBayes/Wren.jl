module WrenVecModelTests

@info "testing vecmodel.jl"

import DifferentiationInterface as DI
using Distributions
import ForwardDiff
import LogDensityProblems as LDP
using Plaice
using Random
using StableRNGs
using Test
using WrenCore

function reference_lp(dist, y::AbstractVector)
    tfm = Plaice.from_unconstrained_vec(dist)
    x, inv_logjac = Plaice.with_logabsdet_jacobian(tfm, y)
    logp = logdensityof(dist, x)
    return logp + inv_logjac
end

@testset "vecmodel.jl" begin
    @testset "VecModel constructors" begin
        @testset "defaults + fields" begin
            @wren function f()
                x ~ Beta(2, 2)
            end
            vm = VecModel(f())
            @test vm.parameter_space isa UnconstrainedSpace
            @test vm.lp_function == logjoint_transformed
            @test vm.sample isa AbstractVector{<:Real}
            @test length(vm.sample) == Plaice.unconstrained_vec_length(Beta(2, 2))
            @test vm.dimension == Plaice.unconstrained_vec_length(Beta(2, 2))
        end
    end

    @testset "LogDensityProblems interface" begin
        @wren function f()
            x ~ Beta(2, 2)
        end
        vm = VecModel(f(); lp_and_grad=DI.AutoForwardDiff())
        y = vector_parameters(vm)

        @test LDP.capabilities(typeof(vm)) == LDP.LogDensityOrder{1}()
        @test LDP.dimension(vm) == length(y)
        @test LDP.logdensity(vm, y) ≈ lp(vm, y)
        lp_ldp, grad_ldp = LDP.logdensity_and_gradient(vm, y)
        lp_vm, grad_vm = lp_and_grad(vm, y)
        @test lp_ldp ≈ lp_vm
        @test grad_ldp ≈ grad_vm
    end

    @testset "construction without ad" begin
        @wren function f()
            x ~ Beta(2, 2)
        end
        model = f()

        for noad in (nothing, DI.ADTypes.NoAutoDiff())
            vm = VecModel(model; lp_and_grad=noad)
            yvec = vector_parameters(vm)
            # Should still be able to calculate logp
            @test LDP.capabilities(typeof(vm)) == LDP.LogDensityOrder{0}()
            @test LDP.dimension(vm) == vm.dimension
            @test LDP.logdensity(vm, yvec) ≈ reference_lp(Beta(2, 2), yvec)

            # but not gradients
            @test_throws Exception LDP.logdensity_and_gradient(vm, yvec)
            @test_throws Exception lp_and_grad(vm, yvec)
            @test_throws Exception lp_and_grad!(similar(yvec), vm, yvec)
        end
    end

    @testset "vector_parameters" begin
        @wren function fexp()
            x ~ Exponential()
        end
        model = fexp()

        vm = VecModel(model)

        x = @inferred vector_parameters(vm)
        @test x isa AbstractVector{<:Real}
        @test length(x) == 1

        # check reproducibility
        @test vector_parameters(vm, Xoshiro(468)) == vector_parameters(vm, Xoshiro(468))

        # check that there are some negative values, i.e., it's unconstrained space
        xs = vcat([vector_parameters(vm, StableRNG(i)) for i in 1:100]...)
        @test any(xs .< 0)

        for X in [0.1, 1.0, 10.0]
            prms = FromValues(VarNamedTuple(x=X))
            x = @inferred vector_parameters(vm, prms)
            @test x ≈ [log(X)]
        end
    end
end

@testset "posterior and optimization densities through LogDensityProblems" begin
    @wren function poisson_rate(count)
        rate ~ Gamma(2.0, 1.0)
        @observe count ~ Poisson(rate)
    end
    model = poisson_rate(3)
    initial = FromValues(VarNamedTuple(rate=1.5))
    x = [log(1.5)]
    posterior = VecModel(model; lp_and_grad=DI.AutoForwardDiff(), latent_source=initial)
    value, gradient = LDP.logdensity_and_gradient(posterior, x)
    @test value ≈ 5log(1.5) - 3.0 - log(6.0)
    @test gradient ≈ [5 - 2 * 1.5]
    @test LDP.logdensity(VecModel(model; latent_source=initial), x) ≈ value

    map_density = VecModel(
        model;
        lp_and_grad=DI.AutoForwardDiff(),
        latent_source=initial,
        lp_function=logjoint,
    )
    value, gradient = LDP.logdensity_and_gradient(map_density, x)
    @test value ≈ 4log(1.5) - 3.0 - log(6.0)
    @test gradient ≈ [4 - 2 * 1.5]

    likelihood = VecModel(
        model;
        lp_and_grad=DI.AutoForwardDiff(),
        latent_source=initial,
        lp_function=loglikelihood,
    )
    value, gradient = LDP.logdensity_and_gradient(likelihood, x)
    @test value ≈ 3log(1.5) - 1.5 - log(6.0)
    @test gradient ≈ [3 - 1.5]
end

end # module WrenVecModelTests

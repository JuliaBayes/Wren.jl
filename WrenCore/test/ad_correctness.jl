module WrenADCorrectnessTests

# Checks that log densities and gradients are correct on all supported AD backends. Tests of
# the `VecModel` interface are in `vecmodel.jl`, and tests of `test_ad` itself in `ad_utils.jl`.

@info "testing ad_correctness.jl"

import DifferentiationInterface as DI
using Distributions
import ForwardDiff
import ReverseDiff
import Mooncake
import Enzyme
using LinearAlgebra
using Plaice
using Test
using WrenCore
import WrenDists

const TESTED_ADTYPES = (
    "ForwardDiff" => DI.AutoForwardDiff(),
    "ReverseDiff" => DI.AutoReverseDiff(),
    "ReverseDiffCpl" => DI.AutoReverseDiff(; compile=true),
    "MooncakeFwd" => DI.AutoMooncakeForward(),
    "MooncakeRvs" => DI.AutoMooncake(),
    "EnzymeFwd" => DI.AutoEnzyme(; mode=Enzyme.Forward),
    "EnzymeRvs" => DI.AutoEnzyme(; mode=Enzyme.Reverse),
)

function reference_lp(dist, y::AbstractVector)
    tfm = Plaice.from_unconstrained_vec(dist)
    x, inv_logjac = Plaice.with_logabsdet_jacobian(tfm, y)
    logp = logdensityof(dist, x)
    return logp + inv_logjac
end
function reference_grad(dist, y::AbstractVector)
    # Would be nice to use finite differences but it's too inaccurate
    DI.gradient(Base.Fix1(reference_lp, dist), DI.AutoForwardDiff(), y)
end

@testset "ad_correctness.jl" begin
    @testset "a few distributions" begin
        @testset "$(nameof(typeof(d)))" for d in (
            Normal(),
            Beta(2, 2),
            MvNormal(zeros(3), I),
            iid(WrenDists.Dirichlet([1.0, 2.0, 3.0]), (2, 2)),
            LKJCholesky(3, 0.5),
        )
            @wren function f(d)
                x ~ d
            end
            grad_rtol = 1e-7

            @testset "$name" for (name, adtype) in TESTED_ADTYPES
                if d isa Distributions.AbstractMvNormal && adtype isa AutoEnzyme
                    continue
                    # Reverse mode:
                    # https://github.com/EnzymeAD/Enzyme.jl/issues/3527
                    # https://github.com/EnzymeAD/Enzyme.jl/issues/3528
                    #
                    # Forward mode: MvNormal runs fine but then causes LKJCholesky to fail
                    # https://github.com/EnzymeAD/Enzyme.jl/issues/3529
                end
                @info nameof(typeof(d)), name

                vm = VecModel(f(d); lp_and_grad=adtype)
                x = vector_parameters(vm)
                N = length(x)
                @test N == Plaice.unconstrained_vec_length(d)

                for _ in 1:10
                    # check with a few random vectors to make sure it's unconstrained
                    y = randn(N) .* 5
                    lp_expected = reference_lp(d, y)
                    grad_expected = reference_grad(d, y)

                    @test lp(vm, y) ≈ lp_expected

                    lp2, grad = lp_and_grad(vm, y)
                    @test lp2 ≈ lp_expected
                    @test grad ≈ grad_expected rtol=grad_rtol

                    similar_grad = zeros(N)
                    lp3, grad2 = lp_and_grad!(similar_grad, vm, y)
                    @test lp3 ≈ lp_expected
                    @test grad2 ≈ grad_expected rtol=grad_rtol
                    @test similar_grad ≈ grad_expected rtol=grad_rtol
                end
            end
        end
    end

    @testset "logp depends on submodel return value" begin
        @wren function inner(x, μ)
            @batch for i in eachindex(μ)
                x[i] ~ WrenDists.Normal(μ[i])
            end
            return x
        end
        @wren function middle(child)
            return a ~ child
        end
        @wren function outer(child)
            values = b ~ child
            @addloglikelihood -sum(abs2, values)
        end

        μ = [1.0, -0.5, 0.25]
        x = [0.5, 1.0, -1.0]
        model = outer(middle(inner(zeros(3), μ)))

        expected_lp = sum(logpdf.(Normal.(μ), x)) - sum(abs2, x)
        # (µ - x) comes from the prior, and -2x comes from the sum(abs2) likelihood
        expected_grad = μ - 3x

        @testset "$name" for (name, adtype) in TESTED_ADTYPES
            @test test_ad(
                model,
                adtype;
                latent_source=FromValues(@vnt b.a.x := x),
                reference=WithExpectedResult(expected_lp, expected_grad),
            ) isa ADTestResult
        end
    end

    @testset "submodels" begin
        @wren function inner_scalar()
            x ~ Normal()
        end
        @wren function inner_loop(N)
            x = zeros(N)
            for i in 1:N
                x[i] ~ Normal()
            end
        end
        @wren function outer_single(sub)
            a ~ sub
        end
        @wren function outer_repeated(sub)
            a = zeros(5)
            for i in 1:5
                a[i] ~ sub
            end
        end

        @testset "$model_name" for (model_name, model) in (
            "scalar" => outer_single(inner_scalar()),
            "indexed variables" => outer_single(inner_loop(5)),
            "repeated submodel" => outer_repeated(inner_scalar()),
        )
            @testset "$name" for (name, adtype) in TESTED_ADTYPES
                # ForwardDiff is the reference backend
                adtype isa AutoForwardDiff && continue
                @test test_ad(model, adtype) isa ADTestResult
            end
        end
    end
end

end # module WrenADCorrectnessTests

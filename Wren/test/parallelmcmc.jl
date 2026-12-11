module WrenParallelMCMCTests

using Wren
using Wren.Dists
using ParallelMCMC:
    ParallelMCMC, sample, MALASampler, AdaptiveMALASampler, ParallelMALASampler
using StableRNGs: StableRNG
using Test
import Enzyme, ForwardDiff, Reactant

# Check that the mean and variance of `samples` (an iter × chain matrix) agree with the
# expected values, to within a tolerance derived from the Monte Carlo standard error.
function test_moments(samples, expected_mean, expected_var; nmcse=5)
    @test abs(mean(samples) - expected_mean) < nmcse * mcse(samples)
    @test abs(var(samples) - expected_var) < nmcse * mcse(samples; kind=var)
end

# With a Gamma(α, θ) prior and Poisson observations y, the posterior is
# Gamma(α + sum(y), θ / (1 + n * θ)). λ is constrained, so the samplers work with log(λ),
# and this also tests the Jacobian correction.
@wren function gamma_poisson(y, α, θ)
    λ ~ Gamma(α, θ)
    for i in eachindex(y)
        @observe y[i] ~ Poisson(λ)
    end
end

# Writes a latent variable into a model argument.
@wren function shared_buffer(y, buf)
    μ ~ Normal(0.0, 1.0)
    σ ~ LogNormal(0.0, 0.5)
    buf[1] = μ
    for i in eachindex(y)
        @observe y[i] ~ Normal(buf[1], σ)
    end
    @track μ2 = μ^2
end

@testset "ParallelMCMC" begin
    y = [2, 1]
    α, θ = 1.0, 1.0
    model = gamma_poisson(y, α, θ)
    shape = α + sum(y)
    scale = θ / (1 + length(y) * θ)

    @testset "$(nameof(typeof(sampler))) recovers a conjugate posterior" for sampler in (
        ParallelMALASampler(0.3; T=32),
        MALASampler(0.3),
        AdaptiveMALASampler(0.3),
    )
        chain = sample(StableRNG(468), model, sampler, 4000; progress=false)
        @test size(chain) == (4000, 1)
        test_moments(chain[@vn(λ)], shape * scale, shape * scale^2)
        # The log density is in unconstrained coordinates, where log(λ) is sampled.
        @test chain[:log_density] ≈ chain[:logjoint] .+ log.(chain[@vn(λ)])
        if !(sampler isa ParallelMALASampler)
            @test eltype(chain[:accepted]) == Bool
        end
        if sampler isa AdaptiveMALASampler
            @test all(>(0), chain[:step_size])
        end
    end

    @testset "init == first draw" begin
        chain = sample(
            StableRNG(1),
            model,
            ParallelMALASampler(0.3; T=8),
            5;
            init=VarNamedTuple(; λ=0.5),
            progress=false,
        )
        @test first(chain[@vn(λ)]) ≈ 0.5
    end

    @testset "AD backends" begin
        # The default Hessian-vector product is built from `adtype`.
        chain = sample(
            StableRNG(2),
            model,
            ParallelMALASampler(0.3; T=32),
            2000;
            adtype=AutoForwardDiff(),
            progress=false,
        )
        test_moments(chain[@vn(λ)], shape * scale, shape * scale^2)
        # The sampler's `backend` replaces it.
        chain = sample(
            StableRNG(3),
            model,
            ParallelMALASampler(0.3; T=32, backend=AutoForwardDiff()),
            2000;
            progress=false,
        )
        test_moments(chain[@vn(λ)], shape * scale, shape * scale^2)
    end

    @testset "Reactant with $(nameof(typeof(sampler)))" for sampler in (
        ParallelMALASampler(0.3; T=32),
        MALASampler(0.3),
    )
        chain = sample(
            StableRNG(6),
            model,
            sampler,
            2000;
            adtype=AutoReactant(),
            progress=false,
        )
        test_moments(chain[@vn(λ)], shape * scale, shape * scale^2)
        @test chain[:log_density] ≈ chain[:logjoint] .+ log.(chain[@vn(λ)])
    end

    @testset "models that write into their arguments" begin
        ext = Base.get_extension(Wren, :WrenParallelMCMCExt)
        buf = [0.0]
        bmodel = shared_buffer([0.3, -0.2, 0.9], buf)
        vecmodel = VecModel(bmodel, AutoEnzyme(; mode=Reverse))
        rng = StableRNG(4)
        x = vector_parameters(vecmodel, FromPrior(rng))
        v = randn(rng, length(x))
        h = 1e-5
        expected =
            (
                last(lp_and_grad(vecmodel, x .+ h .* v)) .-
                last(lp_and_grad(vecmodel, x .- h .* v))
            ) ./ (2h)
        hvp = ext.WrenHVP(vecmodel, ext._default_hvp_backend(vecmodel.adtype))
        @test hvp(x, v) ≈ expected rtol=1e-6

        # The evaluations above wrote into `buf`. `sample` must copy it instead.
        buf[1] = 0.0
        chain = sample(StableRNG(5), bmodel, MALASampler(0.2), 100; progress=false)
        @test buf == [0.0]
        @test chain[@vn(μ2)] ≈ chain[@vn(μ)] .^ 2
    end

    @testset "unsupported options" begin
        sampler = ParallelMALASampler(0.3)
        @test_throws ArgumentError sample(model, sampler, 10; initial_params=[0.0])
        @test_throws ArgumentError sample(model, sampler, 10; chain_type=Any)
        @test_throws ArgumentError sample(model, sampler, 10; param_names=[:λ])
        # An `AutoReactant()` HVP backend needs an `AutoReactant()` gradient, and vice versa.
        @test_throws ArgumentError sample(
            model,
            ParallelMALASampler(0.3; backend=AutoReactant()),
            10;
            progress=false,
        )
        @test_throws ArgumentError sample(
            model,
            ParallelMALASampler(0.3; backend=AutoForwardDiff()),
            10;
            adtype=AutoReactant(),
            progress=false,
        )
        @test_throws ArgumentError sample(
            model,
            sampler,
            ParallelMCMC.AbstractMCMC.MCMCSerial(),
            10,
            2;
            progress=false,
        )
    end
end

end

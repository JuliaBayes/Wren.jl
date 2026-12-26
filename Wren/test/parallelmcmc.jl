module WrenParallelMCMCTests

using Wren
using Wren.Dists
using ParallelMCMC: ParallelMCMC
using LinearAlgebra: cholesky
using PosteriorDB: PosteriorDB
using StableRNGs: StableRNG
using Statistics: cov
using Test
import Enzyme, FlexiChains, ForwardDiff, Reactant

# test moments are within MC error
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

# Tunes a step size and a preconditioner. MALA mixes badly without one if the parameters have
# very different scales. Each warmup is preconditioned with the covariance of a pilot run.
function tune(rng, model; rounds=4)
    vecmodel = VecModel(model, nothing)
    tuned = mala_warmup(rng, model; nwarmup=2000, progress=false)
    for _ in 2:rounds
        pilot = mala(rng, model, 2000; tuned..., parallel=false, progress=false)
        draws = vec(FlexiChains.parameters_at(pilot))
        cholM = cholesky(cov(stack(x -> vector_parameters(vecmodel, x), draws); dims=2))
        tuned = mala_warmup(
            rng,
            model;
            nwarmup=2000,
            cholM,
            init=last(draws),
            progress=false,
        )
    end
    return tuned
end

@testset "ParallelMCMC" begin
    y = [2, 1]
    α, θ = 1.0, 1.0
    model = gamma_poisson(y, α, θ)
    shape = α + sum(y)
    scale = θ / (1 + length(y) * θ)

    @testset "parallel=$parallel recovers a conjugate posterior" for (parallel, kwargs) in
                                                                     (
        (true, (; T=32)),
        (false, (;)),
    )
        chain = mala(
            StableRNG(468),
            model,
            4000;
            step_size=0.3,
            parallel,
            kwargs...,
            progress=false,
        )
        @test size(chain) == (4000, 1)
        test_moments(chain[@vn(λ)], shape * scale, shape * scale^2)
        # The log density is in unconstrained coordinates, where log(λ) is sampled.
        @test chain[:log_density] ≈ chain[:logjoint] .+ log.(chain[@vn(λ)])
        @test all(==(0.3), chain[:step_size])
        if !parallel
            @test eltype(chain[:accepted]) == Bool
        end
    end

    @testset "tunes its own step size" begin
        chain = mala(StableRNG(9), model, 4000; progress=false)
        test_moments(chain[@vn(λ)], shape * scale, shape * scale^2)
        @test length(unique(chain[:step_size])) == 1
        @test only(unique(chain[:step_size])) > 0
    end

    @testset "mala_warmup" begin
        tuned = mala_warmup(StableRNG(7), model; target_accept=0.8, progress=false)
        @test tuned.cholM === nothing
        chain = mala(StableRNG(8), model, 4000; tuned..., parallel=false, progress=false)
        @test all(==(tuned.step_size), chain[:step_size])
        # Sampling continues from where the warmup ended.
        @test first(chain[@vn(λ)]) ≈ tuned.init[@vn(λ)]
        @test mean(chain[:accepted]) ≈ 0.8 atol = 0.05
    end

    @testset "init == first draw" begin
        chain = mala(
            StableRNG(1),
            model,
            5;
            step_size=0.3,
            T=8,
            init=VarNamedTuple(; λ=0.5),
            progress=false,
        )
        @test first(chain[@vn(λ)]) ≈ 0.5
    end

    @testset "AD backends" begin
        # The default Hessian-vector product is built from `adtype`.
        chain = mala(
            StableRNG(2),
            model,
            2000;
            step_size=0.3,
            T=32,
            adtype=AutoForwardDiff(),
            progress=false,
        )
        test_moments(chain[@vn(λ)], shape * scale, shape * scale^2)
        # `backend` replaces it.
        chain = mala(
            StableRNG(3),
            model,
            2000;
            step_size=0.3,
            T=32,
            backend=AutoForwardDiff(),
            progress=false,
        )
        test_moments(chain[@vn(λ)], shape * scale, shape * scale^2)
    end

    # Also tunes the step size with Reactant.
    @testset "Reactant with parallel=$parallel" for (parallel, kwargs) in (
        (true, (; T=32)),
        (false, (;)),
    )
        chain = mala(
            StableRNG(6),
            model,
            2000;
            parallel,
            kwargs...,
            adtype=AutoReactant(),
            progress=false,
        )
        test_moments(chain[@vn(λ)], shape * scale, shape * scale^2)
        @test chain[:log_density] ≈ chain[:logjoint] .+ log.(chain[@vn(λ)])
    end

    @testset "$name matches its PosteriorDB reference" for name in (
        "eight_schools-eight_schools_noncentered",
        "sblri-blr",
        "arK-arK",
    )
        rng = StableRNG(1)
        pdb_model = posteriordb_model(name)
        reference = FlexiChains.from_posteriordb(name)
        chain = mala(
            rng,
            pdb_model,
            10_000;
            tune(rng, pdb_model)...,
            adtype=AutoReactant(),
            progress=false,
        )
        for vn in FlexiChains.parameters(reference), i in eachindex(first(reference[vn]))
            expected = getindex.(reference[vn], i)
            test_moments(getindex.(chain[vn], i), mean(expected), var(expected))
        end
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

        # The evaluations above wrote into `buf`. `mala` must copy it instead.
        buf[1] = 0.0
        chain = mala(
            StableRNG(5),
            bmodel,
            100;
            step_size=0.2,
            parallel=false,
            progress=false,
        )
        @test buf == [0.0]
        @test chain[@vn(μ2)] ≈ chain[@vn(μ)] .^ 2
    end

    @testset "unsupported options" begin
        # `ParallelMALASampler` options need `parallel=true`.
        @test_throws ArgumentError mala(
            model,
            10;
            step_size=0.3,
            parallel=false,
            T=8,
            progress=false,
        )
        # An `AutoReactant()` HVP backend needs an `AutoReactant()` gradient, and vice versa.
        @test_throws ArgumentError mala(
            model,
            10;
            step_size=0.3,
            backend=AutoReactant(),
            progress=false,
        )
        @test_throws ArgumentError mala(
            model,
            10;
            step_size=0.3,
            backend=AutoForwardDiff(),
            adtype=AutoReactant(),
            progress=false,
        )
        @test_throws ArgumentError mala(model, 10, 2; step_size=0.3, progress=false)
    end
end

end

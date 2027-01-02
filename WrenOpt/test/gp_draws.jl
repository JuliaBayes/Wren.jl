using WrenOpt: issuccess

@testset "Independent Gaussian process draws on a line" begin
    @wren function process(y, D)
        σ ~ HalfNormal()
        α ~ HalfNormal(0.0, 2.0)
        ρ ~ Gamma(6.0, 1 / 2)
        C = α^2 .* exp.(-0.5 .* D ./ ρ^2) + σ * I
        L = cholesky(Symmetric(C); check=false)
        if issuccess(L)
            @observe y ~ MvNormalScale(zeros(length(y)), L.L)
        else
            @addloglikelihood -Inf
        end
    end

    x = [0, 1, 3, 4, 5, 7, 9, 10]
    D = (x .- x') .^ 2
    y = [1.0, 0.2, 0.8, -1.3, 1.3, 0.5, -1.6, -0.75]
    m = process(y, D)
    @wren function squared(y, D, μ)
        σ ~ HalfNormal()
        α ~ HalfNormal(0.0, 2.0)
        ρ ~ Gamma(6.0, 0.5)
        C = sq_kernel(D, α, ρ) + σ^2 * I
        L = cholesky(Symmetric(C))
        @observe y ~ MvNormalScale(μ, L.L)
    end
    μ=ones(length(y))
    other=squared(y+μ, Float64.(D), μ)
    # Integrate the original likelihood and priors by tensor quadrature
    # in the three model parameters, once with σ and once with σ².
    for (model, targets) in (
        (m, (3.00834227, 0.66897492, 1.06308965)),
        (other, (3.00057701, 0.68008655, 1.06947580)),
    )
        draws = posterior_draws(Xoshiro(67), model, 5000)
        @test keys(NamedTuple(first(draws))) == (:σ, :α, :ρ)
        @test draws[1:3] == posterior_draws(Xoshiro(67), optimize_model(model), 3)
        @test all(d->isfinite(logjoint(model, d)), draws)
        for (name, target) in zip((@vn(ρ), @vn(α), @vn(σ)), targets)
            values = [d[name] for d in draws]
            @test abs(mean(values)-target) <
                  5sqrt(mean(abs2, values .- target)/length(values))
        end
    end

    bad = copy(D)
    bad[1, 2] = bad[2, 1] = 2
    @test_throws ArgumentError posterior_draws(Xoshiro(1), process(y, bad), 1)
    @test_throws ArgumentError posterior_draws(Xoshiro(1), process(y, zeros(size(D))), 1)
    @wren function extra(y, D)
        σ ~ HalfNormal()
        α ~ HalfNormal(0.0, 2.0)
        ρ ~ Gamma(6.0, 0.5)
        C = α^2 .* exp.(-0.5 .* D ./ ρ^2) + σ * I
        L = cholesky(Symmetric(C); check=false)
        if issuccess(L)
            @observe y ~ MvNormalScale(zeros(length(y)), L.L)
            @addloglikelihood -σ
        else
            @addloglikelihood -Inf
        end
    end
    @test_throws ArgumentError posterior_draws(Xoshiro(1), extra(y, D), 1)
end

@testset "Covariance guards on Gaussian paths" begin
    @wren function guarded(y, t, u, g, membership, C, D)
        @iid unit ~ Normal() size=(3, 3)
        @iid group ~ Normal() size=(2, 2)
        @iid z ~ Normal() size=3
        @iid a ~ Normal() size=2
        @iid h ~ Normal() size=2
        μ ~ Normal()
        σ ~ Exponential()
        @iid scales ~ Exponential() size=2
        A=cholesky(Symmetric(C+σ*I); check=false)
        B=cholesky(Symmetric(D); check=false)
        if issuccess(A) && issuccess(B)
            U=A.L * unit
            G=B.L * group
            z1=scales[membership] .* z
            z2=0.4 .* a
            z3=0.6 .* h
            loc=μ .+ U[CartesianIndex.(t, u)] .+ G[CartesianIndex.(t, g)] .+ z1[u] .+
                z2[g] .+ z3[t]
            @batch for i in eachindex(y)
                @observe y[i] ~ Normal(loc[i], σ)
            end
        else
            @addloglikelihood -Inf
        end
    end
    t, u=repeat(1:2, 3), repeat(1:3; inner=2)
    membership=[1, 1, 2]
    g=membership[u]
    y=[0.1, 0.2, -0.5, 0.8, -0.3, 1.0]
    build(C, D) = marginalize(guarded(y, t, u, g, membership, C, D))
    # Symmetric reads the upper triangle. The last year has no readings
    # but still participates in the covariance check.
    C=[1.0 0.1 0.0; 9.0 0.5 0.0; 9.0 9.0 -0.15]
    D=[1.2 -0.3; -0.3 0.4]
    p=VarNamedTuple(μ=0.1, σ=0.35, scales=[0.3, 0.6])
    @test loglikelihood(build(-C, D).model, p)==-Inf
    @test loglikelihood(build(C, -D).model, p)==-Inf
    K=map(CartesianIndices((6, 6))) do key
        i, j=Tuple(key)
        a, b=t[i], t[j]
        (i==j)*0.35^2 +
        (a==b)*0.6^2 +
        (u[i]==u[j])*(Symmetric(C)[a, b]+(a==b)*0.35+[0.3, 0.6][g[i]]^2) +
        (g[i]==g[j])*(D[a, b]+0.4^2)
    end
    small, restore=build(C, D)
    @test loglikelihood(small, p)≈logdensityof(
        MvNormalScale(fill(0.1, 6), cholesky(Symmetric(K)).L),
        y,
    )
    value=restore(Xoshiro(45), p)
    @test value[@vn(unit)][3, :]==randn(Xoshiro(45), 3, 3)[3, :]
    ref=VecModel(small, AutoForwardDiff(); latent_source=FromValues(p))
    bad=VarNamedTuple(μ=0.1, σ=0.05, scales=[0.3, 0.6])
    point=vector_parameters(ref, FromValues(bad))
    for ad in (DEFAULT_AD, REACTANT_AD)
        v=VecModel(small, ad; latent_source=FromValues(p))
        check_gradient(v, ref, ref.sample)
        @test lp(v, point)==-Inf
    end
end

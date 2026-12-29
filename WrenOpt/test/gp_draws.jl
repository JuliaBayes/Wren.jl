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

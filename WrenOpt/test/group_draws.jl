@testset "A shared intercept and varying slopes" begin
    @wren function varying(y, g, x)
        a ~ Normal(0.3, 1.4)
        σ ~ HalfNormal()
        τ ~ HalfNormal()
        m ~ Normal(-0.2, 0.6)
        @iid b ~ Normal(m, τ) size=4
        μ = a .+ x .* b[g]
        @batch for i in eachindex(y)
            @observe y[i] ~ Normal(μ[i], σ)
        end
    end
    x = [0.0, 0.0, 1.0, 1.0, -0.8, 2.0, -1.0, 0.7, 1.1, 1.4]
    g = [1, 1, 2, 2, 3, 3, 3, 4, 4, 4]
    y = [0.2, -0.4, 1.3, 0.6, -1.2, 0.5, -0.1, 1.5, -0.3, 0.8]
    model = varying(y, g, x)
    small, restore = marginalize(model)
    σ, τ = 0.8, 0.5
    point = VarNamedTuple(; σ, τ)
    # The first group has no information about its slope. The second
    # has a constant nonzero column. Both contribute to the intercept.
    C = σ^2*I + (x*x') .* (0.6^2 .+ τ^2 .* (g .== g'))
    law = MvNormalScale(0.3 .- 0.2 .* x, cholesky(Symmetric(C .+ 1.4^2)).L)
    @test loglikelihood(small, point) ≈ logdensityof(law, y)
    ref = VecModel(small, AutoForwardDiff(); latent_source=FromValues(point))
    for ad in (DEFAULT_AD, REACTANT_AD)
        vm=VecModel(small, ad; latent_source=FromValues(point))
        check_gradient(vm, ref, ref.sample)
    end
    rng=Xoshiro(284)
    draws=[restore(rng, point) for _ in 1:3000]
    # Match the full posterior Gaussian using the uncompressed design.
    A = hcat(fill(1.4, length(y)), 0.6 .* x, τ .* x .* (g .== (1:4)'))
    V = inv(I + A'*A/σ^2)
    center = V*(A'*(y .- law.μ))/σ^2
    values = map(draws) do d
        m = d[@vn(m)]
        [(d[@vn(a)]-0.3)/1.4; (m+0.2)/0.6; (d[@vn(b)] .- m) ./ τ]
    end
    Z = stack(values) .- center
    @test all(abs.(mean(Z; dims=2)) .< 5 .* sqrt.(diag(V)/length(values)))
    @test all(
        abs.(Z*Z'/length(values) .- V) .<
        5 .* sqrt.((V .^ 2 .+ diag(V)*diag(V)')/length(values)),
    )
end

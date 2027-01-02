import FlexiChains

@testset "Scalar priors passed as arguments" begin
    @wren function tosses(prior)
        p ~ prior
        @iid y ~ Bernoulli(p) size=4
    end
    model(prior) = tosses(prior) | (; y=BitVector([1, 0, 0, 1]))
    a, b = model(Beta(2.0, 3.0)), model(Beta(1.0, 6.0))
    @test typeof(posterior(a)) === typeof(posterior(b))
    v = VarNamedTuple(p=0.3)
    for (m, d) in ((a, Beta(4.0, 5.0)), (b, Beta(3.0, 8.0)))
        score = logdensityof(d, v[@vn(p)])
        @test logjoint(posterior(optimize_model(m)), v) ≈ score
        @test logjoint(marginalize(m).model, Xoshiro(1)) ≈ logjoint(m, v) - score
        @test posterior_draws(Xoshiro(2), m, 4) ==
              posterior_draws(Xoshiro(2), WrenCore._copy_for_thread(m), 4)
    end
    @test posterior_draws(Xoshiro(2), a, 4) != posterior_draws(Xoshiro(2), b, 4)

    @wren function reading(prior)
        μ ~ prior
        y ~ Normal(μ, 1.0)
    end
    m = reading(Normal(0.5, 1.0)) | (; y=1.5)
    @test logjoint(posterior(m), VarNamedTuple(μ=0.7)) ≈
          logdensityof(Normal(1.0, inv(sqrt(2))), 0.7)
    @test_throws ArgumentError posterior(model(Normal()))
end

@testset "Known errors, exposures and trial counts" begin
    @wren function weighted(y, s)
        μ ~ Normal(0.25, 2.0)
        @batch for i in eachindex(y)
            @observe y[i] ~ Normal(μ, s[i])
        end
        return μ
    end
    m = weighted([0.3, -1.2, 1.0], [1.0, 0.5, 2.0])
    check_model(m)
    large = weighted([16_777_217, 16_777_219], ones(2))
    pars = VarNamedTuple(μ=16_777_216.0f0)
    @test logjoint(optimize_model(large), pars) == logjoint(large, pars)
    p = posterior(m)
    expected = Normal((0.25/4 + 0.3 - 4*1.2 + 0.25)/5.5, inv(sqrt(5.5)))
    @test logjoint(p, VarNamedTuple(μ=1.5)) ≈ logdensityof(expected, 1.5)

    @wren function events(y, exposure)
        λ ~ Gamma(2.5, 1.5)
        rates = λ .* exposure
        @batch for i in eachindex(y)
            @observe y[i] ~ Poisson(rates[i])
        end
        return λ
    end
    m = events([0, 2, 4], [0.0, 0.5, 1.0])
    check_model(m)
    @test logjoint(posterior(m), VarNamedTuple(λ=1.5)) ≈
          logdensityof(Gamma(8.5, inv(1/1.5+1.5)), 1.5)
    @wren function direct(y, e)
        λ ~ Exponential(2.0)
        for i in eachindex(y)
            @observe y[i] ~ Poisson(e[i] * λ)
        end
    end
    zero_counts = direct([0, 0], [2.0, 0.5])
    check_model(zero_counts)
    @test loglikelihood(optimize_model(zero_counts), VarNamedTuple(λ=0.0)) == 0
    impossible = direct([0, 1], [1.0, 0.0])
    @test optimize_model(impossible) === impossible
    @test_throws ArgumentError posterior(impossible)

    @wren function trials(y, n)
        p ~ Beta()
        @batch for i in eachindex(y)
            @observe y[i] ~ Binomial(n[i], p)
        end
    end
    m = trials([1, 0, 3], [2, 0, 4])
    check_model(m)
    @test logjoint(posterior(m), VarNamedTuple(p=0.6)) ≈ logdensityof(Beta(5.0, 3.0), 0.6)
    # Even with no retained sites, restore every draw and the full normalizer.
    draw = marginalize(optimize_model(m; aggressive=true)).reconstruct
    empty_chain = WrenCore.to_flexichain(fill(VarNamedTuple(), 2, 1))
    restored = draw(Xoshiro(2), empty_chain)
    @test size(restored) == (2, 1)
    @test restored[:logjoint] ≈ map(p -> logjoint(m, VarNamedTuple(; p)), restored[@vn(p)])
    narrow = trials([16_777_216, 1], [16_777_217, 1])
    v = VarNamedTuple(p=1.0f0)
    @test loglikelihood(optimize_model(narrow), v) == loglikelihood(narrow, v)

    @wren function shared(k1, k2, n)
        p ~ Uniform()
        @observe k1 ~ Binomial(n, p)
        @observe k2 ~ Binomial(n, p)
    end
    m = shared(5, 7, 10)
    fast = check_model(m)
    @test return_value(fast, v) == 7
    post = posterior(fast)
    updated = posterior(shared(1, 2, 10))
    @test typeof(post) === typeof(updated)
    point = VarNamedTuple(p=0.6)
    @test logjoint(post, point) ≈ logdensityof(Beta(13.0, 9.0), 0.6)
    @test logjoint(updated, point) ≈ logdensityof(Beta(4.0, 18.0), 0.6)
    fit = marginalize(m)
    other = marginalize(shared(1, 2, 10))
    @test typeof(fit) === typeof(other)
    @test logjoint(fit.model, Xoshiro(2)) ≈
          log(binomial(10, 5)*binomial(10, 7)/(21*binomial(20, 12)))
    @test logjoint(other.model, Xoshiro(2)) ≈ log(10*45/(21*binomial(20, 3)))
end

@testset "Posterior laws and normalizers" begin
    @wren function mixed(y, k, g)
        p ~ Beta(2.0, 3.0)
        q ~ Uniform()
        @observe @iid y ~ Bernoulli(p)
        @observe k ~ NegativeBinomial(2.5, p)
        @observe g ~ Geometric(p)
        @track delta = p - q
        return p
    end
    m = mixed(Bool[1, 0, 1], 3, 1)
    post = posterior(m)
    v = VarNamedTuple(p=0.45, q=0.7)
    @test logprior(post, v) ≈ logdensityof(Beta(7.5, 8.0), 0.45)
    @test iszero(loglikelihood(post, v))
    @test return_value(post, v) == 0.45
    @test tracked_quantities(post, v) == tracked_quantities(m, v)
    @test parameters(post, Xoshiro(1)) == parameters(post, Xoshiro(1))
    retained = WrenCore.to_flexichain(fill(VarNamedTuple(q=0.7), 2, 1))
    restored = marginalize(m, :p).reconstruct(Xoshiro(3), retained)
    @test restored[@vn(delta)] == restored[@vn(p)] .- 0.7
    @test restored[:logjoint] ≈ map(restored[@vn(p)]) do p
        logjoint(m, VarNamedTuple(; p, q=0.7))
    end

    @wren function categories(α, y, z)
        p ~ Dirichlet(α)
        @observe @iid y ~ Categorical(p)
        @observe z ~ Multinomial(3, p)
    end
    m = categories([2.0, 1.0, 3.0], [1, 2, 2], [0.0, 2.0, 1.0])
    v = VarNamedTuple(p=[0.1, 0.6, 0.3])
    @test logjoint(posterior(m), v) ≈ logdensityof(Dirichlet([3.0, 5.0, 4.0]), v[@vn(p)])

    @wren function scales(y, z)
        v ~ InverseGamma(2.0, 3.0)
        t ~ Gamma(2.0, 0.25)
        @observe @iid y ~ Normal(1.0, sqrt(v))
        @observe @iid z ~ Exponential(inv(t))
        @observe @iid z ~ Gamma(1.0, inv(t))
        @observe @iid y ~ InverseGamma(2.0, t)
    end
    m = scales([1.0, 2.0, 4.0], [0.0, 1.5])
    v = VarNamedTuple(v=2.0, t=0.8)
    @test logjoint(posterior(m), v) ≈
          logdensityof(InverseGamma(3.5, 8.0), 2.0) +
          logdensityof(Gamma(12.0, inv(4+3+1.75)), 0.8)
    @wren function precision(x)
        τ ~ Exponential(2.0)
        @observe @iid x ~ LogNormal(0.0, inv(sqrt(τ)))
    end
    @wren function sizes(n)
        μ ~ Normal()
        y ~ iid(LogNormal(μ, 0.5), n)
    end
    for m in (
        m,
        mixed(Bool[1, 0], 5, 2),
        categories([2.0, 1.0, 3.0], [1, 2, 2], [0.0, 2.0, 1.0]),
        precision([1.0, 2.0, 3.0]),
        sizes(2) | (; y=[1.0, 2.0]),
    )
        p = posterior(m)
        reduced, reconstruct = marginalize(m)
        w = parameters(reduced, Xoshiro(42))
        v = reconstruct(Xoshiro(3), w)
        @test logjoint(m, v) ≈ logjoint(reduced, w) + logjoint(p, v)
        @test return_value(m, v) == return_value(p, v)
    end
end

@testset "Analytic marginal and conditional" begin
    @wren function unknown_variance(y)
        v ~ InverseGamma(3.0, 1.0)
        μ ~ Normal(1.0, sqrt(v/2))
        @observe @iid y ~ Normal(μ, sqrt(v))
    end
    m = unknown_variance([2.0, 4.0])
    p = posterior(m)
    v = VarNamedTuple(v=2.0, μ=0.25)
    @test logjoint(p, v) ≈
          logdensityof(InverseGamma(4.0, 4.0), 2.0) +
          logdensityof(Normal(2.0, sqrt(0.5)), 0.25)
    @test logjoint(m, v) - logjoint(marginalize(m, :μ).model, v) ≈
          logdensityof(Normal(2.0, sqrt(0.5)), 0.25)

    @wren function schools(y, s)
        μ ~ Normal()
        τ ~ Exponential()
        @iid z ~ Normal() size=length(y)
        @track θ = z .* τ .+ μ
        @batch for i in eachindex(y)
            @observe y[i] ~ Normal(θ[i], s[i])
        end
        return θ
    end
    y, s = [1.0, 2.0, -0.5], [0.2, 0.5, 2.0]
    m = schools(y, s)
    small, draw = marginalize(m, :z)
    v = VarNamedTuple(μ=0.1, τ=0.7)
    r = hypot.(s, 0.7)
    @test loglikelihood(small, v) ≈ sum(logdensityof.(Normal.(0.1, r), y))
    f = draw(Xoshiro(4), v)
    @test f[@vn(μ)] == 0.1 && f[@vn(τ)] == 0.7
    expected = independent(Normal.(0.7 .* (y .- 0.1) ./ r .^ 2, s ./ r))
    @test f[@vn(z)] ≈ rand(Xoshiro(4), expected)
    @test logjoint(m, f) ≈ logjoint(small, v) + logdensityof(expected, f[@vn(z)])
    @test_throws ArgumentError posterior(m)
    check_marginal(small)

    @wren function integrated(y, s)
        μ ~ Normal()
        τ ~ Exponential()
        for i in eachindex(y)
            @observe y[i] ~ Normal(μ, hypot(τ, s[i]))
        end
    end
    data = collect(1.0:12)
    errors = repeat([0.3, 0.8, 0.3], 4)
    grouped, conditional = marginalize(schools(data, errors), :z)
    check_marginal(grouped, integrated(data, errors))
    widths = hypot.(errors, v[@vn(τ)])
    laws = Normal.(0.7 .* (data .- 0.1) ./ widths .^ 2, errors ./ widths)
    @test conditional(Xoshiro(4), v)[@vn(z)] ≈ rand(Xoshiro(4), independent(laws))

    @wren function noisy(y)
        σ ~ Exponential()
        @iid z ~ Normal() size=length(y)
        @batch for i in eachindex(y)
            @observe y[i] ~ Normal(z[i], σ)
        end
    end
    small, draw = marginalize(noisy(y), :z)
    v = VarNamedTuple(σ=1.0)
    @test loglikelihood(small, v) ≈ logdensityof(iid(Normal(0.0, sqrt(2.0)), length(y)), y)
    expected = independent(Normal.(y ./ 2, sqrt(0.5)))
    @test draw(Xoshiro(4), v)[@vn(z)] ≈ rand(Xoshiro(4), expected)
    @wren function shared(y)
        σ ~ Exponential()
        @observe @iid y ~ Normal(0.0, hypot(1.0, σ))
    end
    check_marginal(small, shared(y))

    @wren function hierarchical(y)
        a ~ Exponential()
        p ~ Beta(a, 2.0)
        @observe @iid y ~ Bernoulli(p)
    end
    m = hierarchical([1, 0, 1])
    small, draw = marginalize(m)
    v = VarNamedTuple(a=3.0)
    @test loglikelihood(small, v) ≈ log(3*4*2/(5*6*7))
    @test_throws ArgumentError posterior(m)

    # Refit the same model with different observations. The sampler can
    # reuse compiled methods while each fit owns both of its summaries.
    other, restore = marginalize(hierarchical([0, 0]))
    @test typeof(other) === typeof(small)
    @test typeof(restore) === typeof(draw)
    @test loglikelihood(other, v) ≈ log(2*3/(5*6))
    @test loglikelihood(deepcopy(small), v) ≈ log(3*4*2/(5*6*7))
    rng=Xoshiro(4)
    check_beta_draws([restore(rng, v)[@vn(p)] for _ in 1:4000], 3.0, 4.0)
    check_beta_draws([draw(rng, v)[@vn(p)] for _ in 1:4000], 5.0, 3.0)

    @wren function lines(y, g, x)
        t ~ Exponential()
        @iid a ~ Normal(1.0, t) size=2
        @iid b ~ Normal(0.0, 2.0) size=2
        @track μ = a[g] .+ b[g] .* x
        @batch for i in eachindex(y)
            @observe y[i] ~ Normal(μ[i], 1.0)
        end
        return μ
    end
    # The first group has no slope information. The second has orthogonal columns.
    m = lines([1.0, 2.0, 3.0, 4.0], [1, 1, 2, 2], [0.0, 0.0, -1.0, 1.0])
    small, draw = marginalize(m)
    v = VarNamedTuple(t=1.5)
    params = draw(Xoshiro(3), v)
    a = independent(Normal.([3+1/2.25, 7+1/2.25] ./ (2+1/2.25), inv(sqrt(2+1/2.25))))
    b = independent([Normal(0.0, 2.0), Normal(1/2.25, inv(sqrt(2.25)))])
    @test logjoint(m, params) ≈
          logjoint(small, v) +
          logdensityof(a, params[@vn(a)]) +
          logdensityof(b, params[@vn(b)])
    part = marginalize(m, :a)
    @test logjoint(part.model, params) ≈
          logjoint(m, params) - logdensityof(a, params[@vn(a)])
    @testset "Reconstruct a chain with scalar and vector sites" begin
        points = [VarNamedTuple(t=i/2, b=[i, j] ./ 3) for i in 1:3, j in 1:2]
        labels = (; iter_indices=5:2:9, chain_indices=[3, 7])
        chain = WrenCore.to_flexichain(points; labels...)
        rng, ref = Xoshiro(42), Xoshiro(42)
        restored = part.reconstruct(rng, chain)
        draws = map(p -> simulate(m, part.reconstruct(ref, p)), points)
        expected = WrenCore.to_flexichain(draws; labels...)
        @test FlexiChains.has_same_data(restored, expected)
        @test FlexiChains.parameters(restored) == FlexiChains.parameters(expected)
        @test FlexiChains.extras(restored) == FlexiChains.extras(expected)
        @test collect(FlexiChains.parameters_at(restored)) ==
              collect(FlexiChains.parameters_at(expected))
        @test FlexiChains.iter_indices(restored) == labels.iter_indices
        @test FlexiChains.chain_indices(restored) == labels.chain_indices
        @test rand(rng) == rand(ref)

        # Chains from other samplers can store one column per component.
        P = FlexiChains.Parameter
        data = Dict(
            P(@vn(t)) => fill(1.5, 1, 1),
            P(@vn(b[1])) => fill(0.1, 1, 1),
            P(@vn(b[2])) => fill(0.2, 1, 1),
        )
        indexed = FlexiChains.VNChain(
            1,
            1,
            data;
            structures=fill(VarNamedTuple(b=zeros(2)), 1, 1),
        )
        whole = WrenCore.to_flexichain(fill(VarNamedTuple(t=1.5, b=[0.1, 0.2]), 1, 1))
        @test FlexiChains.has_same_data(
            part.reconstruct(Xoshiro(2), indexed),
            part.reconstruct(Xoshiro(2), whole),
        )
    end
    same = lines([1.0, 2.0, 3.0, 4.0], [1, 1, 2, 2], [-1.0, 1.0, -1.0, 1.0])
    full = marginalize(same)
    slopes = independent([Normal(1/2.25, inv(sqrt(2.25))), Normal(1/2.25, inv(sqrt(2.25)))])
    @test logjoint(same, params) ≈
          logjoint(full.model, v) +
          logdensityof(a, params[@vn(a)]) +
          logdensityof(slopes, params[@vn(b)])
    check_marginal(small)
end

@testset "Gaussian regression behind a fixed switch" begin
    @wren function guarded(y, X, prior_only)
        @iid b ~ Normal() size=size(X, 2)
        a ~ TDist(3.0)
        σ ~ HalfTDist(3.0)
        @track intercept = a - sum(b)
        if !prior_only
            μ = a .+ X * b
            @batch for i in eachindex(y)
                @observe y[i] ~ Normal(μ[i], σ)
            end
        end
        return nothing
    end
    x = collect(-5.0:5.0)
    X = hcat(x, sin.(x))
    y = cos.(x)
    m = guarded(y, X, false)
    small, draw = marginalize(m)
    v = VarNamedTuple(a=0.25, σ=0.5)
    C = X * X' + 0.25I
    expected = MvNormalScale(fill(0.25, length(y)), cholesky(Symmetric(C)).L)
    @test loglikelihood(small, v) ≈ logdensityof(expected, y)
    full = draw(Xoshiro(2), v)
    @test tracked_quantities(m, full)[@vn(intercept)] ≈ 0.25 - sum(full[@vn(b)])
    points = fill(v, 2, 2)
    restored = draw(Xoshiro(3), WrenCore.to_flexichain(points))
    rng = Xoshiro(3)
    reference = map(p -> draw(rng, p), points)
    @test restored[@vn(b)] == map(p -> p[@vn(b)], reference)
    @test restored[:logjoint] ≈ map(p -> logjoint(m, p), reference)
    @test restored[@vn(intercept)] ≈ map(p -> 0.25 - sum(p[@vn(b)]), reference)
    check_marginal(small; point=[0.25, log(0.5)])
    @test_throws ArgumentError marginalize(guarded(y, X, true))

    @wren function rebound(y, active)
        μ ~ Normal()
        active = μ > 0
        if active
            @observe @iid y ~ Normal(μ)
        end
    end
    @test_throws ArgumentError marginalize(rebound(y, true))
end

@testset "Correlated slopes after Gaussian integration" begin
    @wren function partial_design(y, X, b)
        a ~ Normal()
        @iid δ ~ Laplace(0.0, b) size=size(X, 2)
        σ ~ HalfNormal()
        μ=a .+ X*δ
        @batch for i in eachindex(y)
            @observe y[i] ~ Normal(μ[i], σ)
        end
    end
    x=collect(-6.0:6.0)
    X=hcat(x, x .+ sin.(x))
    point=VarNamedTuple(δ=[0.6, -0.5], σ=0.3)
    small, restore=marginalize(partial_design(cos.(x), X, 0.5))
    fast=optimize_model(small; aggressive=true)
    source=FromValues(point)
    ref=VecModel(small, AutoForwardDiff(); latent_source=source)
    vm=VecModel(fast, nothing; latent_source=source)
    @test vm.sample!=ref.sample
    @test parameters(vm, vm.sample)[@vn(δ)]≈point[@vn(δ)]
    @test logjoint(fast, point)≈logjoint(small, point)
    @test restore(Xoshiro(1), parameters(vm, vm.sample))[@vn(a)]≈restore(Xoshiro(1), point)[@vn(
        a
    )]
    # Read the basis from the public vector map, independent of the fit.
    column(z) = parameters(vm, z)[@vn(δ)]
    B=hcat(column([1.0, 0.0, 0.0]), column([0.0, 1.0, 0.0]))
    jac=log(abs(B[1, 1]*B[2, 2]-B[1, 2]*B[2, 1]))
    target(z) = lp(ref, [B*z[1:2]; z[3]])+jac
    for ad in ALL_BACKENDS
        v=VecModel(fast, ad; latent_source=source)
        for u in (vm.sample, vm.sample .+ 0.3)
            score, g=lp_and_grad(v, u)
            @test score≈target(u)
            @test g≈ForwardDiff.gradient(target, u)
        end
    end
    for design in (X, hcat(x, x .^ 2))
        m=marginalize(partial_design(cos.(x), design, 0.5)).model
        z=vector_parameters(
            VecModel(optimize_model(m; aggressive=true), nothing; latent_source=source),
            source,
        )
        @test z≈(design===X ? vm.sample : ref.sample)
    end
    exact=marginalize(partial_design(2 .* x, X, 0.5)).model
    plain=VecModel(optimize_model(exact; aggressive=true), nothing; latent_source=source)
    @test plain.sample≈ref.sample
    @wren function retained_normal(y, X)
        a ~ Normal()
        @iid δ ~ Normal() size=size(X, 2)
        μ=a .+ X*δ
        @batch for i in eachindex(y)
            @observe y[i] ~ Normal(μ[i], 0.5)
        end
    end
    reduced=marginalize(retained_normal(cos.(x), X), :a).model
    prior=VarNamedTuple(δ=point[@vn(δ)])
    rotated=VecModel(
        optimize_model(reduced; aggressive=true),
        nothing;
        latent_source=FromValues(prior),
    )
    @test rotated.sample != prior[@vn(δ)]
    @test parameters(rotated, rotated.sample)[@vn(δ)]≈prior[@vn(δ)]
end

@testset "Eliminate means before their shared variance" begin
    @wren function shared(y, w, z)
        v ~ InverseGamma(3.0, 1.0)
        a ~ Normal(1.0, sqrt(v/2))
        b ~ Normal(0.0, sqrt(v))
        @observe @iid y ~ Normal(a, sqrt(v))
        @observe @iid w ~ LogNormal(b, sqrt(v))
        @observe @iid z ~ Normal(0.0, sqrt(v))
    end
    m = shared([2.0, 4.0], exp.([0.0, 2.0]), [-1.0, 1.0])
    # The three residual rates are 3, 4/3 and 1, respectively.
    law = InverseGamma(6.0, 19/3)
    v = VarNamedTuple(v=2.0, a=0.25, b=-1.0)
    post =
        logdensityof(law, 2.0) +
        logdensityof(Normal(2.0, sqrt(0.5)), 0.25) +
        logdensityof(Normal(2/3, sqrt(2/3)), -1.0)
    @test logjoint(posterior(m), v) ≈ post
    for names in ((), (:b, :v, :a))
        small, draw = marginalize(m, names...)
        @test isempty(parameters(small, Xoshiro(1)))
        @test logjoint(small, Xoshiro(1)) ≈ logjoint(m, v) - post
        rng = Xoshiro(3)
        draws=[draw(rng, VarNamedTuple()) for _ in 1:4000]
        # The standardized means are independent standard Normals.
        s=[p[@vn(v)] for p in draws]
        a=([p[@vn(a)] for p in draws] .- 2) ./ sqrt.(s ./ 4)
        b=([p[@vn(b)] for p in draws] .- 2/3) ./ sqrt.(s ./ 3)
        @test abs(mean((19/3) ./ s)-6)<5sqrt(6/length(s))
        for z in (a, b)
            @test abs(mean(z))<5/sqrt(length(z))
            @test abs(mean(abs2, z)-1)<5sqrt(2/length(z))
        end
        @test abs(mean(a .* b))<5/sqrt(length(s))
    end
    refit = marginalize(shared([1.0, 3.0], exp.([0.0, 2.0]), [-1.0, 1.0]))
    @test typeof(refit) === typeof(marginalize(m))
    @test logjoint(refit.model, Xoshiro(1)) != logjoint(marginalize(m).model, Xoshiro(1))
    @test_throws ArgumentError marginalize(m, :v, :b)
    @test logjoint(marginalize(m, :a, :b).model, v) ≈
          logjoint(m, v) - post + logdensityof(law, 2.0)

    @wren function extra(y)
        v ~ InverseGamma(3.0, 1.0)
        a ~ Normal(1.0, sqrt(v/2))
        @observe @iid y ~ Normal(a, sqrt(v))
        @addloglikelihood -v
    end
    m = extra([2.0, 4.0])
    @test logjoint(marginalize(m).model, v) ≈
          logjoint(m, v) - logdensityof(Normal(2.0, sqrt(0.5)), 0.25)
    @test_throws ArgumentError marginalize(m, :v, :a)
end

@testset "Gaussian regression with flat priors" begin
    @wren function regression(y, X)
        @iid β ~ Flat() size=size(X, 2)
        μ = X * β
        σ ~ PositiveFlat()
        @batch for i in eachindex(y)
            @observe y[i] ~ Normal(μ[i], σ)
        end
        return μ
    end
    X = [1.0 -1.0; 1.0 0.0; 1.0 1.0; 1.0 2.0; 1.0 3.0]
    y = [2.0, 1.0, 3.0, 1.0, 2.0]
    m = regression(y, X)
    p = posterior(m)
    r = marginalize(m)
    # X'X has determinant 50. The fit is constant, with residual sum of squares 2.8.
    sigma = 1.4
    v = VarNamedTuple(σ=sigma)
    @test logjoint(r.model, v) ≈ -3*log(sigma*sqrt(2π)) - log(50)/2 - 1.4/sigma^2
    params = r.reconstruct(Xoshiro(4), v)
    @test return_value(p, params) ≈ X * params[@vn(β)]
    @test logjoint(p, params) ≈
          logjoint(m, params) - logjoint(r.model, v) +
          logdensityof(InverseGamma(1.0, 1.4), sigma^2) +
          log(2*sigma)
    @test parameters(p, Xoshiro(2))[@vn(σ)] ≈ sqrt(rand(Xoshiro(2), InverseGamma(1.0, 1.4)))
    # The independent draw uses the Gamma precision directly. The slope
    # contrast is Normal after dividing by the sampled scale.
    samples=posterior_draws(Xoshiro(2), m, 4000)
    @test keys(NamedTuple(first(samples)))==(:β, :σ)
    @test samples[1:4]==posterior_draws(Xoshiro(2), m, 4)
    precision=map(s->1.4/s[@vn(σ)]^2, samples)
    slope=map(s->sqrt(10)*s[@vn(β)][2]/s[@vn(σ)], samples)
    @test abs(mean(precision)-1)<5/sqrt(length(samples))
    @test abs(mean(abs2, slope)-1)<5sqrt(2/length(samples))
    @test abs(mean(precision .* slope))<5sqrt(2/length(samples))
    @test_throws ArgumentError posterior(regression(y, ones(5, 2)))
    @test_throws ArgumentError posterior(regression(ones(5), X))

    @wren function indexed(y, x)
        @iid β ~ Flat() size=2
        σ ~ PositiveFlat()
        μ = β[2] .* x .+ β[1]
        @batch for i in eachindex(y)
            @observe y[i] ~ Normal(μ[i], σ)
        end
    end
    z = [0, 0, 1, 1, 1]
    matrix = regression(y, hcat(ones(5), z))
    @test logjoint(posterior(indexed(y, z)), params) ≈ logjoint(posterior(matrix), params)
    @test logjoint(marginalize(indexed(y, z)).model, v) ≈
          logjoint(marginalize(matrix).model, v)
    @test_throws ArgumentError posterior(indexed(y, ones(5)))
end

@testset "Normal prior on a rank deficient design" begin
    @wren function ridge(y, X, s)
        @iid β ~ Normal(1.0, 2.0) size=size(X, 2)
        μ = X * β
        @batch for i in eachindex(y)
            @observe y[i] ~ Normal(μ[i], s)
        end
        return μ
    end
    m = ridge([1.0, 2.0, 3.0], ones(3, 2), 1.0)
    p = posterior(m)
    v = VarNamedTuple(β=[1.5, 0.5])
    # Only the sum of coefficients is informed. The contrast keeps its prior.
    @test logjoint(p, v) ≈
          logdensityof(Normal(0.0, 2.0), 1/sqrt(2)) + logdensityof(Normal(0.0, 0.4), 0.0)
    @test logjoint(marginalize(m).model, Xoshiro(1)) ≈ logjoint(m, v)-logjoint(p, v)
end

@testset "Known shapes and a shared parameter" begin
    @wren function shapes(y, r, k)
        t ~ InverseGamma(2.0, 1.0)
        q ~ Gamma(2.0, 1.0)
        p ~ Beta(2.0, 1.0)
        for i in eachindex(y)
            @observe y[i] ~ Gamma(r[i], t)
        end
        for i in eachindex(y)
            @observe y[i] ~ InverseGamma(r[i], q)
        end
        for i in eachindex(k)
            @observe k[i] ~ NegativeBinomial(r[i], p)
        end
    end
    m = shapes([0.5, 1.0, 2.0], [1.0, 2.0, 3.0], [0, 2, 1])
    check_model(m)
    v = VarNamedTuple(t=1.0, q=0.6, p=0.2)
    expected =
        logdensityof(InverseGamma(8.0, 4.5), 1.0) +
        logdensityof(Gamma(8.0, inv(4.5)), 0.6) +
        logdensityof(Beta(8.0, 4.0), 0.2)
    @test logjoint(posterior(m), v) ≈ expected
    @test logjoint(marginalize(m).model, Xoshiro(2)) ≈ logjoint(m, v)-expected
    @test_throws ArgumentError marginalize(shapes([0.5, 1.0], [1.0, 0.0], [0, 2]))

    @wren function durations_by_shape(y, r)
        t ~ InverseGamma(2.0, 1.0)
        for i in eachindex(y)
            @observe y[i] ~ Gamma(r[i], t)
        end
    end
    # At zero the shape-one density is 1/t even though log(y) is infinite.
    m = durations_by_shape([0.0, 3.0], [1.0, 2.0])
    @test logjoint(marginalize(m).model, Xoshiro(4)) ≈ log(72/1024)
end

@testset "Exponential waiting times with exposures" begin
    @wren function times(y, e)
        t ~ InverseGamma(2.0, 1.0)
        r ~ Gamma(2.0, 1.0)
        for i in eachindex(y)
            @observe y[i] ~ Exponential(t/e[i])
        end
        for i in eachindex(y)
            @observe y[i] ~ Exponential(inv(r*e[i]))
        end
    end
    m = times([0.0, 1.5], [2.0, 4.0])
    fast = check_model(m)
    point = VarNamedTuple(t=2.0, r=0.5)
    # Each factor has total exposure-weighted time 6 and Jacobian 2 * 4.
    @test loglikelihood(fast, point) ≈ 2*(log(2.0)-3.0)
    @test logjoint(posterior(m), point) ≈
          logdensityof(InverseGamma(4.0, 7.0), 2.0) + logdensityof(Gamma(4.0, 1/7), 0.5)
    @test logjoint(marginalize(m).model, Xoshiro(2)) ≈ 2log(48/7^4)
    @test_throws ArgumentError marginalize(times([1.0, 2.0], [2.0, 0.0]))
end

@testset "Independent count blocks" begin
    @wren function players(y, n, g)
        a ~ Exponential()
        @iid p ~ Beta(a, 1.0) size=4
        for i in eachindex(y)
            @observe y[i] ~ Binomial(n[i], p[g[i]])
        end
    end
    check_model(players([1, 0, 1, 1], Int32[1, 1, 2, 2], [3, 1, 3, 1]))
    # Groups 1 and 3 each have one win and one loss, but the binomial
    # coefficients differ. The other two groups must retain their priors.
    m = players([1, 1, 0], Int32[1, 2, 1], [3, 1, 3])
    small, draw = marginalize(m, :p)
    v = VarNamedTuple(a=1.0)
    @test loglikelihood(small, v) ≈ -log(18.0)
    params = draw(Xoshiro(2), v)
    law = independent([Beta(2.0, 2.0), Beta(), Beta(2.0, 2.0), Beta()])
    @test logjoint(m, params) ≈ logjoint(small, v) + logdensityof(law, params[@vn(p)])
    for ad in (DEFAULT_AD, REACTANT_AD)
        _, g = lp_and_grad(VecModel(small, ad), [0.0])
        @test only(g) ≈ 1/3
    end
    @test_throws ArgumentError marginalize(players([1, 1], [1, 1], [0, 2]))
    @test_throws ArgumentError marginalize(players([1, 2], [1, 1], [1, 2]))

    @wren function arrivals(y, g)
        @iid r ~ Gamma(2.0, 2.0) size=4
        for i in eachindex(y)
            @observe y[i] ~ Poisson(r[g[i]])
        end
    end
    m = arrivals([1, 2, 1, 0], [3, 1, 3, 1])
    post = posterior(m)
    v = VarNamedTuple(r=[1.0, 2.0, 3.0, 4.0])
    law = independent(Gamma.([4.0, 2.0, 4.0, 2.0], [0.4, 2.0, 0.4, 2.0]))
    @test logjoint(post, v) ≈ logdensityof(law, v[@vn(r)])
    @test logjoint(m, v)-logjoint(post, v) ≈ 2log(24/625)-log(2.0)

    @wren function flips(y)
        @iid p ~ Beta() size=4
        for i in eachindex(y)
            @observe y[i] ~ Bernoulli(p[i])
        end
    end
    m = flips(BitVector([1, 0, 1]))
    @test logjoint(marginalize(m).model, Xoshiro(4)) ≈ 3log(0.5)
end

@testset "Grouped variances and precisions" begin
    @wren function errors(y, m, g)
        @iid v ~ InverseGamma(2.0, 3.0) size=3
        @batch for i in eachindex(y)
            @observe y[i] ~ Normal(m[i], sqrt(v[g[i]]))
        end
    end
    @wren function log_errors(y, m, g)
        @iid v ~ Gamma(2.0, 0.5) size=3
        for i in eachindex(y)
            @observe y[i] ~ LogNormal(m[i], inv(sqrt(v[g[i]])))
        end
    end
    y, m, g=[-1.0, 2.0, 4.0], [1.0, 0.0, 1.0], Int32[3, 1, 3]
    # The middle group is empty. The others have squared errors 4 and 13.
    a, b=[2.5, 2.0, 3.0], [5.0, 3.0, 9.5]
    point=VarNamedTuple(v=[1.0, 2.0, 3.0])
    for (model, laws) in (
        (errors(y, m, g), InverseGamma.(a, b)),
        (log_errors(exp.(y), m, g), Gamma.(a, inv.(b .- 1))),
    )
        post=posterior(model)
        density=logdensityof(independent(laws), point[@vn(v)])
        @test logjoint(post, point)≈density
        @test logjoint(marginalize(model).model, Xoshiro(4))≈logjoint(model, point)-density
    end
    @test_throws ArgumentError marginalize(errors(y, m, [1, 4, 1]))
    @test_throws ArgumentError marginalize(log_errors([1.0, 2.0, 0.0], m, g))
    # Subtract in the observation type before promoting by the scale.
    for (x, z) in (([2^24+1], Float32[2^24]), (UInt8[1], UInt8[2]))
        model=errors(x, z, [1])
        post=posterior(model)
        @test logjoint(marginalize(model).model, Xoshiro(2))≈logjoint(model, point)-logjoint(
            post,
            point,
        )
    end
    @wren function common(y, m)
        v ~ InverseGamma(2.0, 3.0)
        @observe @iid y ~ Normal(m, sqrt(v))
    end
    model=common([2^24+1], Float32(2^24))
    @test logjoint(posterior(model), VarNamedTuple(v=2.0))≈logdensityof(
        InverseGamma(2.5, 3.0),
        2.0,
    )
    @wren function scales(y, g)
        @iid b ~ Exponential(0.5) size=3
        for i in eachindex(y)
            @observe y[i] ~ Laplace(1.0, 1/b[g[i]])
        end
    end
    law=independent(Gamma.([2.0, 1.0, 3.0], [1/3, 1/2, 1/7]))
    @test logjoint(posterior(scales(y, g)), VarNamedTuple(b=point[@vn(v)]))≈logdensityof(
        law,
        point[@vn(v)],
    )
end

@testset "Independent scales with a common shape" begin
    @wren function variance(y, g)
        a ~ Exponential(2.0)
        @iid v ~ InverseGamma(a, 2.0) size=3
        for i in eachindex(y)
            @observe y[i] ~ Normal(0.0, sqrt(v[g[i]]))
        end
    end
    @wren function precision(y, g)
        a ~ Exponential(2.0)
        @iid v ~ Gamma(a, 0.5) size=3
        for i in eachindex(y)
            @observe y[i] ~ Normal(0.0, inv(sqrt(v[g[i]])))
        end
    end
    # Each occupied group adds one to the shape. Its normalizer ratio is a.
    @wren function evidence()
        a ~ Exponential(2.0)
        @addloglikelihood 2log(a)-2log(2π)+2a*log(2.0)-(a+1)*log(7*4.5)
    end
    y=[-1.0, 2.0, -3.0, 1.0]
    g=[1, 3, 1, 3]
    # a+1 can round to a even though the ratio of normalizers is a.
    concentrated=marginalize(variance(zeros(2), [1, 1]), :v).model
    @test loglikelihood(concentrated, VarNamedTuple(a=2.0^53))≈log(2.0^53)-log(4π)
    for (model, rate) in ((variance(y, g), false), (precision(y, g), true))
        small, draw=marginalize(model, :v)
        check_marginal(small, evidence())
        for a in (0.25, 2.0, 5.0)
            point=VarNamedTuple(; a)
            v=draw(Xoshiro(42), point)
            shape, θ=[a+1, a, a+1], [7.0, 2.0, 4.5]
            laws=rate ? Gamma.(shape, inv.(θ)) : InverseGamma.(shape, θ)
            @test logjoint(model, v)≈logjoint(small, point)+logdensityof(
                independent(laws),
                v[@vn(v)],
            )
        end
    end
end

@testset "Laplace scale with an unknown location" begin
    @wren function robust(y)
        m ~ Normal()
        b ~ InverseGamma(2.0, 3.0)
        @observe @iid y ~ Laplace(m, b)
    end
    @wren function reference(y)
        m ~ Normal()
        @addloglikelihood log(120*9/16)-6*log(3+sum(abs, y .- m))
    end
    y=[0.0, 2.0, 2.0, 5.0]
    model=robust(y)
    small, draw=marginalize(model, :b)
    check_marginal(small, reference(y))
    for m in (-1.0, 2.0, 3.0)
        point=VarNamedTuple(; m)
        v=draw(Xoshiro(5), point)
        law=InverseGamma(6.0, 3+sum(abs, y .- m))
        @test logjoint(model, v)≈logjoint(small, point)+logdensityof(law, v[@vn(b)])
    end
    @wren function self_dependent(y)
        b ~ InverseGamma(2.0, 3.0)
        @observe @iid y ~ Laplace(b, b)
    end
    @test_throws ArgumentError marginalize(self_dependent(y), :b)
end

@testset "Hierarchical counts across sites" begin
    @wren function risks(y, n, k, r, g)
        a ~ Exponential()
        @iid p ~ Beta(a, 2.0) size=3
        @batch for i in eachindex(y)
            @observe y[i] ~ Binomial(n[i], p[g[i]])
            @observe k[i] ~ NegativeBinomial(r[i], p[g[i]])
        end
    end
    m = risks([1, 0, 1], [2, 1, 3], [0, 2, 1], [1.5, 2.0, 0.5], [1, 3, 1])
    small, draw = marginalize(m, :p)
    v = VarNamedTuple(a=1.5)
    params = draw(Xoshiro(2), v)
    law = independent([Beta(5.5, 6.0), Beta(1.5, 2.0), Beta(3.5, 5.0)])
    @test logjoint(m, params) ≈ logjoint(small, v) + logdensityof(law, params[@vn(p)])
    # Check the sampled probabilities too. The middle group has no data.
    rng=Xoshiro(29)
    draws=[draw(rng, v)[@vn(p)] for _ in 1:4000]
    for (i, d) in pairs(law.components)
        check_beta_draws(getindex.(draws, i), d.α, d.β)
    end
    check_marginal(small; point=[0.2])
    @wren function arrivals(y, g, e)
        @iid λ ~ Gamma(2.0, 2.0) size=3
        for i in eachindex(y)
            @observe y[i] ~ Poisson(λ[g[i]] * e[i])
        end
    end
    m = arrivals([1, 0, 2], [1, 2, 1], [0.5, 0.0, 2.0])
    post = posterior(m)
    v = VarNamedTuple(λ=[2.0, 0.5, 1.0])
    law = independent([Gamma(5.0, 1/3), Gamma(2.0, 2.0), Gamma(2.0, 2.0)])
    @test logjoint(post, v) ≈ logdensityof(law, v[@vn(λ)])
    @test logjoint(m, v) ≈ logjoint(post, v) + logjoint(marginalize(m).model, Xoshiro(2))
    @test_throws ArgumentError posterior(arrivals([1, 2], [1, 2], [1.0, 0.0]))

    @wren function sparse(y, g, e)
        @iid λ ~ Gamma(1000.0f0, 1.0f0) size=10
        for i in eachindex(y)
            @observe y[i] ~ Poisson(λ[g[i]] * e[i])
        end
    end
    # Empty groups integrate to one. A zero count over positive exposure
    # still changes the posterior rate.
    for exposure in (0.0, 0.001)
        result = marginalize(sparse([0], [1], [exposure]))
        @test logjoint(result.model, Xoshiro(2)) ≈ -1000log1p(exposure)
    end
end

@testset "Crossed Gaussian effects" begin
    @wren function grid(y, g, h)
        m ~ Normal(0.3, 0.4)
        t ~ Exponential()
        σ ~ Exponential()
        @iid a ~ Normal(2*m, t) size=2
        @iid b ~ Normal(-0.2, 0.7) size=3
        @track fitted = a[g] .+ b[h]
        @batch for i in eachindex(y)
            @observe y[i] ~ Normal(fitted[i], σ)
        end
        return nothing
    end
    g = repeat([1, 2], 6)
    h = repeat([1, 2, 3], 4)
    y = sin.(1:12)
    m = grid(y, g, h)
    small, restore = marginalize(m)
    v = VarNamedTuple(t=0.6, σ=0.8)
    C = 0.8^2*I + 0.6^2 .* (g .== g') + 0.7^2 .* (h .== h')
    expected = MvNormalScale(fill(0.4, 12), cholesky(Symmetric(C .+ 0.8^2)).L)
    @test loglikelihood(small, v) ≈ logdensityof(expected, y)
    check_marginal(small; point=log.([0.6, 0.8]))
    full = restore(Xoshiro(4), v)
    # The first mean has the column variance as extra observation noise.
    # The row difference only sees the six observations per row.
    rng = Xoshiro(4)
    va = 0.8^2 + 0.6^2/2
    vb = 0.7^2/3 + 0.8^2/12
    post = Normal(0.6 + va/(va+vb)*(mean(y)-0.4), sqrt(va*vb/(va+vb)))
    @test mean(full[@vn(a)]) ≈ rand(rng, post)
    z = randn(rng, 2)
    shrink = 0.6^2/(0.6^2+0.8^2/6)
    δ = mean(y[g .== 2])-mean(y[g .== 1])
    @test diff(full[@vn(a)]) ≈ shrink*δ .+ 0.6*sqrt(1-shrink) .* diff(z)
    part = marginalize(m, :a, :b).model
    prior = MvNormalScale(fill(2*full[@vn(m)]-0.2, 12), cholesky(Symmetric(C)).L)
    @test loglikelihood(part, full) ≈ logdensityof(prior, y)
    @test tracked_quantities(m, full)[@vn(fitted)] ≈ full[@vn(a)][g] .+ full[@vn(b)][h]
    @test_throws ArgumentError marginalize(grid(y, g, [1; h[1:(end-1)]]), :a, :b)

    @wren function interaction(y, g, h)
        @iid a ~ Normal() size=2
        @iid b ~ Normal() size=3
        μ = a[g] .* b[h]
        @batch for i in eachindex(y)
            @observe y[i] ~ Normal(μ[i], 1.0)
        end
    end
    @test_throws ArgumentError marginalize(interaction(y, g, h), :a, :b)
end

@testset "Gaussian population means" begin
    @wren function population(y, g, x)
        ma ~ Normal(1.0, 2.0)
        mb ~ Normal(-0.5, 1.5)
        τ ~ Exponential()
        @iid a ~ Normal(ma, τ) size=2
        @iid b ~ Normal(mb, 0.5) size=2
        μ = a[g] .+ b[g] .* x
        @batch for i in eachindex(y)
            @observe y[i] ~ Normal(μ[i], 1.0)
        end
        return ma, mb
    end
    x = repeat([-1.0, 1.0], 2)
    y = [2.0, 0.0, 1.0, 4.0]
    g = [1, 1, 2, 2]
    m = population(y, g, x)
    small, draw = marginalize(m)
    v = VarNamedTuple(τ=0.75)
    # Integrate all six Gaussian sites in observation space independently.
    Z = Float64.(g .== g')
    C = I + 0.75^2 .* Z .+ 4.0 .+ (0.25 .* Z .+ 1.5^2) .* (x*x')
    expected = MvNormalScale(1 .- 0.5 .* x, cholesky(Symmetric(C)).L)
    @test loglikelihood(small, v) ≈ logdensityof(expected, y)
    check_marginal(small; point=[log(0.75)])
    full = draw(Xoshiro(16), v)
    # Each mean uses the average of two noisy coefficient estimates.
    function updated(m, s, t, estimate)
        precision = 1/s^2 + 2/(t^2+0.5)
        return Normal((m/s^2 + 2estimate/(t^2+0.5))/precision, inv(sqrt(precision)))
    end
    da = updated(1.0, 2.0, 0.75, mean(y))
    db = updated(-0.5, 1.5, 0.5, mean(x .* y))
    rng = Xoshiro(16)
    @test full[@vn(ma)] ≈ rand(rng, da)
    @test full[@vn(mb)] ≈ rand(rng, db)
    effects = marginalize(m, :a, :b).model
    @test logjoint(effects, full) ≈
          logjoint(small, v) +
          logdensityof(da, full[@vn(ma)]) +
          logdensityof(db, full[@vn(mb)])
    @test logjoint(marginalize(m, :ma, :a, :b).model, full) ≈
          logjoint(small, v) + logdensityof(db, full[@vn(mb)])
    @test_throws ArgumentError marginalize(population(y, g, x .+ 1), :ma, :a, :b)
    @test_throws ArgumentError marginalize(population(y, [1, 1, 1, 2], x), :ma, :a, :b)

    uneven = [1, 1, 1, 2]
    column = [0, 1, 2, 0]
    model = population(y, uneven, column)
    mixed, restore = marginalize(model)
    G = Float64.(uneven .== uneven')
    C = I + 0.75^2 .* G .+ 4.0 .+ (0.25 .* G .+ 1.5^2) .* (column*column')
    law = MvNormalScale(1 .- 0.5 .* column, cholesky(Symmetric(C)).L)
    @test loglikelihood(mixed, v) ≈ logdensityof(law, y)
    check_marginal(mixed; point=[log(0.75)])
    point = restore(Xoshiro(4), v)
    @test return_value(model, point) == (point[@vn(ma)], point[@vn(mb)])
    # Condition the two population means on all four readings at once.
    X = hcat(ones(4), column)
    V = Diagonal([4.0, 1.5^2])
    m0 = [1.0, -0.5]
    gain = V*X'/C
    center = m0 + gain*(y-X*m0)
    cov = V - gain*X*V
    joint = MvNormalScale(center, cholesky(Symmetric(cov)).L)
    parents = [point[@vn(ma)], point[@vn(mb)]]
    effects = marginalize(model, :a, :b).model
    @test logjoint(effects, point) ≈ logjoint(mixed, v)+logdensityof(joint, parents)
    rng=Xoshiro(4)
    @test point[@vn(mb)] ≈ rand(rng, Normal(center[2], sqrt(cov[2, 2])))
    shift = cov[1, 2]/cov[2, 2]
    da = Normal(center[1]+shift*(parents[2]-center[2]), sqrt(cov[1, 1]-shift*cov[1, 2]))
    @test point[@vn(ma)] ≈ rand(rng, da)

    @wren function slopes(y, g, x)
        a ~ Normal(1.0, 2.0)
        mb ~ Normal(-0.5, 1.5)
        @iid z ~ Normal() size=2
        @track b = mb .+ 0.5 .* z
        μ = a .+ x .* b[g]
        @batch for i in eachindex(y)
            @observe y[i] ~ Normal(μ[i], 1.0)
        end
    end
    model = slopes(y, uneven, column)
    mixed, restore = marginalize(model)
    law = MvNormalScale(1 .- 0.5 .* column, cholesky(Symmetric(C - 0.75^2 .* G)).L)
    @test loglikelihood(mixed, VarNamedTuple()) ≈ logdensityof(law, y)
    # The second group's column is zero, so its slope still has its prior.
    rng = Xoshiro(35)
    draws = [restore(rng, VarNamedTuple())[@vn(z)][2] for _ in 1:1000]
    @test abs(mean(draws)) < 5/sqrt(length(draws))

    @wren function locations(y, g)
        m ~ Normal()
        @iid a ~ Normal(m) size=2
        @batch for i in eachindex(y)
            @observe y[i] ~ Normal(a[g[i]], 1.0)
        end
    end
    simple = marginalize(locations(y, g), :m, :a)
    law = MvNormalScale(zeros(4), cholesky(Symmetric(I + Z .+ 1)).L)
    @test logjoint(simple.model, VarNamedTuple()) ≈ logdensityof(law, y)
    uneven = [1, 1, 1, 2]
    simple = marginalize(locations(y, uneven), :m, :a)
    covariance = I + Float64.(uneven .== uneven') .+ 1
    law = MvNormalScale(zeros(4), cholesky(Symmetric(covariance)).L)
    @test logjoint(simple.model, VarNamedTuple()) ≈ logdensityof(law, y)
end

@testset "Inline group effects" begin
    @wren function effects(y, g, x)
        t ~ Exponential()
        @iid a ~ Normal(0.0, t) size=2
        @iid b ~ Normal() size=2
        for i in eachindex(y)
            @observe y[i] ~ Normal(a[g[i]] + b[g[i]] * x[i], 1.0)
        end
    end
    model = effects([1.0, 3.0, 2.0, 4.0], [1, 1, 2, 2], [-1.0, 1.0, -1.0, 1.0])
    check_model(model)
    small, draw = marginalize(model, :a, :b)
    v = VarNamedTuple(t=1.0)
    params = draw(Xoshiro(3), v)
    a = independent(Normal.([4/3, 2.0], sqrt(1/3)))
    b = iid(Normal(2/3, sqrt(1/3)), 2)
    @test logjoint(model, params) ≈
          logjoint(small, v) +
          logdensityof(a, params[@vn(a)]) +
          logdensityof(b, params[@vn(b)])
end

@testset "Group intercepts with shared slopes" begin
    @wren function single_slope(y, g, x)
        @iid a ~ Normal() size=2
        b ~ Normal()
        μ = a[g] .+ b .* x
        @batch for i in eachindex(y)
            @observe y[i] ~ Normal(μ[i], 1.0)
        end
    end
    column = [0, 1, 9, 0, 0, 0]
    groups = [1, 1, 1, 1, 2, 2]
    readings = sin.(column)
    small, restore = marginalize(single_slope(readings, groups, column))
    C = I + Float64.(groups .== groups') + column * column'
    d = MvNormalScale(zeros(6), cholesky(Symmetric(C)).L)
    @test loglikelihood(small, VarNamedTuple()) ≈ logdensityof(d, readings)

    # A centered prior correction of order 1e18 can erase the reading.
    @wren function precise(y, g, x)
        @iid a ~ Normal(1e18, 1e18) size=2
        b ~ Normal()
        μ = a[g] .+ b .* x
        @batch for i in eachindex(y)
            @observe y[i] ~ Normal(μ[i], 0.01)
        end
    end
    model=precise(
        [1.0, 1.0, 1.0, -2.0, -2.0, -2.0],
        [1, 1, 1, 2, 2, 2],
        [-1.0, 0.0, 1.0, -1.0, 0.0, 1.0],
    )
    _, reconstruct=marginalize(model)
    a=reconstruct(Xoshiro(4), VarNamedTuple())[@vn(a)]
    @test a≈[1.0, -2.0] atol=0.1

    @wren function unbalanced(y, g, X)
        m ~ Normal(0.5, 1.5)
        τ ~ Exponential()
        σ ~ Exponential()
        @iid a ~ Normal(m, τ) size=2
        @iid b ~ Normal(0.0, 0.75) size=2
        μ = a[g] .+ X * b
        @batch for i in eachindex(y)
            @observe y[i] ~ Normal(μ[i], σ)
        end
        return μ
    end
    g = [1, 1, 1, 2, 2, 2, 2, 2]
    X = hcat(sin.(1:8), cos.(1:8))
    y = [2.0, 4.0, 2.0, 4.0, 5.0, 7.0, 5.0, 7.0]
    m = unbalanced(y, g, X)
    small, restore = marginalize(m)
    v = VarNamedTuple(τ=0.6, σ=0.8)
    C = 0.8^2*I + 0.6^2 .* (g .== g') + 0.75^2 .* (X*X')
    expected = MvNormalScale(fill(0.5, 8), cholesky(Symmetric(C .+ 1.5^2)).L)
    @test loglikelihood(small, v) ≈ logdensityof(expected, y)
    check_marginal(small; point=log.([0.6, 0.8]))
    full = restore(Xoshiro(4), v)
    @test return_value(m, full) ≈ full[@vn(a)][g] .+ X * full[@vn(b)]

    @wren function effects(y, g, X)
        t ~ Exponential()
        @iid a ~ Normal(0.0, t) size=2
        @iid b ~ Normal() size=2
        μ = a[g] .+ X * b
        @batch for i in eachindex(y)
            @observe y[i] ~ Normal(μ[i], 1.0)
        end
    end
    x = repeat([-1.0, 1.0], 4)
    g = repeat([1, 2]; inner=4)
    X = hcat(x, Float64.(g))
    y = [2.0, 4.0, 2.0, 4.0, 5.0, 7.0, 5.0, 7.0]
    model = effects(y, g, X)
    check_model(model)
    small, draw = marginalize(model, :a)
    v = VarNamedTuple(t=1.0, b=[1.0, 2.0])
    params = draw(Xoshiro(3), v)
    law = independent(Normal.([0.8, 1.6], sqrt(1/5)))
    @test logjoint(model, params) ≈ logjoint(small, v) + logdensityof(law, params[@vn(a)])

    @wren function standardized(y, g, x, county)
        t ~ Exponential()
        @iid z ~ Normal() size=2
        @iid b ~ Normal() size=2
        @track a = 0.0 .+ t .* z
        μ = a[g] .+ b[1] .* x .+ b[2] .* county
        @batch for i in eachindex(y)
            @observe y[i] ~ Normal(μ[i], 1.0)
        end
    end
    other = standardized(y, g, x, g)
    fast = check_model(other)
    @test tracked_quantities(fast, Xoshiro(2)) == tracked_quantities(other, Xoshiro(2))
    @test typeof(tracked_quantities(fast, Xoshiro(2))) ===
          typeof(tracked_quantities(other, Xoshiro(2)))
    reduced = marginalize(other, :z).model
    @test logjoint(reduced, v) ≈ logjoint(small, v)
    check_marginal(reduced, small)
    raw, restore_raw = marginalize(other, :z, :b)
    centered, restore_centered = marginalize(model, :a, :b)
    point = VarNamedTuple(t=1.5)
    @test logjoint(raw, point) ≈ logjoint(centered, point)
    z = restore_raw(Xoshiro(7), point)
    a = restore_centered(Xoshiro(7), point)
    @test z[@vn(b)] ≈ a[@vn(b)]
    @test 1.5 .* z[@vn(z)] ≈ a[@vn(a)]
    @wren function repeated_sizes(y, g, X, σ, k)
        @iid a ~ Normal(1.0, σ) size=k
        @iid b ~ Normal() size=2
        μ = a[g] .+ X * b
        @batch for i in eachindex(y)
            @observe y[i] ~ Normal(μ[i], σ)
        end
    end
    m = repeated_sizes(
        repeat([1.0, nextfloat(1.0)], 4),
        ones(Int, 8),
        zeros(8, 2),
        eps(),
        1,
    )
    point = VarNamedTuple(a=[nextfloat(1.0)], b=zeros(2))
    @test loglikelihood(optimize_model(m), point) ≈ loglikelihood(m, point)

    y = repeat([1.0, nextfloat(1.0), 1.0, 1.0], 4)
    m = repeated_sizes(y, repeat(1:8; inner=2), zeros(16, 2), eps(), 8)
    small = marginalize(m, :a).model
    expected = 16 * logdensityof(Normal(0.0, eps()), 0.0) - 4 * (log(3) + 1/3)
    @test loglikelihood(small, VarNamedTuple(b=zeros(2))) ≈ expected
    @test loglikelihood(marginalize(m).model, VarNamedTuple()) ≈ expected

    g = [repeat(1:4; inner=2); repeat(5:8; inner=3)]
    X = hcat(Float64.(g), collect(1.0:20.0))
    y = cos.(g)
    m = repeated_sizes(y, g, X, 1.0, 8)
    small, draw = marginalize(m, :a)
    v = VarNamedTuple(b=[0.1, -0.2])
    p = draw(Xoshiro(3), v)
    r = y - X * v[@vn(b)]
    laws = map(1:8) do i
        rows = findall(==(i), g)
        n = length(rows) + 1
        Normal((1 + sum(r[rows])) / n, inv(sqrt(n)))
    end
    @test logjoint(m, p) ≈ logjoint(small, v) + logdensityof(independent(laws), p[@vn(a)])

    @wren function narrow(y, g, x, b)
        @iid a ~ Normal() size=1
        μ = a[g] .+ b[1] .* x
        @batch for i in eachindex(y)
            @observe y[i] ~ Normal(μ[i], 1.0)
        end
    end
    m = narrow(fill(16_777_216.0, 8), ones(Int, 8), fill(16_777_217, 8), [1.0f0])
    v = VarNamedTuple(a=[0.0])
    @test loglikelihood(optimize_model(m), v) ≈ loglikelihood(m, v)
    @test_throws ArgumentError marginalize(m, :a)
end

@testset "Incomplete factors" begin
    @wren function dependent(y)
        p ~ Beta()
        @observe @iid y ~ Bernoulli(p)
        @addloglikelihood -p^2
    end
    m = dependent([true, false])
    @test_throws ArgumentError posterior(m)
    @test_throws ArgumentError marginalize(m, :p)
end

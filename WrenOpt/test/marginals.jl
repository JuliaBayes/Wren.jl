@testset "Independent posterior draws" begin
    @wren function coins(k)
        p ~ Beta(2.0, 3.0)
        @observe k ~ Binomial(5, p)
    end
    m=coins(2)
    rng=Xoshiro(5)
    post=posterior(m)
    @test parameters(post, rng)[@vn(p)]==rand(Xoshiro(5), Beta(4.0, 6.0))
    batch=posterior_draws(Xoshiro(5), m, 4000)
    @test batch[1:4]==posterior_draws(Xoshiro(5), m, 4)
    @test eltype(batch)===typeof(parameters(post, rng))
    check_beta_draws([d[@vn(p)] for d in batch], 4.0, 6.0)
    @wren function categories(α, y)
        p ~ Dirichlet(α)
        @observe @iid y ~ Categorical(p)
    end
    # Each mass is finite, but adding three rounded masses can overflow.
    law=Dirichlet(fill(floatmax(Float64)/3, 3))
    @test WrenOpt.conditional_draw(rng, law)≈fill(1/3, 3)
    # The last category has a subunit prior and no observations.
    draws=posterior_draws(rng, categories([1.0, 2.0, 0.25], [1, 2, 2]), 4000)
    @test all(d->sum(d[@vn(p)])≈1.0, draws)
    @test !Base.mightalias(draws[1][@vn(p)], draws[2][@vn(p)])
    for (j, a) in enumerate((2.0, 4.0, 0.25))
        check_beta_draws([d[@vn(p)][j] for d in draws], a, 6.25-a)
    end
    @test isempty(posterior_draws(rng, m, 0))
    @test_throws ArgumentError posterior_draws(rng, m, -1)

    @wren function regression(X, y)
        @iid b ~ Flat() size=size(X, 2)
        σ ~ HalfCauchy()
        μ = X*b
        @batch for i in eachindex(y)
            @observe y[i] ~ Normal(μ[i], σ)
        end
    end
    # Symmetry leaves the posterior mean at the least squares estimate.
    X=ones(12, 1)
    y=repeat([1.0, 3.0], 6)
    m=regression(X, y)
    draws=posterior_draws(Xoshiro(23), m, 2000)
    @test abs(mean(only(d[@vn(b)]) for d in draws)-2)<0.05
    # Dividing by the sampled scale leaves a standard Normal pivot.
    residuals=[sqrt(12)*(only(d[@vn(b)])-2)/d[@vn(σ)] for d in draws]
    @test abs(mean(abs2, residuals)-1)<5sqrt(2/length(draws))
    @test_throws ArgumentError posterior_draws(Xoshiro(23), regression(X, ones(12)), 1)

    @wren function unknown_scale(X, y)
        @iid b ~ Flat() size=size(X, 2)
        σ ~ PositiveFlat()
        μ = X*b
        @batch for i in eachindex(y)
            @observe y[i] ~ Normal(μ[i], σ)
        end
    end
    m=unknown_scale(X, y)
    draw=only(posterior_draws(Xoshiro(33), m, 1))
    @test keys(NamedTuple(draw)) == (:b, :σ)
    @test draw == first(posterior_draws(Xoshiro(33), m, 2))
    # The batch samples a precision directly. The normalized posterior
    # samples the variance, so compare the law at the same parameter values.
    σ = draw[@vn(σ)]
    @test logjoint(posterior(m), draw) ≈
          logdensityof(InverseGamma(5.0, 6.0), σ^2) +
          log(2σ) +
          logdensityof(Normal(2.0, σ/sqrt(12)), only(draw[@vn(b)]))

    @wren function location(X, y)
        @iid b ~ Normal(0.25, 1.5) size=size(X, 2)
        a ~ TDist(4.0, 1.0, 3.0)
        σ ~ HalfTDist(5.0, 0.0, 2.0)
        μ = a .+ X*b
        @batch for i in eachindex(y)
            @observe y[i] ~ Normal(μ[i], σ)
        end
    end
    X=reshape(repeat([0.0, 1.0, 2.0], 4), :, 1)
    m=location(X, y)
    draws=posterior_draws(Xoshiro(82), m, 1500)
    # Check the marginal score against direct integration in σ and a.
    small=marginalize(m).model
    grid=[(a, σ) for a in -4:0.1:7, σ in 0.1:0.05:6]
    mass=map(grid) do (a, σ)
        exp(logjoint(small, VarNamedTuple(; a, σ)))
    end
    for (vn, f) in ((@vn(a), first), (@vn(σ), last))
        μ=sum(mass .* f.(grid))/sum(mass)
        variance=sum(mass .* (f.(grid) .- μ) .^ 2)/sum(mass)
        @test abs(mean(d[vn] for d in draws)-μ)<5sqrt(variance/length(draws))
    end

    @wren function schools(y, s)
        μ ~ Normal(1.0, 2.0)
        τ ~ HalfCauchy()
        @iid a ~ Normal(μ, τ) size=length(y)
        @batch for i in eachindex(y)
            @observe y[i] ~ Normal(a[i], s[i])
        end
    end
    y, s=[-1.0, 1.0, 3.0], [1.0, 2.0, 1.0]
    m=schools(y, s)
    draws=posterior_draws(Xoshiro(8), m, 1500)
    z=[(d[@vn(μ)]-1)*sqrt(0.25+sum(inv.(s .^ 2 .+ d[@vn(τ)]^2))) for d in draws]
    @test abs(mean(z))<5/sqrt(length(z))
    @test abs(mean(abs2, z)-1)<5sqrt(2/length(z))

    # A finite scale can have an unrepresentable variance. The same seed
    # must still sample the same tail after a change of measurement units.
    @wren function one_school(y, s, w)
        μ ~ Normal(0.0, w)
        τ ~ HalfCauchy(0.0, w)
        @iid a ~ Normal(μ, τ) size=length(y)
        @batch for i in eachindex(y)
            @observe y[i] ~ Normal(a[i], s[i])
        end
    end
    @wren function one_column(X, y)
        @iid b ~ Normal() size=1
        σ ~ PositiveFlat()
        μ = X*b
        @batch for i in eachindex(y)
            @observe y[i] ~ Normal(μ[i], σ)
        end
    end
    function unit_draws(w)
        a = one_school([0.0], [w], w)
        b = one_column(reshape([w, 0.0, 0.0], 3, 1), [0.0, w, -w])
        return [d[@vn(τ)]/w for d in posterior_draws(Xoshiro(62), a, 100)],
        [d[@vn(σ)]/w for d in posterior_draws(Xoshiro(63), b, 100)]
    end
    base=unit_draws(1.0)
    for w in (2.0^511, 2.0^-511)
        large=unit_draws(w)
        @test first(large) ≈ first(base)
        @test last(large) ≈ last(base)
    end

    @wren function cancelling_slopes(X, y, w)
        @iid b ~ Normal(0.0, w) size=2
        σ ~ HalfCauchy()
        μ = X*b
        @batch for i in eachindex(y)
            @observe y[i] ~ Normal(μ[i], σ)
        end
    end
    # Near 2^40 no pair of Float64 coefficients can resolve the first row.
    Xc=[1.0 -1.0; zeros(16) fill(2.0^-40, 16)]
    yc=[2.0^-15; 1 .+ repeat([-2.0^-26, 2.0^-26], 8)]
    @test_throws ArgumentError posterior_draws(rng, cancelling_slopes(Xc, yc, 2.0^40), 1)
    @test_throws ArgumentError posterior_draws(rng, regression(Xc, yc), 1)

    @wren function large_location(y, s)
        μ ~ Normal(1e20, 1.0)
        τ ~ HalfCauchy()
        @iid z ~ Normal() size=length(y)
        θ=μ .+ τ .* z
        @batch for i in eachindex(y)
            @observe y[i] ~ Normal(θ[i], s[i])
        end
    end
    @test_throws ArgumentError posterior_draws(
        rng,
        large_location(fill(1e20, 4), ones(4)),
        1,
    )

    @wren function weighted(y, s)
        μ ~ Normal(1.0, 2.0)
        τ ~ HalfCauchy()
        @iid a ~ Normal(μ, τ) size=length(y)
        @addloglikelihood -τ
        @batch for i in eachindex(y)
            @observe y[i] ~ Normal(a[i], s[i])
        end
    end
    @test_throws ArgumentError posterior_draws(rng, weighted(y, s), 1)
end

@testset "Bounded Poisson intercept" begin
    @wren function rates(y, x)
        a ~ Uniform(-1.0, 1.0)
        b ~ Normal()
        @track r = a .+ b .* x
        @batch for i in eachindex(y)
            @observe y[i] ~ PoissonLog(r[i])
        end
        return r
    end
    m=rates([1, 0], ones(2))
    small, restore=marginalize(m, :a)
    # With one event the total rate has a truncated exponential law.
    for b in (-800.0, 0.2, 7.0)
        point=VarNamedTuple(; b)
        target =
            b < -700 ? b+log(exp(1)-exp(-1))-log(2) :
            -2exp(b-1)+log(-expm1(-2exp(b-1)*expm1(2.0)))-log(4)
        @test loglikelihood(small, point) ≈ target
        full=restore(Xoshiro(5), point)
        @test -1<=full[@vn(a)]<=1
        @test return_value(m, full)≈fill(full[@vn(a)]+b, 2)
    end
    check_marginal(small; point=[0.2])
    # Put the upper limit near the mode so its derivative matters even
    # when the conditional Gamma has a large shape.
    large = marginalize(rates([600, 600], ones(2)), :a).model
    check_marginal(large; point=[log(601.0)-1])
    @test_throws ArgumentError marginalize(rates([0, 0], ones(2)), :a)
end

@testset "A Gaussian input to an affine recurrence" begin
    @wren function sequence(y)
        μ ~ Normal(0.5, 2.0)
        b ~ Normal()
        f=zeros(typeof(μ), length(y))
        f[1]=μ+b*μ
        for t in 2:length(y)
            f[t]=μ+b*(y[t-1]-f[t-1])
        end
        @batch for t in eachindex(y)
            @observe y[t] ~ Normal(f[t], 0.7)
        end
    end
    y=[1.0, 0.7, 0.4, -0.5]
    m=sequence(y)
    small, restore=marginalize(m, :μ)
    for b in (0.4, 1.2)
        point=VarNamedTuple(; b)
        g=[1+b]
        r=copy(y)
        for t in 2:length(y)
            push!(g, 1-b*g[end])
            r[t]-=b*r[t-1]
        end
        law=MvNormalScale(0.5 .* g, cholesky(Symmetric(0.49I+4 .* (g*g'))).L)
        @test loglikelihood(small, point)≈logdensityof(law, r)
        v=inv(0.25+sum(abs2, g)/0.49)
        conditional=Normal(v*(0.125+sum(r .* g)/0.49), sqrt(v))
        @test restore(Xoshiro(7), point)[@vn(μ)]≈rand(Xoshiro(7), conditional)
    end
    check_marginal(small; point=[0.4])
    # A diffuse prior must not erase the first reading by cancellation.
    @wren function persistence(y)
        μ ~ Normal(1.0e17, 1.0e17)
        f=zeros(typeof(μ), length(y))
        f[1]=μ
        for t in 2:length(y)
            f[t]=f[t-1]
        end
        @batch for t in eachindex(y)
            @observe y[t] ~ Normal(f[t], 1.0)
        end
    end
    _, restore=marginalize(persistence([1.0, 1.0]), :μ)
    @test restore(Xoshiro(7), VarNamedTuple())[@vn(μ)]≈rand(
        Xoshiro(7),
        Normal(1.0, sqrt(0.5)),
    )
end

@testset "Short Dirichlet mixtures" begin
    @wren function documents(w, ids, m)
        @iid θ ~ Dirichlet(ones(2)) size=m
        @iid φ ~ Dirichlet(ones(2)) size=2
        p=φ*θ
        @batch for i in eachindex(w)
            @observe w[i] ~ Categorical(p[:, ids[i]])
        end
        return p
    end
    m=documents([1, 1, 2], [1, 2, 2], 2)
    small, restore=marginalize(m)
    A=[0.8 0.2; 0.2 0.8]
    point=VarNamedTuple(φ=A)
    # Integrate p and p*(1-p) for p uniform on [0.2,0.8].
    @test loglikelihood(small, point)≈log(0.5)+log(0.25-0.6^2/12)
    full=restore(Xoshiro(63), point)
    @test return_value(m, full)≈A*full[@vn(θ)]
    ref=VecModel(small, AutoForwardDiff(); latent_source=FromValues(point))
    check_gradient(VecModel(small, DEFAULT_AD), ref, ref.sample)
    # The upstream simplex transform indexes scalars. Compile the
    # marginal likelihood directly, as for the original mixture.
    device=Reactant.to_rarray(small)
    compiled=Reactant.@compile loglikelihood(device, point)
    @test Float64(compiled(device, point))≈loglikelihood(small, point)
    five=documents(ones(Int, 5), ones(Int, 5), 1)
    @test loglikelihood(marginalize(five).model, point)≈log((0.8^6-0.2^6)/(6*0.6))
    pair=documents([1, 1], [1, 1], 1)
    rare=VarNamedTuple(φ=[1.0e-200 1.0e-200; 1.0 1.0])
    @test loglikelihood(marginalize(pair).model, rare)≈2log(1.0e-200)
    long=documents([1; ones(Int, 6)], [2; ones(Int, 6)], 2)
    mixed, restore=marginalize(long)
    point=VarNamedTuple(φ=A, θ=reshape([0.75, 0.25], :, 1))
    @test loglikelihood(mixed, point)≈log(0.5)+6log(0.65)
    @test restore(Xoshiro(63), point)[@vn(θ)][:, 1]==[0.75, 0.25]
    rng=Xoshiro(24)
    @test abs(mean(restore(rng, point)[@vn(θ)][1, 2] for _ in 1:1500)-0.6)<0.04
end

@testset "Independent draws from two-component mixtures" begin
    @wren function mixture(y, group, α, β)
        @iid φ ~ Dirichlet(β) size=2
        @iid θ ~ Dirichlet(α) size=3
        P=φ*θ
        @batch for i in eachindex(y)
            @observe y[i] ~ Categorical(P[:, group[i]])
        end
        return P
    end
    y=[1, 1, 1, 2, 2, 3, 3]
    group=[1, 1, 2, 2, 2, 2, 2]
    α, β=[1.0, 2.0], [0.8, 1.3, 1.5]
    m=mixture(y, group, α, β)
    # Sum over the latent label of each observation. Predict one more
    # observation in group one using sequential Dirichlet updates.
    mass=predict=0.0
    for z in Iterators.product(ntuple(_->1:2, length(y))...)
        a, b=repeat(α, 1, 3), repeat(β, 1, 2)
        prob=1.0
        for (i, j, k) in zip(y, group, z)
            prob*=a[k, j]/sum(a[:, j])*b[i, k]/sum(b[:, k])
            a[k, j]+=1
            b[i, k]+=1
        end
        mass+=prob
        predict+=prob*sum(a[k, 1]/sum(a[:, 1])*b[1, k]/sum(b[:, k]) for k in 1:2)
    end
    draws=posterior_draws(Xoshiro(36), m, 2500)
    @test keys(NamedTuple(first(draws)))==(:φ, :θ)
    @test all(d->isfinite(logjoint(m, d)), draws)
    p=predict/mass
    @test abs(mean(return_value(m, d)[1, 1] for d in draws)-p)<5sqrt(p*(1-p)/length(draws))
    # An empty group still has its original prior.
    @test abs(mean(d[@vn(θ)][1, 3] for d in draws)-1/3)<5sqrt(1/18/length(draws))
    for a in (0.001, 1e-310)
        sparse=mixture(y, group, [a, 2a], ones(3))
        sample=posterior_draws(Xoshiro(53), sparse, 500)
        @test all(d->sum(d[@vn(θ)][:, 3])≈1, sample)
        @test abs(mean(d[@vn(θ)][1, 3] for d in sample)-1/3)<5sqrt(2/9/length(sample))
    end
    dense=mixture(repeat(1:4, 3), repeat(1:3; inner=4), ones(2), ones(4))
    @test_throws ArgumentError posterior_draws(Xoshiro(53), dense, 1)
end

@testset "Gaussian coefficients in predictor space" begin
    @wren function shrinkage(X, y)
        d=size(X, 2)
        @iid z ~ Normal() size=d
        @iid w ~ Exponential() size=d
        @track b=z .* w
        @track f=X*b
        @batch for i in eachindex(y)
            @observe y[i] ~ BernoulliLogit(f[i])
        end
        return f
    end
    X=[1.0 0.0 1.0; 0.0 2.0 1.0]
    m=shrinkage(X, [0, 1])
    small, restore=marginalize(m, :z)
    point=VarNamedTuple(z=[0.25, 0.5], w=[1.0, 0.5, 2.0])
    p=restore(Xoshiro(1), point)
    q=restore(Xoshiro(2), point)
    @test length(p[@vn(z)])==3
    @test p[@vn(z)]!=q[@vn(z)]
    @test return_value(m, p)≈return_value(m, q)
    @test loglikelihood(m, p)≈loglikelihood(small, point)
    check_marginal(small)
end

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

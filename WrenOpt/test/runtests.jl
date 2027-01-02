module WrenOptTests

using Test
using Random: Xoshiro
using WrenCore
using WrenDists
using WrenOpt
using WrenOpt: mean, cholesky, Symmetric, I, Diagonal, diag
import Enzyme, ForwardDiff, Mooncake, Reactant

const IntegerPoisson = Poisson{Int}
const ALL_BACKENDS = (DEFAULT_AD, REACTANT_AD, AutoMooncake())

struct ShiftedPenalty{M,T}
    mean::M
    scale::T
end
function WrenCore.logdensityof(d::ShiftedPenalty, y)
    (; mean, scale) = d
    return sum(@. -abs2(y - mean) / scale - log(scale) - log(y + 1))
end

@wren function residuals(μ)
    σ ~ Exponential()
    y ~ ShiftedPenalty(μ, σ)
    return y
end

@wren function panel_sum(μ)
    rows = (noise ~ residuals(μ))
    return sum(rows)
end

@wren function group_weights(C)
    @iid w ~ Exponential() size=size(C, 1)
    return (w ./ sum(w))' * C
end

@wren function group_effects(C)
    @iid effects ~ Normal() size=(2, size(C, 1))
    return effects * C
end

struct FirstEntry end
Base.:*(::FirstEntry, C::Matrix{Float64}) = C[1, 1]

@wren function custom_product(C)
    return FirstEntry() * C
end

struct Threshold{T}
    mean::T
end
function WrenCore.logdensityof(d::Threshold, y)
    m = d.mean
    if m > 0
        return sum(@. -abs2(y - m) - log(y + 1))
    else
        return sum(@. -abs2(y + m) - sqrt(y + 1) - 0.3)
    end
end

struct BranchedPenalty{T}
    mean::T
end
function WrenCore.logdensityof(d::BranchedPenalty, y)
    d.mean < 0 && return -Inf
    return sum(@. -abs2(y - d.mean) - log(y + 1))
end

struct Rayleigh{T} <: WrenDists.PositiveUnivariateDist
    scale::T
end
function WrenCore.logdensityof(d::Rayleigh, x::Number)
    x > 0 || return -Inf
    return log(x) - 2*log(d.scale) - abs2(x / d.scale)/2
end
const row_scores = Ref(0)
function WrenCore.logdensityof(d::Rayleigh, x::Int)
    row_scores[] += 1
    return logdensityof(d, float(x))
end
function WrenOpt.exponential_family(::Type{<:Rayleigh})
    return (;
        statistics=x -> x > 0 ? (log(x), abs2(x)) : nothing,
        canonical=d -> (2*log(d.scale), -inv(2*abs2(d.scale))),
    )
end

to_celsius(x) = (x - 32) * (5 / 9)
const conversions = Ref(0)
function counted_conversion(x)
    conversions[] += 1
    return to_celsius(x)
end
custom_conversion(x) = to_celsius(x)
Base.broadcasted(::typeof(custom_conversion), x::Vector{Float64}) = x
change_first!(x) = (x[1] = 4.0)

struct Sites <: AbstractAccumulator
    entries::Vector{Any}
end
WrenCore.accumulator_name(::Type{Sites}) = :Sites
WrenCore.accumulate_assume!!(
    acc::Sites,
    value,
    tval,
    vn,
    dist,
    logjac,
    template,
    name::Val,
) = acc
function WrenCore.accumulate_observe!!(acc::Sites, value, vn, dist, template, name)
    push!(acc.entries, (name, vn, value, typeof(dist)))
    return acc
end

function fused_counts(m)
    return any(
        s -> s isa WrenOpt.Rewrite && s.reduced isa WrenOpt.CountBlock,
        WrenCore._model_stmts(m),
    )
end

function recorded(model, accumulators...)
    source = FromPrior(Xoshiro(42))
    accs = AccumulatorTuple(accumulators...)
    return last(evaluate(model, source, OriginalSpace(), accs, EvalContext{false}()))
end

function check_gradient(vm, reference, point, offset=0)
    expected, gradient = lp_and_grad(reference, point)
    actual, result = lp_and_grad(vm, point)
    @test typeof(actual) === typeof(expected)
    @test typeof(result) === typeof(gradient)
    @test lp(vm, point) ≈ expected + offset
    @test actual ≈ expected + offset
    @test result ≈ gradient
end

# The direct sampler and the differentiable quantile consume different
# random streams. Check both raw moments against the conditional law.
function check_beta_draws(values, a, b)
    moment(k) = prod((a+i)/(a+b+i) for i in 0:(k-1))
    @test all(x->0<=x<=1, values)
    for k = 1:2
        m=moment(k)
        variance=moment(2k)-m^2
        @test abs(mean(x->x^k, values)-m)<5sqrt(variance/length(values))
    end
end

function check_marginal(reduced, original=reduced; point=nothing)
    ref = VecModel(original, AutoForwardDiff(); latent_source=FromPrior(Xoshiro(4)))
    v = isnothing(point) ? ref.sample : point
    values = parameters(ref, v)
    for ad in (DEFAULT_AD, REACTANT_AD)
        vm = VecModel(reduced, ad; latent_source=FromValues(values))
        check_gradient(vm, ref, v)
    end
end

# Differentiate the original, row-wise model independently of either target.
function check_model(model; backends=(DEFAULT_AD, REACTANT_AD), aggressive=false)
    fast = optimize_model(model; aggressive)
    @test fast isa Model
    @test fast !== model
    @test typeof(fast.args) === typeof(model.args)
    @test fast.args == model.args
    @test typeof(conditioned(fast)) === typeof(conditioned(model))
    @test conditioned(fast) == conditioned(model)
    @test optimize_model(fast; aggressive) === fast
    initial = FromPrior(Xoshiro(42))
    reference = VecModel(model, AutoForwardDiff(); latent_source=initial)
    v = reference.sample
    values = parameters(reference, v)
    @test logprior(fast, values) == logprior(model, values)
    offset = aggressive ? loglikelihood(fast, values) - loglikelihood(model, values) : 0
    aggressive && @test isfinite(offset)
    @test loglikelihood(fast, values) ≈ loglikelihood(model, values) + offset
    for ad in backends
        vm = VecModel(fast, ad; latent_source=FromValues(values))
        @test typeof(vector_parameters(vm, values)) === typeof(v)
        @test vector_parameters(vm, values) ≈ v
        for point in (v, v .+ 0.4)
            check_gradient(vm, reference, point, offset)
        end
    end
    return fast
end

sq_kernel(d, s, l) = s^2 .* exp.(-0.5 .* d ./ l^2)

@testset "WrenOpt" begin
    @testset "Named distributions" begin
        @wren function named(n)
            μ ~ Normal()
            d = Normal(μ, 2.0)
            @iid y ~ d size=n
            return d, y
        end
        m = named(4) | (; y=[3.0, 4.0, 8.0, 9.0])
        fast = check_model(m)
        @test return_value(simulate(fast, Xoshiro(2))) ==
              return_value(simulate(m, Xoshiro(2)))

        @wren function named_rows(y)
            p ~ Beta()
            trials = Binomial(3, p)
            for i in eachindex(y)
                @observe y[i] ~ trials
            end
        end
        check_model(named_rows([3, 0, 1, 2]))
    end

    @testset "Categorical tables" begin
        @wren function categories(y, g)
            @iid p ~ Dirichlet(ones(3)) size=2
            for i in eachindex(y)
                @observe y[i] ~ Categorical(p[:, g[i]])
            end
        end
        m = categories([2, 1, 2, 2, 1, 2], [1, 2, 2, 1, 2, 2])
        fast = check_model(m; backends=(DEFAULT_AD,))
        p = VarNamedTuple(p=[0.0 0.3; 1.0 0.7; 0.0 0.0])
        expected = 2 * log(0.3) + 2 * log(0.7)
        @test loglikelihood(fast, p) ≈ expected
        device = Reactant.to_rarray(fast)
        compiled = Reactant.@compile loglikelihood(device, p)
        @test Float64(compiled(device, p)) ≈ expected
        invalid = categories([4, 4], [1, 1])
        @test loglikelihood(optimize_model(invalid), p) == -Inf
    end

    @testset "Several observations per row" begin
        @wren function measurements(y, k)
            μ ~ Normal()
            r ~ Exponential()
            for i in eachindex(y)
                @observe y[i] ~ Normal(μ, r)
                @observe k[i] ~ Poisson(r)
            end
        end
        m = measurements([1.0, -0.5, 0.3], [0, 3, 1])
        fast = check_model(m)
        sites(m) = recorded(m, LogLikelihoodAccumulator(), Sites(Any[]))[:Sites].entries
        @test sites(fast) == sites(m)
        @test return_value(simulate(fast, Xoshiro(2))) === nothing
        short = measurements(ones(3), [1, 0])
        @test optimize_model(short) === short
    end

    @testset "Negative binomial coefficients shared across probabilities" begin
        @wren function failures(y, g)
            r ~ Exponential()
            @iid p ~ Beta() size=3
            @batch for i in eachindex(y)
                @observe y[i] ~ NegativeBinomial(r, p[g[i]])
            end
        end
        y = [2, 0, 0, 0, 3, 1]
        g = [1, 3, 1, 3, 1, 1]
        m = failures(y, g)
        fast = check_model(m; backends=ALL_BACKENDS)
        for r in (1e-20, 2.5)
            p = VarNamedTuple(; r, p=[0.35, 0.4, 1.0])
            @test loglikelihood(fast, p) ≈ loglikelihood(m, p)
        end
        @wren function separate(y)
            r ~ Exponential()
            @iid p ~ Beta() size=length(y)
            for i in eachindex(y)
                @observe y[i] ~ NegativeBinomial(r, p[i])
            end
        end
        rows = check_model(separate(y))
        vm = VecModel(rows, DEFAULT_AD; latent_source=FromPrior(Xoshiro(42)))
        @test (@inferred lp(vm, vm.sample)) ≈ first(@inferred lp_and_grad(vm, vm.sample))
        sparse = failures([10^8, 0, 0, 0], fill(1, 4))
        @test optimize_model(sparse) === sparse
    end

    @testset "Repeated predictors with explicit links" begin
        @wren function success(y, x, n)
            a ~ Normal()
            b ~ Normal()
            for i in eachindex(y)
                @observe y[i] ~ Binomial(n[i], WrenDists.logistic(a + b*x[i]))
            end
        end
        x = [0.0, 1.0, 0.0, 1.0]
        m = success([1, 1, 0, 2], x, [2, 1, 1, 4])
        fast = check_model(m)
        certain = VarNamedTuple(a=1000.0, b=0.0)
        @test loglikelihood(fast, certain) == loglikelihood(m, certain) == -Inf

        @wren function many_trials(y, x, n)
            a ~ Normal()
            p = WrenDists.logistic.(a .+ x)
            @batch for i in eachindex(y)
                @observe y[i] ~ Binomial(n[i], p[i])
            end
        end
        m = many_trials([0, 0], zeros(2), fill(10^17, 2))
        p = VarNamedTuple(a=-40.0)
        @test loglikelihood(optimize_model(m), p) == loglikelihood(m, p) == 0

        @wren function waits(y, x)
            for i in eachindex(y)
                @observe y[i] ~ Exponential(exp(x[i]))
            end
        end
        m = waits(fill(2.0f38, 2), fill(87.0f0, 2))
        @test loglikelihood(optimize_model(m), Xoshiro(1)) ≈ loglikelihood(m, Xoshiro(1))

        @wren function long_runs(y, x)
            for i in eachindex(y)
                @observe y[i] ~ Geometric(WrenDists.logistic(x[i]))
            end
        end
        m = long_runs(fill(1e308, 2), fill(-708.0, 2))
        @test isfinite(loglikelihood(optimize_model(m), Xoshiro(1)))

        @wren function arrivals(y, X)
            @iid β ~ Normal() size=size(X, 2)
            λ = exp.(X * β)
            @batch for i in eachindex(y)
                y[i] ~ Poisson(λ[i])
            end
        end
        m = arrivals(zeros(Int, 4), hcat(ones(4), x)) | (; y=[0, 1, 3, 0])
        check_model(m; aggressive=true)
    end

    @testset "Shared coefficients in a fixed design" begin
        @wren function trend(y, t, A, knots, X, mask, widths)
            k ~ Normal(0.2, 0.6)
            @iid d ~ Laplace(0.0, 0.4) size=length(knots)
            σ ~ Exponential()
            b ~ MvNormalScale(zeros(length(widths)), Diagonal(widths))
            base = (k .+ A*d) .* t .+ A*(-knots .* d)
            loc = base .* (1 .+ X*(b .* mask)) .+ X*b
            @batch for j in eachindex(y)
                @observe y[j] ~ Normal(loc[j], σ)
            end
            return k, b
        end
        t = collect(0.05:0.05:1)
        knots = [0.2, 0.5]
        A = Float64.(t .>= knots')
        X = hcat(t, sin.(t))
        y = cos.(t)
        widths = [0.3, 0.8]
        build(mask) = trend(y, t, A, knots, X, mask, widths)
        m = build(zeros(Int, 2))
        fast = check_model(m)
        @test return_value(simulate(fast, Xoshiro(2))) ==
              return_value(simulate(m, Xoshiro(2)))
        sites(m) = recorded(m, LogLikelihoodAccumulator(), Sites(Any[]))[:Sites].entries
        @test sites(fast) == sites(m)
        live = build([0.0, 1.0])
        p = parameters(live, Xoshiro(2))
        @test logjoint(optimize_model(live), p) ≈ logjoint(live, p)

        reduced, restore = marginalize(m)
        d, σ = [0.2, -0.3], 0.6
        point = VarNamedTuple(; d, σ)
        # k and b[1] share the same column. A dense observation covariance
        # and a posterior precision give independent checks at deficient rank.
        loc = t .* (0.2 .+ A*d) - A*(knots .* d)
        scale = [0.6; widths]
        G = hcat(t, X) .* scale'
        cov = G*G' + σ^2*I
        ref = MvNormalScale(loc, cholesky(Symmetric(cov)).L)
        @test loglikelihood(reduced, point) ≈ logdensityof(ref, y)
        avg = G'*(cov\(y - loc))
        for seed in 1:3
            draw = restore(Xoshiro(seed), point)
            k, b = return_value(m, draw)
            @test draw[@vn(d)] == d && draw[@vn(σ)] == σ
            dev = [k-0.2; b] ./ scale - avg
            @test sum(abs2, dev) + sum(abs2, G*dev)/σ^2 ≈ sum(abs2, randn(Xoshiro(seed), 3))
        end
        check_marginal(reduced)
        part = marginalize(m, :k)
        b = [0.4, -0.1]
        sub = VarNamedTuple(; d, σ, b)
        K = 0.6^2 * (t*t') + σ^2*I
        ref = MvNormalScale(loc + X*b, cholesky(Symmetric(K)).L)
        @test loglikelihood(part.model, sub) ≈ logdensityof(ref, y)
        @test part.reconstruct(Xoshiro(2), sub)[@vn(b)] == b
        @test_throws ArgumentError marginalize(live, :k)
        @test_throws ArgumentError marginalize(m, :d)

        @wren function two_uses(t, X, y)
            a ~ Normal(0.0, 0.4)
            @iid b ~ Normal(0.1, 0.3) size=2
            @addloglikelihood -a^2
            loc = a .* t .+ X*b
            @batch for j in eachindex(t)
                y[j] ~ Normal(loc[j], 0.5)
            end
        end
        both = two_uses(t, X, zeros(length(y))) | (; y)
        @test_throws ArgumentError marginalize(both, :a)
        part = marginalize(both)
        a = 0.2
        cov = 0.3^2*(X*X') + 0.5^2*I
        ref = MvNormalScale(a*t + X*fill(0.1, 2), cholesky(Symmetric(cov)).L)
        @test loglikelihood(deepcopy(part.model), VarNamedTuple(; a)) ≈
              logdensityof(ref, y) - a^2

        # A second, independent conjugate block can use the ordinary sampler.
        @wren function separate(t, X, y, response)
            p ~ Beta(2.0, 3.0)
            @observe response ~ Bernoulli(p)
            σ ~ Exponential()
            a ~ Normal(0.0, 0.6)
            @iid b ~ Normal() size=2
            loc = a .* t .+ X*b
            @batch for j in eachindex(y)
                @observe y[j] ~ Normal(loc[j], σ)
            end
        end
        small, restore_all = marginalize(separate(t, X, y, 1))
        K = 0.6^2 * (t*t') + X*X' + I
        ref = MvNormalScale(zero(y), cholesky(Symmetric(K)).L)
        noise = VarNamedTuple(σ=1.0)
        @test loglikelihood(small, noise) ≈ log(2/5) + logdensityof(ref, y)
        check_marginal(small)
        draw = restore_all(Xoshiro(2), noise)
        @test 0 < draw[@vn(p)] < 1 && length(draw[@vn(b)]) == 2

        @wren function cancellation(X, y)
            a ~ Normal()
            @iid b ~ Normal() size=1
            loc = (a .+ X*b) .- X*b
            @batch for j in eachindex(y)
                @observe y[j] ~ Normal(loc[j], 0.0625)
            end
        end
        for (x, slope) in ((2.0^54, 1.0), (2.0^24, 2.0^25))
            original = cancellation(fill(x, 10, 1), fill(0.0625, 10))
            p = VarNamedTuple(a=0.0625, b=[slope])
            @test loglikelihood(optimize_model(original), p) == loglikelihood(original, p)
        end
    end

    @testset "Transformed group scales" begin
        y=[0.1, 0.6, 0.3, 0.8, 0.9, 0.4, 0.2, 0.5]
        m=reverse(y)
        g=[1, 3, 3, 1, 3, 1, 1, 3]
        @wren function variance(y, m, g)
            @iid v ~ InverseGamma(2.0, 2.0) size=3
            @batch for i in eachindex(y)
                @observe y[i] ~ Normal(m[i], sqrt(v[g[i]]))
            end
        end
        model=variance(y, m, g)
        fast=check_model(model; backends=ALL_BACKENDS)
        v=VarNamedTuple(v=[1.0, -1.0, 2.0])
        @test loglikelihood(fast, v)≈loglikelihood(model, v)
        @wren function precision(y, m, g)
            @iid t ~ Gamma(2.0) size=3
            for i in eachindex(y)
                @observe y[i] ~ LogNormal(m[i], sqrt(inv(t[g[i]])))
            end
        end
        check_model(precision(y, m, g))
        @wren function robust(y, m, g)
            @iid b ~ Exponential() size=3
            for i in eachindex(y)
                @observe y[i] ~ Laplace(m[i], 1/b[g[i]])
            end
        end
        check_model(robust(y, m, g))
        @wren function promoted(y, g)
            @iid p ~ Exponential() size=3
            for i in eachindex(y)
                @observe y[i] ~ Laplace(0.0, 1.0/p[g[i]])
            end
        end
        model=promoted(y, g)
        p=VarNamedTuple(p=fill(1.0f-40, 3))
        @test loglikelihood(optimize_model(model), p)≈loglikelihood(model, p)
        @wren function varying(y, g)
            @iid m ~ Normal() size=3
            @iid t ~ Gamma(2.0) size=3
            for i in eachindex(y)
                @observe y[i] ~ Normal(m[g[i]], inv(sqrt(t[g[i]])))
            end
        end
        check_model(varying(y, g))
    end

    @testset "Separate summaries for group scales" begin
        @wren function noise(y, g, h)
            @iid μ ~ Normal() size=3
            @iid σ ~ Exponential() size=2
            @batch for i in eachindex(y)
                @observe y[i] ~ Normal(μ[g[i]], σ[h[i]])
            end
        end
        y = [0.1, 0.6, 0.3, 0.8, 0.9, 0.4, 0.2, 0.5]
        g = [1, 3, 3, 1, 3, 1, 1, 3]
        h = [2, 2, 1, 1, 2, 1, 2, 1]
        check_model(noise(y, g, h); backends=ALL_BACKENDS)
        @wren function proportions(y, g)
            @iid a ~ Exponential() size=2
            @iid b ~ Exponential() size=2
            for i in eachindex(y)
                @observe y[i] ~ Beta(a[g[i]], b[g[i]])
            end
        end
        check_model(proportions(y, h); aggressive=true)

        @wren function inverse_mean(y, h)
            t ~ Normal()
            @iid σ ~ Exponential() size=2
            for i in eachindex(y)
                @observe y[i] ~ Normal(1.0 / t, σ[h[i]])
            end
        end
        m = inverse_mean(y, h)
        p = VarNamedTuple(t=0.0, σ=ones(2))
        @test loglikelihood(optimize_model(m), p) == loglikelihood(m, p) == -Inf

        @wren function waiting(y, g)
            α ~ Exponential()
            @iid θ ~ Exponential() size=3
            for i in eachindex(y)
                @observe y[i] ~ Gamma(α, θ[g[i]])
            end
        end
        check_model(waiting(y, g))

        @wren function lifetimes(y, g)
            @iid θ ~ Exponential() size=2
            for i in eachindex(y)
                @observe y[i] ~ Weibull(1.7, θ[g[i]])
            end
        end
        check_model(lifetimes(y, h); aggressive=true)
    end

    @testset "Nested Gaussian paths" begin
        @wren function paths(y, time, unit, group, membership, X, Z, width)
            @iid u ~ Normal() size=(3, length(membership))
            @iid b ~ Normal() size=(3, 2)
            @iid a ~ Normal() size=length(membership)
            @iid d ~ Normal() size=2
            @iid e ~ Normal() size=2
            μ ~ Normal()
            σ ~ Exponential()
            τ ~ Exponential()
            @iid scales ~ Exponential() size=2
            @track alpha = scales[membership] .* a
            delta = width .* d
            eta = τ .* e
            U = X * u
            B = Z * b
            loc =
                μ .+ alpha[unit] .+ B[CartesianIndex.(time, group)] .+ delta[group] .+
                eta[time] .+ U[CartesianIndex.(time, unit)]
            @batch for i in eachindex(y)
                @observe y[i] ~ Normal(loc[i], σ)
            end
            return alpha
        end
        X = [0.8 0 0; 0.3 0.6 0; 0.2 0.1 0.7]
        Z = [0.5 0 0; -0.3 0.7 0; 0.1 0.2 0.5]
        time = [2, 1, 1, 1, 2, 2]
        unit = [1, 3, 1, 2, 2, 3]
        membership = [2, 1, 2]
        group = membership[unit]
        y = [0.3, 1.3, 0.7, -0.5, 0.4, 1.0]
        build(t, g=group, w=0.6) = paths(y, t, unit, g, membership, X, Z, w)
        m = build(time)
        reduced, reconstruct = marginalize(m)
        μ, σ, τ = 0.2, 0.4, 0.8
        scales = [0.4, 0.7]
        p = VarNamedTuple(; μ, σ, τ, scales)
        # Construct the full observation matrix independently in input order.
        A = zeros(6, 22)
        for (i, (t, j, g)) in enumerate(zip(time, unit, group))
            A[i, (3j-2):(3j)] = X[t, :]
            A[i, (7+3g):(9+3g)] = Z[t, :]
            A[i, 15+j] = scales[g]
            A[i, 18+g] = 0.6
            A[i, 20+t] = τ
        end
        cov = A*A' + σ^2*I
        ref = MvNormalScale(fill(μ, 6), cholesky(Symmetric(cov)).L)
        @test loglikelihood(reduced, p) ≈ logdensityof(ref, y)
        rng = Xoshiro(45)
        z = vcat(
            vec(randn(rng, 3, 3)),
            vec(randn(rng, 3, 2)),
            randn(rng, 3),
            randn(rng, 2),
            randn(rng, 2),
        )
        noise = randn(rng, 2, 3)
        residual = y .- μ .- A*z .- σ .* noise[CartesianIndex.(time, unit)]
        expected = z + A'*(cov\residual)
        draw = reconstruct(Xoshiro(45), p)
        actual = vcat(
            vec(draw[@vn(u)]),
            vec(draw[@vn(b)]),
            draw[@vn(a)],
            draw[@vn(d)],
            draw[@vn(e)],
        )
        @test actual ≈ expected
        @test return_value(m, draw) == scales[membership] .* draw[@vn(a)]
        @test_throws ArgumentError marginalize(build([1, 1, 1, 1, 2, 2]))
        @test_throws ArgumentError marginalize(build(time, ones(Int, 6)))
        @test_throws ArgumentError marginalize(build(time, group, [0.6, 0.6]))
        @test_throws ArgumentError marginalize(m, :a)
        check_marginal(reduced)

        # Equal group sizes share a factor even with unequal intercept scales.
        ids = [2, 1, 2, 1]
        ts, us = repeat(1:2, 4), repeat(1:4; inner=2)
        obs = [y; 0.1; 0.4]
        function repeated_paths(X, σ)
            full = paths(obs, ts, us, ids[us], ids, X, Z, 0.6)
            reduced, _ = marginalize(full)
            K = map(CartesianIndices((8, 8))) do index
                i, j = Tuple(index)
                a, b = ts[i], ts[j]
                u, v = us[i], us[j]
                g = ids[u]
                return (i == j)*σ^2 +
                       (a == b)*τ^2 +
                       (u == v)*((X*X')[a, b]+scales[g]^2) +
                       (g == ids[v])*((Z*Z')[a, b]+0.6^2)
            end
            law = MvNormalScale(fill(μ, 8), cholesky(Symmetric(K)).L)
            @test loglikelihood(reduced, VarNamedTuple(; μ, σ, τ, scales)) ≈
                  logdensityof(law, obs)
            return reduced
        end
        check_marginal(repeated_paths(X, σ))
        # The unit intercept restores the missing constant direction.
        repeated_paths([1.0 0 0; -1.0 0 0; 0 0 1.0], 1e-200)
    end

    @testset "Gaussian walk marginal" begin
        @wren function noisy_walk(y)
            q ~ Exponential()
            r ~ Exponential()
            @iid step ~ Normal() size=length(y)
            state = cumsum(q .* step)
            @batch for i in eachindex(y)
                @observe y[i] ~ Normal(state[i], r)
            end
            return state
        end
        y = [0.2, 0.7, -0.5, 0.4]
        q, r = 0.3, 1.4
        m = noisy_walk(y)
        check_model(m; backends=ALL_BACKENDS)
        # Cross the pairwise summation threshold and compare every prefix.
        walk = noisy_walk(repeat(y, 128))
        fast = optimize_model(walk)
        for T in (Float32, Float64)
            p = VarNamedTuple(q=T(q), r=T(r), step=T.(repeat(y, 128)))
            path = return_value(simulate(fast, p))
            @test path isa Vector{T}
            @test path == return_value(simulate(walk, p))
        end
        @wren function drift(a, b)
            path = cumsum(a .+ b)
            return path
        end
        a = repeat(y, 128)
        b = reverse(a)
        @test return_value(simulate(optimize_model(drift(a, b)))) == cumsum(a .+ b)
        part = marginalize(m, :step)
        point = VarNamedTuple(; q, r)
        C = cumsum(Matrix{Float64}(I, 4, 4); dims=1)
        K = q^2 * C * C'
        L = cholesky(Symmetric(K+r^2*I)).L
        @test loglikelihood(part.model, point) ≈ logdensityof(MvNormalScale(zeros(4), L), y)
        check_marginal(part.model; point=log.([q, r]))
        single = marginalize(noisy_walk(y[1:1]), :step)
        @test loglikelihood(single.model, point) ≈
              logdensityof(Normal(0.0, hypot(q, r)), y[1])
        for unit in (1e-200, 1e200)
            scaled = marginalize(noisy_walk(unit .* y), :step)
            p = VarNamedTuple(q=q*unit, r=r*unit)
            @test loglikelihood(scaled.model, p) ≈
                  loglikelihood(part.model, point) - length(y)*log(unit)
        end
        # A small Float32 increment can round the filter's carry to one.
        long = marginalize(noisy_walk(ones(8192)), :step)
        narrow32 = VarNamedTuple(q=2.0f-8, r=1.0f0)
        wide64 = VarNamedTuple(q=Float64(2.0f-8), r=1.0)
        @test loglikelihood(long.model, narrow32) ≈ loglikelihood(long.model, wide64) rtol=1e-12
        @test long.reconstruct(Xoshiro(2), narrow32)[@vn(step)] ≈
              long.reconstruct(Xoshiro(2), wide64)[@vn(step)] rtol=1e-12

        # With one reading the variance is q²+r². In log coordinates
        # the two slopes split the scale score in proportion to q² and r².
        for unit in (1e-155, 1e-200)
            tiny = marginalize(noisy_walk([100unit]), :step)
            vm = VecModel(tiny.model, DEFAULT_AD; latent_source=FromValues(point))
            _, grad = lp_and_grad(vm, log.([unit, 2unit]))
            @test grad ≈ 1 .- [unit, 2unit] .+ (100^2/5-1) .* [1/5, 4/5]
        end
        # The increment variance enters quadratically, so its score has
        # zero slope at q = 0 even for a nonzero first observation.
        @test ForwardDiff.derivative(0.0) do x
            loglikelihood(part.model, VarNamedTuple(q=x, r=r))
        end == 0.0
        # In reverse time a dense Cholesky draw uses the same independent
        # normals as backward sampling from the scalar filters.
        A = K/(K+r^2*I)
        F = cholesky(Symmetric(reverse(K-A*K))).L
        rng = Xoshiro(82)
        expected = A*y + reverse(F*[randn(rng) for _ in y])
        restored = part.reconstruct(Xoshiro(82), point)
        @test return_value(simulate(m, restored)) ≈ expected
        zero_scale = VarNamedTuple(q=0.0, r=1.0)
        draw = part.reconstruct(Xoshiro(9), zero_scale)
        @test draw[@vn(step)] == randn(Xoshiro(9), 4)
        # At this scale r² rounds to zero. The state innovations still
        # have a representable width and arrive in reverse order.
        narrow = marginalize(noisy_walk(zeros(4)), :step)
        point = VarNamedTuple(q=1.0, r=1e-200)
        draw = narrow.reconstruct(Xoshiro(82), point)
        rng = Xoshiro(82)
        @test cumsum(draw[@vn(step)]) ./ 1e-200 ≈ reverse([randn(rng) for _ in y])

        @wren function direct_walk(y)
            @iid step ~ Normal(0.0, 0.3) size=length(y)
            state = cumsum(step)
            for i in eachindex(y)
                @observe y[i] ~ Normal(state[i], 1.4)
            end
            return state
        end
        raw = direct_walk(y)
        reduced = marginalize(raw, :step)
        @test loglikelihood(reduced.model, VarNamedTuple()) ≈
              logdensityof(MvNormalScale(zeros(4), L), y)
        @test cumsum(reduced.reconstruct(Xoshiro(82), VarNamedTuple())[@vn(step)]) ≈
              expected
    end

    @testset "Gaussian autoregressive innovations" begin
        @wren function noisy_ar(y)
            q ~ Exponential()
            r ~ Exponential()
            a ~ Normal()
            @iid step ~ Normal() size=length(y)
            state=zeros(length(y))
            state[1]=q*step[1]
            for t in 2:length(y)
                state[t]=a*state[t-1]+q*step[t]
            end
            @batch for i in eachindex(y)
                @observe y[i] ~ Normal(state[i], r)
            end
            return state
        end

        @wren function direct_ar(y, a, q, r)
            @iid step ~ Normal(0.0, q) size=length(y)
            state=zeros(length(y))
            state[1]=step[1]
            for t in 2:length(y)
                state[t]=step[t]+state[t-1]*a
            end
            for i in eachindex(y)
                @observe y[i] ~ Normal(state[i], r)
            end
            return state
        end

        @wren function repeated_ar(y)
            @iid step ~ Normal() size=length(y)
            state=zeros(length(y))
            state[1]=step[1]
            for t in 2:length(y)
                state[t]=0.5*state[t-1]+step[t-1]
            end
            for i in eachindex(y)
                @observe y[i] ~ Normal(state[i], 0.7)
            end
        end


        y=[0.35, 0.72, -0.41, 0.2]
        n=length(y)
        m=noisy_ar(y)
        part=marginalize(m, :step)
        @test_throws ArgumentError marginalize(repeated_ar(y), :step)
        q, r=0.7, 1.4
        for a in (-1.0, -0.7, 0.0, 1.0, 1.3)
            point=VarNamedTuple(; q, r, a)
            # The dense law also gives a reverse Cholesky draw in the
            # same order as the scalar smoother.
            A=[j>i ? 0.0 : a^(i-j) for i in 1:n, j in 1:n]
            K=q^2*A*A'
            L=cholesky(Symmetric(K+r^2*I)).L
            truth=logdensityof(MvNormalScale(zeros(n), L), y)
            @test loglikelihood(part.model, point)≈truth
            P=K/(K+r^2*I)
            F=cholesky(Symmetric(reverse(K-P*K))).L
            rng=Xoshiro(282)
            expected=P*y+reverse(F*[randn(rng) for _ in y])
            restored=part.reconstruct(Xoshiro(282), point)
            @test return_value(simulate(m, restored))≈expected
            other=marginalize(direct_ar(y, a, q, r))
            @test loglikelihood(other.model, VarNamedTuple())≈truth
            draw=other.reconstruct(Xoshiro(282), VarNamedTuple())
            @test draw[@vn(step)]≈q .* restored[@vn(step)]
        end
        x=[log(q), log(r), -0.7]
        check_marginal(part.model; point=x)
        ref=VecModel(part.model, AutoForwardDiff())
        check_gradient(VecModel(part.model, AutoMooncake()), ref, x)
        # A tiny innovation can grow past the noise scale. Squaring q
        # first would lose it and give the independent noise density.
        unstable=marginalize(noisy_ar(zeros(700)))
        p=VarNamedTuple(q=1e-200, r=1.0, a=2.0)
        score=loglikelihood(unstable.model, p)
        @test isfinite(score)
        @test score<700logdensityof(Normal(), 0.0)-20

        # Replay every innovation through the original unstable model.
        # The posterior precision stays well conditioned for this path.
        n=250
        m=noisy_ar(zeros(n))
        point=VarNamedTuple(q=1.0, r=1.0, a=1.3)
        restored=marginalize(m, :step).reconstruct(Xoshiro(282), point)
        C=Matrix{Float64}(I, n, n)
        for i in 2:n
            C[i, i-1]=-1.3
        end
        U=cholesky(Symmetric(C'*C+I)).U
        rng=Xoshiro(282)
        @test return_value(simulate(m, restored))≈U\reverse([randn(rng) for _ in 1:n])

        tiny=direct_ar([0.0], 0.5, 1e200, 1e-200)
        d=marginalize(tiny, :step).reconstruct(Xoshiro(282), VarNamedTuple())
        @test only(d[@vn(step)])≈1e-200*randn(Xoshiro(282))
    end

    @testset "Repeated kernel distances" begin
        @wren function covariance(d, y)
            s ~ Exponential()
            r ~ Exponential()
            K = sq_kernel(d, s, r) .+ sq_kernel(d, r, s) + 0.2 * I
            L = cholesky(Symmetric(K))
            @observe y ~ MvNormalScale(zeros(length(y)), L.L)
            return K
        end
        d = Float64.(((1:6) .- (1:6)') .^ 2)
        m = covariance(d, cos.(1.0:6.0))
        fast = check_model(m; backends=(DEFAULT_AD,))
        p = VarNamedTuple(s=0.5, r=1.5)
        @test return_value(simulate(fast, p)) == return_value(simulate(m, p))
        # A thread copy keeps the lookup. A second fit reuses code but
        # must take its kernel distances from the new model.
        order=[1, 4, 2, 6, 5, 3]
        shuffled=d[order, order]
        @test WrenOpt.kernel_table(d)==d[:, 1]
        @test !(WrenOpt.kernel_table(shuffled) isa Vector)
        t=[2:2:24; 1:2:23]
        lag=Float64.((t .- t') .^ 2)
        table=WrenOpt.kernel_table(lag)
        @test WrenOpt.kernel_matrix(table, 0.5, 1.5)==sq_kernel(lag, 0.5, 1.5)
        @test WrenOpt.kernel_matrix(table, 0.5, 1.5, 1.5, 0.5) ==
              sq_kernel(lag, 0.5, 1.5) .+ sq_kernel(lag, 1.5, 0.5)
        @test WrenOpt.kernel_table(repeat(reshape(collect(1.0:257.0), :, 1), 1, 3))===nothing
        for data in (d, 2 .* d, shuffled)
            model = covariance(data, cos.(1.0:6.0))
            ref = VecModel(model, AutoForwardDiff(); latent_source=FromValues(p))
            for ad in (DEFAULT_AD, AutoMooncake())
                vm = VecModel(optimize_model(model), ad; latent_source=FromValues(p))
                check_gradient(WrenCore._copy_for_thread(vm), ref, ref.sample)
            end
        end
        @wren function alias_kernel(d)
            s ~ Exponential()
            r ~ Exponential()
            d[1, 1] = 2.0
            return sq_kernel(d, s, r)
        end
        unsafe = alias_kernel(copy(d))
        @test optimize_model(unsafe) === unsafe
    end

    @testset "Nested risk sets" begin
        @wren function risks(R)
            @iid η ~ Normal() size=size(R, 2)
            @addloglikelihood -sum(log.(R * exp.(η)))
        end
        R = [0.0 1 1 0; 1 1 1 1; 0 0 1 0; 0 1 1 0]
        m = risks(R)
        fast = check_model(m; backends=ALL_BACKENDS)
        @test_throws DimensionMismatch loglikelihood(fast, VarNamedTuple(η=zeros(5)))
        for i in (1, 3)
            η = zeros(4)
            η[i] = 1000
            p = VarNamedTuple(; η)
            @test isequal(loglikelihood(fast, p), loglikelihood(m, p))
        end
        R[4, :] = [1, 0, 1, 0]
        @test WrenOpt.nested_risks(R) === nothing
        m = risks(R)
        p = VarNamedTuple(η=[-2.0, 1.0, -0.5, 0.4])
        @test logjoint(optimize_model(m), p) ≈ logjoint(m, p)
    end

    @testset "Event counts and risk sets" begin
        @wren function durations(t, d)
            r ~ Exponential()
            @addloglikelihood sum(d .* log(r) .- r .* t)
        end
        @wren function piecewise(start, stop, d, g)
            @iid a ~ Normal() size=4
            z = a[g]
            @addloglikelihood sum(d .* z .- (stop .- start) .* exp.(z))
        end
        @wren function ties(R, index)
            @iid η ~ Normal() size=size(R, 2)
            @addloglikelihood sum(η[index]) - sum(log.(R * exp.(η)))
        end
        t = collect(1.0:6.0)
        d = [0, 0, 0, 0, 1, 1]
        check_model(durations(t, d))
        check_model(piecewise(t ./ 2, t, d, [1, 1, 2, 4, 4, 2]))
        R = [1.0 1 1 1; 1 1 1 1; 0 0 1 1; 0 0 1 1]
        check_model(ties(R, collect(1:4)))
    end

    @testset "Unbalanced crossed effects" begin
        @wren function crossed_cells(y, g, h)
            @iid a ~ Normal() size=4
            @iid b ~ Normal() size=3
            s ~ Exponential()
            μ = a[g] .+ b[h]
            @batch for i in eachindex(y)
                @observe y[i] ~ Normal(μ[i], s)
            end
        end
        g = [4, 1, 1, 2, 4, 4, 1, 1]
        h = [1, 2, 2, 1, 1, 1, 3, 3]
        check_model(
            crossed_cells([0.3, 1.0, 0.2, 0.5, 1.2, 3.8, 1.0, 1.0], g, h);
            backends=ALL_BACKENDS,
        )
    end

    @testset "Correlated regression coefficients" begin
        @wren function slopes(X, y)
            @iid b ~ Normal(0.0, 1.0) size=size(X, 2)
            σ ~ Exponential()
            @track delta = b[1] - b[2]
            μ = X * b
            @batch for i in eachindex(y)
                @observe y[i] ~ Normal(μ[i], σ)
            end
            return b
        end
        x = collect(1.0:12.0)
        model = slopes(hcat(x, x .+ sin.(x)), cos.(x))
        point = VarNamedTuple(b=[0.6, -0.5], σ=0.3)
        fast = optimize_model(model; aggressive=true)
        ref = VecModel(model, AutoForwardDiff(); latent_source=FromValues(point))
        plain = VecModel(fast, nothing; latent_source=FromValues(point))
        z = plain.sample
        @test z != ref.sample
        @test typeof(return_value(plain, Float32.(z))) ===
              typeof(return_value(ref, Float32.(ref.sample)))
        src = FromValues(VarNamedTuple(), WrenCore.FromVector(z, plain.vecinfo))
        @test parameters(fast, src)[@vn(b)] ≈ point[@vn(b)]
        @test tracked_quantities(simulate(plain, z))[@vn(delta)] ≈ 1.1
        # Recover the linear map independently from basis vectors.
        V = hcat(return_value(plain, [1.0, 0.0, 0.0]), return_value(plain, [0.0, 1.0, 0.0]))
        target(u) = lp(ref, [V * u[1:2]; u[3]]) + log(abs(V[1, 1]*V[2, 2]-V[1, 2]*V[2, 1]))
        for ad in (DEFAULT_AD, REACTANT_AD)
            vm = VecModel(fast, ad; latent_source=FromValues(point))
            for u in (z, z .+ 0.2)
                score, grad = lp_and_grad(vm, u)
                @test score ≈ target(u)
                @test grad ≈ ForwardDiff.gradient(target, u)
            end
        end
    end

    @testset "Exact conditional regression coordinates" begin
        @wren function slopes(y, X)
            a ~ Normal()
            σ ~ Exponential()
            @iid b ~ Normal(0.3, 1.5) size=size(X, 2)
            μ = a .+ X * b
            @batch for i in eachindex(y)
                @observe y[i] ~ Normal(μ[i], σ)
            end
            return b
        end
        x = collect(0.1:0.1:2.0)
        m = slopes(cos.(x), hcat(x, sin.(x)))
        p = FromValues(VarNamedTuple(a=0.1, σ=0.4, b=[0.6, -0.5]))
        fast = optimize_model(m; aggressive=true)
        plain = VecModel(fast, nothing; latent_source=p)
        z = plain.sample
        @test return_value(plain, z) ≈ [0.6, -0.5]
        ref = VecModel(m, nothing; latent_source=p)
        @test typeof(return_value(plain, Float32.(z))) ===
              typeof(return_value(ref, Float32.(ref.sample)))
        # The exact conditional density and its Jacobian leave just
        # independent standard Normal coordinates beside the marginal.
        small = VecModel(marginalize(m, :b).model, nothing; latent_source=p)
        target(u) = lp(small, u[1:2]) - sum(abs2, u[3:4])/2
        offset = lp(plain, z) - target(z)
        for ad in ALL_BACKENDS
            vm = VecModel(fast, ad; latent_source=p)
            for u in (z, z .+ 0.3)
                score, g = lp_and_grad(vm, u)
                @test score ≈ target(u) + offset
                @test g ≈ ForwardDiff.gradient(target, u)
            end
        end
    end

    @testset "Logistic coordinates" begin
        @wren function votes(X, y)
            a ~ Flat()
            @iid b ~ Flat() size=size(X, 2)
            η = a .+ X * b
            @batch for i in eachindex(y)
                @observe y[i] ~ BernoulliLogit(η[i])
            end
            return a, b
        end
        x = collect(1.0:12.0)
        X = hcat(x, x .+ sin.(x))
        y = isodd.(eachindex(x))
        m = votes(X, y)
        fast = optimize_model(m; aggressive=true)
        p = FromValues(VarNamedTuple(a=0.1, b=[0.6, -0.5]))
        ref = VecModel(m, AutoForwardDiff(); latent_source=p)
        plain = VecModel(fast, nothing; latent_source=p)
        z = plain.sample
        @test typeof(return_value(plain, Float32.(z))) ===
              typeof(return_value(ref, Float32.(ref.sample)))
        # The map must whiten the information at zero log odds.
        J = stack([
            vcat(return_value(plain, u)...) for u in eachcol(Matrix{Float64}(I, 3, 3))
        ])
        A = hcat(ones(length(y)), X) * J
        @test A' * A ≈ 4I
        @test J * z ≈ ref.sample
        jac = sum(log ∘ abs, WrenOpt.diag(J))
        for ad in ALL_BACKENDS
            vm = VecModel(fast, ad; latent_source=p)
            @test vm.sample ≈ z
            for u in (z, z .+ 0.3)
                f, g = lp_and_grad(ref, J * u)
                value, grad = lp_and_grad(vm, u)
                @test value ≈ f + jac
                @test grad ≈ J' * g
            end
        end
        singular = optimize_model(votes(hcat(x, x), y); aggressive=true)
        @test VecModel(singular, nothing; latent_source=p).sample == ref.sample
    end

    @testset "Count regressions without random effects" begin
        @wren function trend(y, x)
            a ~ Normal(0.0, 3.0)
            b ~ Normal()
            @track η = a .+ b .* x
            @batch for i in eachindex(y)
                @observe y[i] ~ PoissonLog(η[i])
            end
        end
        x = collect(0.3:0.1:1.0)
        y = [0, 3, 0, 2, 1, 3, 4, 0]
        m = trend(y, x)
        p = FromValues(VarNamedTuple(a=0.2, b=0.5))
        old = VecModel(m, nothing; latent_source=p)
        fast = optimize_model(m; aggressive=true)
        R = WrenOpt.qr!([sqrt.(y .+ 0.5) .* hcat(x, ones(8)); Diagonal([1.0, 1/3])]).R
        L = reverse(R; dims=(1, 2))
        z = L * old.sample
        vm = VecModel(fast, DEFAULT_AD; latent_source=p)
        @test vm.sample ≈ z
        @test tracked_quantities(simulate(vm, z))[@vn(η)] ≈ 0.2 .+ 0.5 .* x
        f(u) = lp(old, L \ u)
        @test last(lp_and_grad(vm, z)) ≈ ForwardDiff.gradient(f, z)
    end

    @testset "Poisson random effects" begin
        @wren function rates(x, y)
            a ~ Uniform(-2.0, 2.0)
            b ~ Uniform(-1.0, 1.0)
            @iid e ~ Flat() size=length(y)
            σ ~ Exponential()
            @track η = a .+ b .* x .+ e
            @batch for i in eachindex(y)
                @observe y[i] ~ PoissonLog(η[i])
            end
            @observe @iid e ~ Normal(0.0, σ) size=length(y)
            return σ
        end
        x = collect(0.1:0.1:1.0)
        y = [0, 1, 0, 6, 2, 1, 5, 1, 0, 2]
        m = rates(x, y)
        fast = optimize_model(m; aggressive=true)
        @test fused_counts(fast)
        e = sin.(x)
        p = FromValues(VarNamedTuple(a=0.3, b=0.1, e=e, σ=0.4))
        ref = VecModel(m, AutoForwardDiff(); latent_source=p)
        plain = VecModel(fast, nothing; latent_source=p)
        z = plain.sample
        @test z != ref.sample
        @test return_value(plain, z) ≈ 0.4
        @test parameters(plain, z)[@vn(e)] ≈ e
        @test tracked_quantities(simulate(plain, z))[@vn(η)] ≈ 0.3 .+ 0.1 .* x .+ e
        # Work in the original unconstrained coordinates. The two box
        # transforms have derivatives 1 and 1/2 at their midpoints.
        k = y .+ 0.5
        R = WrenOpt.qr!(sqrt.(k) .* hcat(x ./ 2, ones(length(x)))).R
        function original(u)
            t = u[1] / R[2, 2]
            a = 4/(1+exp(-t))-2
            s = (u[2] - R[1, 2]*a) / R[1, 1]
            b = 2/(1+exp(-s))-1
            σ = exp(u[end])
            v = 1 .+ k .* σ^2
            center = (1 .- inv.(v)) .* (log.(k) .- a .- b .* x)
            return [t; s; center .+ σ .* u[3:(end-1)] ./ sqrt.(v); u[end]]
        end
        @test original(z) ≈ ref.sample
        refit = optimize_model(rates(x, y .+ 1); aggressive=true)
        @test typeof(refit) === typeof(fast)
        @test VecModel(refit, nothing; latent_source=p).sample != z
        function target(u)
            logjac = length(y)*u[end] - sum(log1p, k .* exp(2u[end]))/2
            return lp(ref, original(u)) + logjac
        end
        offset = lp(plain, z) - target(z)
        for ad in ALL_BACKENDS
            vm = VecModel(fast, ad; latent_source=p)
            @test vm.sample ≈ z
            for u in (z, z .+ 0.3)
                f, g = lp_and_grad(vm, u)
                @test f ≈ target(u) + offset
                @test g ≈ ForwardDiff.gradient(target, u)
            end
        end
    end

    @testset "Implicit return from an effect prior" begin
        @wren function effects(x, y)
            b ~ Normal()
            @iid e ~ Flat() size=length(y)
            σ ~ Exponential()
            η = b .* x .+ e
            @batch for i in eachindex(y)
                @observe y[i] ~ PoissonLog(η[i])
            end
            @observe @iid e ~ Normal(0.0, σ) size=length(y)
        end
        x = collect(1.0:8.0)
        m = optimize_model(effects(x, ones(Int, 8)); aggressive=true)
        p = VarNamedTuple(b=0.1, e=sin.(x), σ=0.5)
        @test return_value(m, p) == sin.(x)
    end

    @testset "Poisson effects with a preceding scale" begin
        @wren function rates(x, y)
            b ~ Uniform(0.1, 0.10000000001)
            σ ~ Exponential()
            @iid e ~ Normal(0.0, σ) size=length(y)
            η = b .* x .+ e
            @batch for i in eachindex(y)
                @observe y[i] ~ PoissonLog(η[i])
            end
            return b
        end
        for x in (ones(8), fill(1e-310, 8))
            m = rates(x, ones(Int, 8))
            fast = optimize_model(m; aggressive=true)
            vm = VecModel(fast, nothing; latent_source=FromPrior(Xoshiro(12)))
            # The prior's inverse transform promotes to the precision of
            # its bounds. No Float32 value lies inside this interval.
            z = zeros(Float32, 10)
            @test 0.1 < return_value(vm, z) < 0.10000000001
            @test isfinite(lp(vm, z))
            @test !all(iszero, parameters(vm, z)[@vn(e)])
        end
    end

    @testset "Count predictors and partial noncentering" begin
        @wren function votes(y, trials, x, w)
            a ~ Normal()
            b ~ Normal()
            τ ~ Gamma(2.0, 1.0)
            @track σ = 1 / sqrt(τ)
            @iid e ~ Normal(0.0, σ) size=length(y)
            @track η = a .+ b .* x .* w .+ e
            @batch for i in eachindex(y)
                @observe y[i] ~ BinomialLogit(trials[i], η[i])
            end
            return σ
        end
        x = repeat([0, 1], 4)
        w = repeat([1, 0], inner=4)
        y = [0, 3, 0, 2, 1, 3, 4, 0]
        trials = [0, 3, 1, 4, 5, 6, 8, 2]
        model = votes(y, trials, x, w)
        fast = optimize_model(model; aggressive=true)
        @test fused_counts(fast)
        p = FromValues(VarNamedTuple(a=0.25, b=-0.5, τ=4.0, e=sin.(y)))
        plain = VecModel(fast, nothing; latent_source=p)
        z = plain.sample
        @test return_value(plain, z) ≈ 0.5
        @test tracked_quantities(simulate(plain, z))[@vn(η)] ≈
              0.25 .- 0.5 .* x .* w .+ sin.(y)
        # Compare with the original joint density after the triangular map.
        # The coefficient Jacobian and binomial coefficients are constant.
        k = (y .+ 0.5) .* (trials .- y .+ 0.5) ./ (trials .+ 1)
        ref = VecModel(model, nothing; latent_source=p)
        X = hcat(ones(length(k)), x .* w)
        L = reverse(
            WrenOpt.qr!([sqrt.(k) .* reverse(X; dims=2); 1.0 0.0; 0.0 1.0]).R;
            dims=(1, 2),
        )
        anchor = log.((y .+ 0.5) ./ (trials .- y .+ 0.5))
        function target(u)
            β = L \ u[1:2]
            precision = exp(u[3]) .+ k
            e = k .* (anchor .- X * β) ./ precision .+ u[4:end] ./ sqrt.(precision)
            return lp(ref, [β; u[3]; e]) - sum(log, precision)/2
        end
        @test vector_parameters(ref, parameters(plain, z)) ≈ ref.sample
        offset = lp(plain, z) - target(z)
        for ad in ALL_BACKENDS
            vm = WrenCore._copy_for_thread(VecModel(fast, ad; latent_source=p))
            for u in (z, z .+ 0.25)
                value, grad = lp_and_grad(vm, u)
                @test value ≈ target(u) + offset
                @test grad ≈ ForwardDiff.gradient(target, u)
            end
        end

        @wren function centered(y, n, x)
            a ~ Normal()
            σ ~ Exponential()
            @iid c ~ Normal(0.0, σ) size=length(y)
            @track b = c .- mean(c)
            η = a .* x .+ b
            @batch for i in eachindex(y)
                @observe y[i] ~ BinomialLogit(n, η[i])
            end
            return b
        end
        m = centered(y, 8, x)
        fast = optimize_model(m; aggressive=true)
        @test !fused_counts(fast)
        p = FromValues(VarNamedTuple(a=0.25, σ=0.5, c=sin.(y)))
        plain = VecModel(fast, nothing; latent_source=p)
        @test return_value(plain, plain.sample) ≈ sin.(y) .- mean(sin.(y))
        @test plain.sample != VecModel(m, nothing; latent_source=p).sample
    end

    @testset "Negative binomial links" begin
        @wren function failures(y, x, r)
            b ~ Normal()
            σ ~ Exponential()
            @iid e ~ Normal(0.0, σ) size=length(y)
            η = b .* x .+ e
            @batch for i in eachindex(y)
                @observe y[i] ~ NegativeBinomial(r, WrenDists.logistic(η[i]))
            end
            return σ
        end
        @wren function counts(y, x, r)
            b ~ Normal()
            σ ~ Exponential()
            @iid e ~ Normal(0.0, σ) size=length(y)
            η = b .* x .+ e
            @batch for i in eachindex(y)
                @observe y[i] ~ NegativeBinomial(r, r / (r + exp(η[i])))
            end
            return σ
        end
        x = collect(0.1:0.1:0.8)
        y = [0, 1, 2, 3, 1, 2, 0, 4]
        r = 2.5
        k = r .* (y .+ 0.5) ./ (r .+ y .+ 0.5)
        for (f, anchor) in ((failures, log.(r ./ (y .+ 0.5))), (counts, log.(y .+ 0.5)))
            m = f(y, x, r)
            fast = optimize_model(m; aggressive=true)
            p = FromValues(VarNamedTuple(b=0.3, σ=0.5, e=sin.(x)))
            vm = VecModel(fast, DEFAULT_AD; latent_source=p)
            z = vm.sample
            v = 1 .+ k .* 0.25
            center = (1 .- inv.(v)) .* (anchor .- 0.3 .* x)
            @test z[3:end] ≈ (sin.(x) .- center) .* sqrt.(v) ./ 0.5
            @test fused_counts(fast)
            @test parameters(vm, z)[@vn(e)] ≈ sin.(x)
            ref = VecModel(fast, AutoForwardDiff(); latent_source=p)
            check_gradient(vm, ref, z .+ 0.1)
            @test logjoint(fast, p) ≈ logjoint(m, p)
        end
        # The ratio of the prior width to the noise can round to zero
        # even though the conditional width is representable.
        tiny = optimize_model(failures(zeros(Int, 8), x, 1e-300); aggressive=true)
        p = FromValues(VarNamedTuple(b=0.0, σ=1e-200, e=fill(1e-200, 8)))
        vm = VecModel(tiny, nothing; latent_source=p)
        @test vm.sample[3:end] ≈ ones(8)
    end

    @testset "Negative binomial with sampled dispersion" begin
        @wren function failures(y, x)
            b ~ Normal()
            σ ~ Exponential()
            r ~ Exponential()
            @iid e ~ Normal(0.0, σ) size=length(y)
            η = b .* x .+ e
            @batch for i in eachindex(y)
                @observe y[i] ~ NegativeBinomial(r, WrenDists.logistic(η[i]))
            end
            return nothing
        end
        @wren function overdispersed(y, x)
            b ~ Normal()
            σ ~ Exponential()
            r ~ Exponential()
            @iid e ~ Normal(0.0, σ) size=length(y)
            η = b .* x .+ e
            @batch for i in eachindex(y)
                @observe y[i] ~ NegativeBinomial(r, r/(r + exp(η[i])))
            end
            return nothing
        end
        x = collect(0.1:0.1:0.8)
        p = FromValues(VarNamedTuple(b=0.2, σ=0.5, r=2.5, e=sin.(x)))
        for (make, last_count) in ((overdispersed, 4), (overdispersed, 26), (failures, 4))
            y = [0, 1, 2, 3, 1, 2, 0, last_count]
            m = make(y, x)
            fast = optimize_model(m; aggressive=true)
            @test fused_counts(fast)
            ref = VecModel(m, nothing; latent_source=p)
            plain = VecModel(fast, nothing; latent_source=p)
            z = plain.sample
            a = y .+ 0.5
            function effects(u)
                b = u[1]*(0.2/z[1])
                r = exp(u[3])
                k = a .* r ./ (a .+ r)
                v = k .+ exp(-2u[2])
                anchor = make === failures ? log.(r ./ a) : log.(a)
                e = k .* (anchor .- b .* x) ./ v .+ u[4:end] ./ sqrt.(v)
                return b, v, e
            end
            function target(u)
                b, v, e = effects(u)
                return lp(ref, [b; u[2:3]; e]) - sum(log, v)/2
            end
            slope = ForwardDiff.derivative(2.5) do r
                src = FromValues(VarNamedTuple(; r), WrenCore.FromVector(z, plain.vecinfo))
                first(parameters(fast, src)[@vn(e)])
            end
            @test slope ≈ ForwardDiff.derivative(
                r -> first(last(effects([z[1:2]; log(r); z[4:end]]))),
                2.5,
            )
            @test vector_parameters(ref, parameters(plain, z)) ≈ ref.sample
            offset = lp(plain, z) - target(z)
            for ad in (last_count == 4 ? ALL_BACKENDS : (DEFAULT_AD,))
                vm = VecModel(fast, ad; latent_source=p)
                u = z .+ 0.2
                score, g = lp_and_grad(vm, u)
                @test score ≈ target(u) + offset
                @test g ≈ ForwardDiff.gradient(target, u)
            end
        end
    end

    include("conjugacy.jl")
    include("predictor_outputs.jl")
    include("profiles.jl")
    include("marginals.jl")
    include("mixture_axes.jl")
    include("simplex.jl")
    include("wide.jl")
    include("student.jl")
    include("group_draws.jl")
    include("county_draws.jl")
    include("contrast_draws.jl")
    include("parent_draws.jl")
    include("glm_draws.jl")
    include("poisson_draws.jl")
    include("laplace_draws.jl")
    include("binomial_draws.jl")
    include("capture_draws.jl")
    include("arma_draws.jl")
    include("gp_draws.jl")
    include("crossed_counts.jl")
    include("shared_widths.jl")
    include("series_sse.jl")
    include("persistence.jl")

    @testset "Likelihoods up to a constant" begin
        @wren function votes(y)
            p ~ Beta(2.0, 3.0)
            @observe @iid y ~ Binomial(5, p)
        end
        m = votes([1, 2, 5])
        fast = check_model(m; aggressive=true)
        point = VarNamedTuple(p=0.4)
        expected = 8 * log(0.4) + 7 * log(0.6)
        @test loglikelihood(fast, point) ≈ expected
        @test loglikelihood(optimize_model(fast), point) ≈ expected + log(50)
        @test loglikelihood(optimize_model(optimize_model(m); aggressive=true), point) ≈
              expected
        @test logjoint(posterior(fast), point) ≈ logjoint(posterior(m), point)
        @test logjoint(first(marginalize(fast)), Xoshiro(1)) ≈
              logjoint(first(marginalize(m)), Xoshiro(1))

        @wren function measured(y)
            μ ~ Normal()
            @observe @iid y ~ Normal(μ, 2.0)
        end
        point = VarNamedTuple(μ=3.0)
        fast = check_model(measured([2.0, 4.0, 6.0]); aggressive=true)
        @test loglikelihood(fast, point) ≈ -3/8

        # A chain copy keeps the kernel. New observations restore the full score.
        @wren function readings(n)
            μ ~ Normal()
            @iid y ~ Normal(μ, 2.0) size=n
        end
        original = readings(3) | (; y=[2.0, 4.0, 6.0])
        fast = check_model(original; aggressive=true)
        @test loglikelihood(fast, point) ≈ -3/8
        @test loglikelihood(WrenCore._copy_for_thread(fast), point) ≈ -3/8
        @test loglikelihood(fast, point) ≈ loglikelihood(deepcopy(fast), point)
        @test return_value(fast, point) == return_value(original, point)
        other = (; y=[0.0, 1.0, 2.0])
        @test logjoint(fast | other, point) ≈ logjoint(original | other, point)
        @test loglikelihood(optimize_model(fast | other; aggressive=true), point) ≈ -1.5
        @test simulate(decondition(fast), Xoshiro(7)) == simulate(readings(3), Xoshiro(7))

        @wren function scales_and_counts(y, k, e, n)
            a ~ Normal()
            s ~ Exponential()
            p ~ Beta(1.0, 2.0)
            @observe @iid y ~ Normal(a, s)
            @observe @iid y ~ LogNormal(a)
            @observe @iid y ~ Rayleigh(s)
            @observe @iid y ~ InverseGamma(2.0, s)
            @observe @iid y ~ Weibull(1.4, s)
            @observe @iid k ~ NegativeBinomial(2.5, p)
            @observe @iid k ~ PoissonLog(a)
            @batch for i in eachindex(k)
                @observe k[i] ~ Binomial(n[i], p)
                @observe k[i] ~ Poisson(s*e[i])
                @observe k[i] ~ PoissonLog(a+e[i])
                @observe k[i] ~ NegativeBinomial(e[i], p)
                @observe y[i] ~ Gamma(e[i], s)
                @observe y[i] ~ Gamma(s, s*e[i])
                @observe y[i] ~ Gamma(2.0, s*e[i])
            end
        end
        check_model(
            scales_and_counts([2.0, 1.0, 3.0], [1, 2, 0], [1.0, 2.0, 0.3], [3, 5, 6]);
            aggressive=true,
        )

        @wren function penalty(c)
            t ~ Normal()
            @addloglikelihood c
        end
        point = VarNamedTuple(t=0.3)
        fast = optimize_model(penalty(7.5); aggressive=true)
        @test iszero(loglikelihood(fast, point))
        @test loglikelihood(optimize_model(fast), point) == 7.5
        @test loglikelihood(optimize_model(penalty(-Inf); aggressive=true), point) == -Inf
        @wren function exposed(k, e)
            t ~ Exponential()
            for i in eachindex(k)
                @observe k[i] ~ Poisson(t * e[i])
            end
        end
        bad = exposed([2, 3], [0.0, 1.0])
        @test loglikelihood(optimize_model(bad; aggressive=true), point) == -Inf

        # A constant after a conditional return depends on which path runs.
        @wren function stopped()
            z ~ Normal()
            if z < 0
                return nothing
            end
            @addloglikelihood 1.0
        end
        m = stopped()
        fast = optimize_model(m; aggressive=true)
        for z in (-1.0, 1.0)
            point = VarNamedTuple(; z)
            @test logjoint(fast, point) == logjoint(m, point)
        end

        # Selecting a different precision must not restore a coefficient.
        @wren function precision_choice(y, probs)
            i ~ Categorical(probs)
            @observe y ~ Binomial(5, (0.5f0, 0.5)[Int(i)])
        end
        m = precision_choice(2, [0.5, 0.5])
        fast = optimize_model(m; aggressive=true)
        for i in (1, 2)
            @test loglikelihood(fast, VarNamedTuple(; i)) ≈ -5 * log(2.0) rtol=1e-6
        end
    end

    @testset "Noncentered sampler coordinates" begin
        @wren function effects(y, g)
            μ ~ Normal()
            τ ~ Exponential()
            σ ~ Exponential()
            @iid a ~ Normal(μ, τ) size=2
            @track difference = a[1] - a[2]
            for i in eachindex(y)
                y[i] ~ Normal(a[g[i]], σ)
            end
            return a
        end
        m = effects(zeros(4), [1, 2, 1, 2]) | (; y=[0.5, 2.0, -0.5, 1.0])
        fast = optimize_model(m; aggressive=true)
        values = VarNamedTuple(μ=2.0, τ=0.25, σ=1.5, a=[1.0, 2.5])
        @test parameters(fast, Xoshiro(42)) == parameters(m, Xoshiro(42))
        @test logprior(fast, values) == logprior(m, values)
        @test logjoint(fast, values) ≈ logjoint(m, values)
        @test optimize_model(fast; aggressive=true) === fast

        reference = VecModel(m, AutoForwardDiff(); latent_source=FromValues(values))
        z = [2.0, log(0.25), log(1.5), -4.0, 2.0]
        # Evaluate the original model and its change of variables independently.
        function target(v)
            a = v[1] .+ exp(v[2]) .* v[4:5]
            return lp(reference, [v[1:3]; a]) + 2 * v[2]
        end
        plain = VecModel(fast, nothing; latent_source=FromValues(values))
        @test lp(WrenCore._copy_for_thread(plain), z) ≈ target(z)
        src = WrenCore.FromVector(z, plain.vecinfo)
        @test parameters(fast, src) == values
        @test logjoint(fast, src) ≈ logjoint(m, values)
        @test return_value(fast, src) ≈ values[@vn(a)]
        @test typeof(return_value(plain, z)) ===
              typeof(return_value(reference, reference.sample))
        @test lp(plain, zeros(Int, 5)) ≈ target(zeros(Int, 5))
        for ad in (DEFAULT_AD, REACTANT_AD)
            vm = VecModel(fast, ad; latent_source=FromValues(values))
            @test vm.sample ≈ z
            @test vector_parameters(vm, values) ≈ z
            @test parameters(vm, z)[@vn(a)] ≈ values[@vn(a)]
            @test return_value(vm, z) ≈ values[@vn(a)]
            @test tracked_quantities(simulate(vm, z)) == tracked_quantities(m, values)
            @test logprior(simulate(vm, z)) ≈ logprior(m, values)
            for v in (z, z .+ 0.3)
                value, grad = lp_and_grad(vm, v)
                @test value ≈ target(v)
                @test grad ≈ ForwardDiff.gradient(target, v)
            end
        end
        full = VecModel(optimize_model(fast), nothing; latent_source=FromValues(values))
        @test full.sample ≈ reference.sample
        fixed = (; a=[1.0, 2.5])
        @test logjoint(fast | fixed, values) ≈ logjoint(m | fixed, values)

        @wren function known_width(n)
            μ ~ Normal()
            @iid a ~ Normal(μ, 2.0) size=n
        end
        m = known_width(3)
        @test optimize_model(m; aggressive=true) === m

        # Rounding just the endpoints changes the middle effect by one Float32 ulp.
        @wren function middle_effect(y)
            τ ~ Exponential(1.0f0)
            @iid a ~ Normal(16777216.0f0, τ) size=3
            @observe y ~ Normal(a[2], 1.0f0)
            return nothing
        end
        fast = optimize_model(middle_effect(16777218.0f0); aggressive=true)
        vm = VecModel(fast, nothing; latent_source=FromPrior(Xoshiro(42)))
        points = LinRange(0.0f0, 2.25f0, 4)
        @test lp(vm, points) == lp(vm, collect(points))
    end

    @testset "Group coordinates use the observed contrasts" begin
        @wren function lines(g, x, y)
            τ ~ Exponential()
            σ ~ Exponential()
            @iid a ~ Normal(0.0, τ) size=3
            @iid b ~ Normal(0.0, τ) size=3
            μ = a[g] .+ b[g] .* x
            @batch for i in eachindex(y)
                @observe y[i] ~ Normal(μ[i], σ)
            end
            return nothing
        end
        g = repeat(1:3; inner=3)
        x = repeat([-1.0, 0.0, 1.0], 3)
        noise = repeat([0.1, -0.2, 0.1], 3)
        m = lines(g, x, 5 .* g .+ noise)
        p = VarNamedTuple(τ=2.0, σ=0.5, a=[1.0, 2.0, 3.0], b=[2.0, 4.0, 6.0])
        fast = optimize_model(m; aggressive=true)
        ref = VecModel(m, nothing; latent_source=FromValues(p))
        # Only the slopes are standardized. Their Jacobian has three factors of τ.
        z = [log(2.0), log(0.5), 1.0, 2.0, 3.0, 1.0, 2.0, 3.0]
        target(v) = lp(ref, [v[1:5]; exp(v[1]) .* v[6:8]]) + 3 * v[1]
        for ad in (DEFAULT_AD, REACTANT_AD)
            vm = VecModel(fast, ad; latent_source=FromValues(p))
            @test vm.sample ≈ z
            @test parameters(vm, z) == p
            value, grad = lp_and_grad(vm, z)
            @test value ≈ target(z)
            @test grad ≈ ForwardDiff.gradient(target, z)
        end
        coordinates(model) = VecModel(
            optimize_model(model; aggressive=true),
            nothing;
            latent_source=FromValues(p),
        ).sample
        @test coordinates(lines(g, x, 5 .* g .* x .+ noise))[3:end] ≈
              [0.5, 1.0, 1.5, 2.0, 4.0, 6.0]
        @test coordinates(lines(g, x .+ 1, 5 .* g .+ noise))[3:end] ≈ ref.sample[3:end] ./ 2

        @wren function means(g, y, σ)
            τ ~ Exponential()
            a ~ WrenCore.iid(Normal(0.0, τ), 3)
            @batch for i in eachindex(y)
                @observe y[i] ~ Normal(a[g[i]], σ)
            end
        end
        @test coordinates(means(g, 5.0 .* g, 0.1))[2:end] ≈ p[@vn(a)]
        @test coordinates(means(g, 5.0 .* g, 100.0))[2:end] ≈ p[@vn(a)] ./ 2
    end

    @testset "Conditional Gaussian coordinates" begin
        @wren function lines(g, x, y)
            μ ~ Normal()
            τ ~ Exponential()
            σ ~ Exponential()
            @iid a ~ Normal(μ, τ) size=2
            @iid b ~ Normal(μ, τ) size=2
            m = a[g] .+ b[g] .* x
            @batch for i in eachindex(y)
                @observe y[i] ~ Normal(m[i], σ)
            end
            return nothing
        end
        g = [2, 1, 1, 2, 2, 1]
        x = [2.0, -2.0, 0.0, -2.0, 0.0, 2.0]
        y = [5.0, -2.0, 1.0, 0.0, 0.0, 4.0]
        m = lines(g, x, y)
        fast = optimize_model(m; aggressive=true)
        p = VarNamedTuple(μ=0.25, τ=0.7, σ=1.3, a=[-0.1, 1.0], b=[2.5, 0.5])
        ref = VecModel(m, nothing; latent_source=FromValues(p))
        # The columns are orthogonal. Their squared norms are 3 and 8.
        function target(v)
            μ, τ, σ = v[1], exp(v[2]), exp(v[3])
            va = inv(inv(τ^2) + 3 / σ^2)
            vb = inv(inv(τ^2) + 8 / σ^2)
            a = va .* (μ / τ^2 .+ [3.0, 5.0] ./ σ^2) .+ sqrt(va) .* v[4:5]
            b = vb .* (μ / τ^2 .+ [12.0, 10.0] ./ σ^2) .+ sqrt(vb) .* v[6:7]
            return lp(ref, [v[1:3]; a; b]) + log(va) + log(vb)
        end
        @test parameters(fast, Xoshiro(42)) == parameters(m, Xoshiro(42))
        for score in (logprior, loglikelihood)
            vm = VecModel(fast, nothing; latent_source=FromValues(p), lp_function=score)
            @test lp(vm, vm.sample) ≈ score(m, p)
            @test lp(vm, Real[vm.sample...]) ≈ score(m, p)
        end
        for ad in ALL_BACKENDS
            vm = VecModel(fast, ad; latent_source=FromValues(p))
            z = vm.sample
            @test parameters(vm, z)[@vn(a)] ≈ p[@vn(a)]
            @test parameters(vm, z)[@vn(b)] ≈ p[@vn(b)]
            @test logprior(simulate(vm, z)) ≈ logprior(m, p)
            @test loglikelihood(simulate(vm, z)) ≈ loglikelihood(m, p)
            for v in (z, z .+ 0.3)
                value, grad = lp_and_grad(vm, v)
                @test value ≈ target(v)
                @test grad ≈ ForwardDiff.gradient(target, v)
                @test grad[4:7] ≈ -v[4:7]
            end
        end

        @wren function means(g, y, noise)
            μ ~ Normal()
            τ ~ Exponential()
            @iid a ~ Normal(μ, τ) size=2
            @batch for i in eachindex(y)
                y[i] ~ Normal(a[g[i]], noise)
            end
            return nothing
        end
        model = means(g, zeros(6), 1.0) | (; y)
        point = VarNamedTuple(μ=1.0, τ=1.0, a=[0.0, 2.0])
        coords(m) = VecModel(
            optimize_model(m; aggressive=true),
            nothing;
            latent_source=FromValues(point),
        )
        vm = coords(model)
        @test vm.sample ≈ [1.0, 0.0, -2.0, 1.0]
        @test parameters(WrenCore._copy_for_thread(vm), vm.sample)[@vn(a)] ≈ point[@vn(a)]
        @test parameters(vm, Float32.(vm.sample))[@vn(a)] isa Vector{Float32}
        slope = ForwardDiff.derivative(1.0) do μ
            src = FromValues(VarNamedTuple(; μ), WrenCore.FromVector(vm.sample, vm.vecinfo))
            first(parameters(vm.model, src)[@vn(a)])
        end
        @test slope ≈ 1 / 4
        # A tiny prior width can round both effects to μ. The sampler
        # must still see the full standard Normal penalty for z.
        z = [1.0, log(1e-20), 0.0, 0.0]
        @test lp(vm, z) - lp(vm, [z[1:2]; 1.0; -2.0]) ≈ 2.5
        @test coords(vm.model | (; y=zeros(6))).sample ≈ [1.0, 0.0, -0.5, 3.5]
        @test coords(vm.model | (; y=10.0 .* g)).sample ≈ [1.0, 0.0, 0.0, 2.0]
        # One and four readings give a common scale for two readings.
        # The likelihood must still score the actual observations.
        groups = [2, 1, 2, 2, 2]
        uneven = means(groups, zeros(5), 1.0) | (; y=[0.0, 1.0, 1.0, 0.0, 1.0])
        original = VecModel(uneven, nothing; latent_source=FromValues(point))
        function uneven_target(z)
            precision = exp(-2 * z[2])
            variance = inv(precision + 2)
            center = variance .* (precision * z[1] .+ [2.0, 1.0])
            a = center .+ sqrt(variance) .* z[3:4]
            return lp(original, [z[1:2]; a]) + log(variance)
        end
        fitted = optimize_model(uneven; aggressive=true)
        for ad in ALL_BACKENDS
            vm = VecModel(fitted, ad; latent_source=FromValues(point))
            z = vm.sample
            @test z ≈ [1.0, 0.0, -sqrt(3), 4 / sqrt(3)]
            @test parameters(WrenCore._copy_for_thread(vm), z)[@vn(a)] ≈ point[@vn(a)]
            result = simulate(vm, z)
            @test logprior(result) ≈ logprior(uneven, point)
            @test loglikelihood(result) ≈ loglikelihood(fitted, point)
            v = z .+ 0.3
            value, grad = lp_and_grad(vm, v)
            # Fixed noise lets the likelihood drop a constant.
            @test value - lp(vm, z) ≈ uneven_target(v) - uneven_target(z)
            @test grad ≈ ForwardDiff.gradient(uneven_target, v)
        end
        unbalanced = means([1, 2, 2, 2, 2, 2], zeros(6), 1.0) | (; y=zeros(6))
        @test coords(unbalanced).sample ≈ [1.0, 0.0, -1.0, 1.0]
        # The shared error is resolvable, but the smaller error is not.
        precise = means(groups, zeros(5), 2.0 * eps(1.0f0)) | (; y=ones(5))
        @test coords(precise).sample ≈ [1.0, 0.0, -1.0, 1.0]
        narrow = means(g, zeros(6), 1e-20) | (; y=ones(6))
        @test coords(narrow).sample ≈ [1.0, 0.0, -1.0, 1.0]

        @wren function late_noise(g, y)
            μ ~ Normal()
            τ ~ Exponential()
            @iid a ~ Normal(μ, τ) size=2
            σ ~ Exponential()
            @batch for i in eachindex(y)
                @observe y[i] ~ Normal(a[g[i]], σ)
            end
        end
        late = optimize_model(late_noise(g, y); aggressive=true)
        q = VarNamedTuple(μ=1.0, τ=0.5, a=[0.0, 2.0], σ=1.0)
        @test VecModel(late, nothing; latent_source=FromValues(q)).sample ≈
              [1.0, log(0.5), -2.0, 2.0, 0.0]
    end

    @testset "Indexed Normal draws" begin
        @wren function states(y)
            s ~ Exponential()
            h = zeros(length(y))
            h[1] ~ Normal(0.0, s)
            for i in 2:length(y)
                h[i] ~ Normal(h[i-1], s)
            end
            @track total = sum(h)
            @batch for i in eachindex(y)
                y[i] ~ Normal(h[i], 0.75)
            end
            return h
        end
        @wren function shocks(y)
            s ~ Exponential()
            @iid z ~ Normal() size=length(y)
            h = cumsum(s .* z)
            @batch for i in eachindex(y)
                @observe y[i] ~ Normal(h[i], 0.75)
            end
        end
        y = [0.2, 0.1, -0.5, 0.4]
        model = states(zeros(length(y))) | (; y)
        check_model(model)
        fast = optimize_model(model; aggressive=true)
        @test parameters(fast, Xoshiro(42)) == parameters(model, Xoshiro(42))
        values = VarNamedTuple(s=0.5, h=[1.0, 0.5, 0.0, 0.25])
        v = [log(0.5), 2.0, -1.0, -1.0, 0.5]
        reference =
            VecModel(shocks(y), AutoForwardDiff(); latent_source=FromPrior(Xoshiro(43)))
        for ad in (DEFAULT_AD, REACTANT_AD)
            vm = VecModel(fast, ad; latent_source=FromValues(values))
            @test vm.sample ≈ v
            @test vector_parameters(vm, values) ≈ v
            @test return_value(vm, v) ≈ values[@vn(h)]
            @test parameters(vm, v)[@vn(h[3])] ≈ 0.0
            @test tracked_quantities(simulate(vm, v)) == tracked_quantities(model, values)
            @test logprior(simulate(vm, v)) ≈ logprior(model, values)
            for point in (v, v .+ 0.3)
                check_gradient(vm, reference, point)
            end
        end
        full = VecModel(optimize_model(fast), nothing; latent_source=FromValues(values))
        @test full.sample ≈ [log(0.5), 1.0, 0.5, 0.0, 0.25]
        fixed = (; h=values[@vn(h)])
        @test logjoint(fast | fixed, values) ≈ logjoint(model | fixed, values)

        @wren function independent(n)
            μ ~ Normal()
            h = zeros(n)
            for i in eachindex(h)
                h[i] ~ Normal(μ, 1.5)
            end
            return h
        end
        check_model(independent(5); backends=(DEFAULT_AD,))
        vm = VecModel(optimize_model(independent(2)), nothing)
        @test isfinite(lp(vm, [0.0, 1.5e154, 1.5e154]))

        @wren function short_group()
            s ~ Exponential()
            x = zeros(1)
            for i in eachindex(x)
                x[i] ~ Normal(0.0, s)
            end
        end
        small = VecModel(optimize_model(short_group(); aggressive=true), nothing)
        @test lp(small, Real[0.0, 1]) ≈ lp(small, [0.0, 1.0])
        @test lp(small, Float16[0, 300]) ≈ lp(small, [0.0, 300.0]) rtol=1e-5

        @wren function empty_group(n)
            x = zeros(n)
            for i in eachindex(x)
                x[i] ~ Normal(μ, 1.0)
            end
            μ ~ Normal()
        end
        empty = empty_group(0)
        @test lp(VecModel(optimize_model(empty), nothing), [0.3]) ≈
              lp(VecModel(empty, nothing), [0.3])

        @wren function varying_width(scales)
            x = zeros(length(scales))
            for i in eachindex(x)
                x[i] ~ Normal(0.0, scales[i])
            end
        end
        m = varying_width([1.0, 0.5])
        @test optimize_model(m; aggressive=true) === m
    end

    @testset "Reordered likelihood arithmetic" begin
        @wren function factors(x)
            a ~ Normal()
            s ~ Exponential()
            @addloglikelihood a * sum(log.(x .* s))
            @addloglikelihood -sum(log.(x ./ s)) + sum(log.(s ./ x))
            @addloglikelihood sum(x .+ a) - 0.3 * sum(a .- x) + sum(x .- a)
            @addloglikelihood -sum(abs2, s .* x) - sum(abs, x ./ s)
        end
        m = factors([1.0, 0.1, 0.8, 2.0])
        fast = check_model(m; aggressive=true)
        point = VarNamedTuple(a=0.25, s=1.5)
        @test loglikelihood(fast, point) ≈ loglikelihood(m, point)
        @wren divided(x, s) = @addloglikelihood -sum(abs2, x ./ s)
        m = divided([0.0, 1.0], 0.0)
        @test isnan(loglikelihood(optimize_model(m; aggressive=true), Xoshiro(4)))
        @wren function centered(x)
            μ ~ Normal()
            @addloglikelihood sum(x .- μ)
        end
        m = centered(1e14 .+ [0.0, 0.015625, 0.0])
        fast = optimize_model(m; aggressive=true)
        @test fast !== m
        @test loglikelihood(fast, VarNamedTuple(μ=1e14)) ≈ 0.015625
    end

    @testset "Custom exponential family" begin
        @wren function lengths(y)
            s ~ Exponential()
            @observe @iid y ~ Rayleigh(s)
        end
        check_model(lengths([0.3, 0.4, 1.1, 2.1]))
        invalid = lengths([1.0, 0.0])
        @test optimize_model(invalid) === invalid
    end

    @testset "Indexed binary responses and shared trial counts" begin
        @wren function indicators(y)
            @iid η~Normal() size=length(y)
            @batch for i in eachindex(y)
                @observe y[i]~BernoulliLogit(η[i])
            end
        end
        y=repeat([true, false, false], 25)
        fast=check_model(indicators(y); backends=ALL_BACKENDS)
        certain=VarNamedTuple(η=ifelse.(y, Inf, -Inf))
        @test loglikelihood(fast, certain)==0.0
        @test loglikelihood(optimize_model(indicators(fill(2, 75))), certain)==-Inf

        @wren function counts(y, n)
            @iid η~Normal() size=length(y)
            @batch for i in eachindex(y)
                @observe y[i]~BinomialLogit(n[i], η[i])
            end
        end
        n=repeat([0, 2, 4, 4], 32)
        model=counts(repeat([0, 0, 2, 4], 32), n)
        fast=check_model(model; backends=ALL_BACKENDS)
        check_model(model; aggressive=true)
        for η in (repeat([Inf, -Inf, 0.0, Inf], 32), fill(0.25f0, length(n)))
            values=VarNamedTuple(; η)
            @test loglikelihood(fast, values) ≈ loglikelihood(model, values)
        end

        # A tiny move away from the mode changes the total by about 1.2e-10.
        # Combining the counts before cancellation loses several decimal places.
        large=optimize_model(counts(fill(1_000_000, 320), fill(4_000_000, 320)))
        at(x) = loglikelihood(large, VarNamedTuple(η=fill(x, 320)))
        @test abs(at(-log(3.0)+1e-9)-at(-log(3.0))) < 1e-6
    end

    @testset "Loop invariants and scalar promotion" begin
        @wren function centered_counts(y, n, x)
            @iid z ~ Normal() size=length(y)
            @track b = z .- mean(z)
            η = b .+ (x .- mean(x))
            @batch for i in eachindex(y)
                @observe y[i] ~ BinomialLogit(n[i], η[i])
            end
        end
        centered = centered_counts([1, 0, 2], [4, 3, 5], [2.0, 1.0, 0.1])
        check_model(centered)
        check_model(centered; aggressive=true)

        @wren function residuals(y, offsets)
            @iid μ ~ Normal() size=length(y)
            t ~ Normal()
            for i in eachindex(y)
                @observe y[i] ~ Normal(μ[i], exp(t) * sqrt(sum(abs2, offsets)))
            end
        end
        check_model(residuals([0.1, 0.5, 1.2], [0.2, 0.3]))
        @wren function narrow_rows(y, μ)
            σ ~ Exponential()
            for i in eachindex(y)
                @observe y[i] ~ Normal(μ[i], σ)
            end
        end
        # A sum of integer squared residuals would overflow before division.
        check_model(narrow_rows(Int8[100, 100], Int8[0, 0]))
        @wren function shared_scale(y, μ, σ)
            for i in eachindex(y)
                @observe y[i] ~ Normal(μ[i], σ)
            end
        end
        # A shared vector must not become an extra indexed argument.
        bad = shared_scale([1.0, 2.0], [0.0, 0.0], [1.0, 2.0])
        @test_throws MethodError loglikelihood(optimize_model(bad), Xoshiro(4))
        @wren function calibration(y, x)
            a ~ Normal()
            b ~ Normal()
            for i in eachindex(y)
                @observe y[i] ~ Normal(a+b*log(x[i]))
            end
        end
        check_model(calibration(sin.(1:10), collect(1.0:10.0)))
        bad = calibration(ones(10), fill(-1.0, 10))
        @test_throws DomainError loglikelihood(optimize_model(bad), Xoshiro(4))

        @wren function votes_by_row(y, n, g, x)
            @iid a ~ Normal() size=2
            b ~ Normal()
            for i in eachindex(y)
                @observe y[i] ~ BinomialLogit(n[i], a[g[i]]+b*x[i])
            end
        end
        check_model(
            votes_by_row([1, 0, 1, 2], [2, 3, 1, 5], [2, 1, 2, 1], [1.0, 0.0, 1.0, 0.0]),
        )
    end

    @testset "Hoisting inside rows and broadcasts" begin
        @wren function rates(y, x)
            t ~ Normal()
            for i in eachindex(y)
                @observe y[i] ~ PoissonLog(exp(t) * log(x[i]))
            end
        end
        check_model(rates([3, 0, 1, 5], [1.1, 0.9, 0.8, 1.2]))
        @wren function batch_rates(y, x)
            t ~ Normal()
            @batch for i in eachindex(y)
                @observe y[i] ~ PoissonLog(exp(t) * log(x[i]))
            end
        end
        check_model(batch_rates([3, 0, 1, 5], [1.1, 0.9, 0.8, 1.2]))
        @wren function penalties(x)
            t ~ Normal()
            for i in eachindex(x)
                @addloglikelihood -abs2(exp(t) - log(x[i]))
            end
        end
        check_model(penalties([1.0, 2.0, 3.0]))
        @wren function mixed_penalty(x)
            @addloglikelihood 1.0
            for i in eachindex(x)
                @addloglikelihood x[i]
            end
        end
        mixed = mixed_penalty(Float32[1e8, 1, -1e8])
        @test loglikelihood(optimize_model(mixed), Xoshiro(4)) === 2.0
        @wren function curves(x)
            t ~ Normal()
            fit = tanh.(log.(x) .+ exp.(t .+ 0.5))
            @addloglikelihood -sum(abs2, fit)
            return fit
        end
        m = curves([1.0, 2.0, 3.0])
        fast = check_model(m)
        p = VarNamedTuple(t=0.2)
        result = return_value(simulate(fast, p))
        result[1] = -1
        @test return_value(simulate(fast, p)) == return_value(simulate(m, p))
        invalid = curves([-1.0, 2.0])
        @test_throws DomainError logjoint(optimize_model(invalid), p)

        @wren function empty_rows(y, x)
            t ~ Normal()
            for i in eachindex(y)
                @observe y[i] ~ Normal(log(x[i]) * exp(t))
            end
        end
        m = empty_rows(Float64[], [-1.0])
        @test logjoint(optimize_model(m), p) == logjoint(m, p)
    end

    @testset "Fixed scale multipliers" begin
        @wren function durations(y, e)
            t ~ Exponential()
            a ~ Exponential()
            for i in eachindex(y)
                @observe y[i] ~ Gamma(a, e[i]*t)
            end
            for i in eachindex(y)
                @observe y[i] ~ InverseGamma(a, t*e[i])
            end
            for i in eachindex(y)
                @observe y[i] ~ Exponential(e[i]*t)
            end
            for i in eachindex(y)
                @observe y[i] ~ Weibull(1.5, e[i]*t)
            end
        end
        check_model(durations([1.2, 0.7, 0.8], [0.5, 0.25, 4.0]))
    end

    @testset "Gaussian moments, shape and observables" begin
        @wren function location(y)
            μ ~ Normal()
            σ ~ Exponential()
            @track variance = σ^2
            @observe @iid y ~ Normal(μ, σ)
            return (μ, y)
        end
        model = location([0.3 1.2; 1.7 2.5])
        fast = check_model(model)
        a = simulate(model, Xoshiro(21))
        b = simulate(fast, Xoshiro(21))
        @test typeof(a) === typeof(b)
        @test parameters(a) == parameters(b)
        @test tracked_quantities(a) == tracked_quantities(b)
        @test return_value(a) == return_value(b)
        @test logjoint(a) ≈ logjoint(b)

        device_model = Reactant.to_rarray(fast)
        params = parameters(a)
        compiled = Reactant.@compile simulate(device_model, params)
        @test Float64(logjoint(compiled(device_model, params))) ≈ logjoint(a)

        model = location(1e14 .+ [0.0, 0.015625, 0.015625, 0.03125])
        values = VarNamedTuple(μ=1e14, σ=0.02)
        @test loglikelihood(optimize_model(model), values) ≈ loglikelihood(model, values)
    end

    @testset "Transformed observations" begin
        @wren function readings(f)
            μ ~ Normal(666.0, 5.0)
            σ ~ Exponential()
            y = to_celsius.(f)
            for i in eachindex(y)
                @observe y[i] ~ Normal(μ, σ)
            end
        end
        @wren function temperatures(f)
            μ ~ Normal(666.0, 5.0)
            σ ~ Exponential()
            y = to_celsius.(f)
            @observe @iid y ~ Normal(μ, σ)
        end
        f = [1227.2, 1227.2, 1232.6]
        loop = check_model(readings(f))
        @test return_value(simulate(loop, Xoshiro(42))) === nothing
        point = VarNamedTuple(μ=665.0, σ=1.0)
        small, _ = marginalize(loop, :μ)
        conditional = Normal((666/25 + sum(to_celsius, f))/(1/25 + 3), inv(sqrt(1/25 + 3)))
        @test logjoint(loop, point) - logjoint(small, VarNamedTuple(σ=1.0)) ≈
              logdensityof(conditional, 665.0)
        batch = check_model(temperatures(f))
        y = return_value(simulate(batch, Xoshiro(42)))
        @test y == to_celsius.(f)
        y[1] = 0
        @test return_value(simulate(batch, Xoshiro(42))) == to_celsius.(f)

        @wren function squared(x)
            θ ~ Exponential()
            y = abs2.(x)
            @observe @iid y ~ Exponential(θ)
            return θ
        end
        model = squared([-1.0, 0.0, 2.0])
        fast = check_model(model)
        @test return_value(simulate(fast, Xoshiro(42))) == return_value(model, Xoshiro(42))

        @wren function counted(f)
            y = counted_conversion.(f)
            @observe @iid y ~ Normal()
        end
        model = counted(f)
        @test optimize_model(model) === model
        @test conversions[] == 0
        @wren function custom(f)
            y = custom_conversion.(f)
            @observe @iid y ~ Normal()
        end
        model = custom(f)
        @test optimize_model(model) === model
    end

    @testset "Chain copies score the summary" begin
        @wren function lengths()
            s ~ Exponential()
            @iid y ~ Rayleigh(s) size=3
        end
        model = lengths() | (; y=[1, 2, 3])
        original = VecModel(model, nothing)
        fast = VecModel(optimize_model(model), nothing)
        chain = WrenCore._copy_for_thread(fast)
        point = [0.2]
        row_scores[] = 0
        expected = lp(original, point)
        @test row_scores[] == 3
        row_scores[] = 0
        @test lp(fast, point) ≈ expected
        @test iszero(row_scores[])
        @test lp(chain, point) ≈ expected
        @test iszero(row_scores[])
    end

    @testset "Conditioning and implicit returns" begin
        @wren function tosses(prior)
            p ~ prior
            @iid y ~ Bernoulli(p) size=4
        end
        pool = tosses(Beta(2.0, 3.0)) | (; y=BitVector([true, false, false, true]))
        check_model(pool; backends=(DEFAULT_AD,))

        @wren function draws(n)
            m ~ Normal()
            y ~ iid(Normal(m), n)
        end
        data = [1.0, -0.5, 0.8]
        model = draws(3) | (; y=data)
        fast = check_model(model; backends=ALL_BACKENDS)
        values = VarNamedTuple(m=0.2)
        @test return_value(fast, values) == data
        @test return_value(simulate(fast, values)) == data
        copied = deepcopy(fast)
        @test conditioned(copied).y !== conditioned(fast).y
        @test return_value(simulate(copied, values)) === conditioned(copied).y
        @test optimize_model(copied) === copied
        replacement = (; y=reverse(data) .+ 1)
        changed = fast | replacement
        @test logjoint(changed, values) ≈ logjoint(model | replacement, values)
        @test logjoint(optimize_model(changed), values) ≈ logjoint(changed, values)
        @test simulate(decondition(fast), Xoshiro(7)) == simulate(draws(3), Xoshiro(7))

        # A parent can supply observations directly to an already prepared child.
        @wren function outer(inner)
            child ~ inner
        end
        parent = outer(fast) | (; child=replacement)
        @test loglikelihood(parent, VarNamedTuple(child=values)) ≈
              loglikelihood(model | replacement, values)
        reference = outer(model) | (; child=replacement)
        check_gradient(
            VecModel(parent, DEFAULT_AD),
            VecModel(reference, AutoForwardDiff()),
            [0.2],
        )

        # Reactant regenerates the evaluator from the statements.
        for (m, raw) in ((changed, model | replacement), (decondition(fast), draws(3)))
            source = FromPrior(Xoshiro(7))
            ref = VecModel(raw, AutoForwardDiff(); latent_source=source)
            vm = VecModel(
                m,
                REACTANT_AD;
                latent_source=FromValues(parameters(ref, ref.sample)),
            )
            check_gradient(vm, ref, ref.sample)
        end

        @wren function batches(x)
            θ ~ Normal()
            @batch for i in eachindex(x)
                x[i] ~ Normal(θ)
            end
        end
        batch = batches(zeros(3)) | (; x=data)
        optimized = optimize_model(batch)
        @test optimized !== batch
        @test logjoint(optimized, Xoshiro(3)) ≈ logjoint(batch, Xoshiro(3))
        @test simulate(decondition(optimized), Xoshiro(3)) ==
              simulate(decondition(batch), Xoshiro(3))
    end

    @testset "Discrete likelihoods and normalizing constants" begin
        @wren function counts(x, y, trials)
            p ~ Beta(2.0, 3.0)
            η ~ Normal()
            for i in eachindex(x)
                @observe x[i] ~ Bernoulli(p)
            end
            @observe @iid x ~ BernoulliLogit(η)
            @observe @iid y ~ Binomial(trials, p)
            @observe @iid y ~ BinomialLogit(trials, η)
            @observe @iid y ~ Geometric(p)
            @observe @iid y ~ Poisson(p)
            @observe @iid y ~ PoissonLog(η)
        end
        check_model(counts(Bool[0, 1, 0, 1], [0, 2, 4, 5], 5))

        @wren function rate(k, n)
            p ~ Uniform()
            @observe k ~ Binomial(n, p)
        end
        check_model(rate(5, 12))
        @wren function fixed_trials(y, trials)
            @iid η ~ Normal() size=length(y)
            @batch for i in eachindex(y)
                @observe y[i] ~ BinomialLogit(trials, η[i])
            end
        end
        check_model(fixed_trials([0, 3, 5], 5))
        invalid = rate(6, 5)
        @test optimize_model(invalid) === invalid

        @wren low_probability(k) = @observe k ~ Binomial(100_000, 1.0f-5)
        low = low_probability(1)
        @test loglikelihood(optimize_model(low), Xoshiro(1)) ==
              loglikelihood(low, Xoshiro(1))

        @wren function varying_counts(y, trials, x)
            b ~ Normal()
            @track η = x .* b
            @batch for i in eachindex(y)
                @observe y[i] ~ BinomialLogit(trials[i], η[i])
            end
            @batch for i in eachindex(y)
                @observe y[i] ~ PoissonLog(η[i])
            end
            return η
        end
        varying = varying_counts([0, 1, 4, 2], [0, 3, 4, 6], [-1.0, 2.0, 0.0, 1.0])
        fast = check_model(varying)
        check_model(varying; aggressive=true)
        a = simulate(varying, Xoshiro(12))
        b = simulate(fast, Xoshiro(12))
        @test return_value(a) == return_value(b)
        @test tracked_quantities(a) == tracked_quantities(b)

        @wren function large_counts(y)
            @iid η ~ Normal(0.0f0, 1.0f0) size=2
            @batch for i in eachindex(y)
                @observe y[i] ~ PoissonLog(η[i])
            end
        end
        high = large_counts(fill(1_000_000, 2))
        point = fill(Float32(log(1e6)), 2)
        @test lp_and_grad(VecModel(high, DEFAULT_AD), point) ==
              lp_and_grad(VecModel(optimize_model(high), DEFAULT_AD), point)

        @wren function poisson_rows(y, η)
            @batch for i in eachindex(y)
                @observe y[i] ~ PoissonLog(η[i])
            end
        end
        for (k, η) in ((265, log(265.0)), (10^12, log(1e12)), (2, 1e308))
            model = poisson_rows([0, k], [-Inf, η])
            @test loglikelihood(optimize_model(model), Xoshiro(1)) ≈
                  logdensityof(PoissonLog(η), k)
        end

        @wren coin(x, p) = @observe @iid x ~ Bernoulli(p)
        for p in (0.0, 1.0)
            model = optimize_model(coin(fill(p, 4), p))
            @test loglikelihood(model, Xoshiro(1)) == 0
            @test loglikelihood(optimize_model(coin(fill(1 - p, 4), p)), Xoshiro(1)) == -Inf
        end

        @wren function categories(y)
            @iid weights ~ Exponential() size=3
            p = weights ./ sum(weights)
            @observe @iid y ~ Categorical(p)
        end
        check_model(categories([1, 3, 1, 1, 3, 2, 2]))

        @wren function mixture(y, group)
            @iid p ~ Dirichlet(ones(3)) size=2
            @iid q ~ Dirichlet(ones(2)) size=2
            probabilities = p * q
            @batch for i in eachindex(y)
                @observe y[i] ~ Categorical(probabilities[:, group[i]])
            end
        end
        # Test the compiled likelihood directly. The simplex transform in the
        # original model needs scalar indexing.
        model = mixture([3, 1, 3, 1, 3], [2, 1, 2, 1, 1])
        fast = check_model(model; backends=(DEFAULT_AD,))
        params = parameters(model, Xoshiro(42))
        device_model = Reactant.to_rarray(fast)
        compiled = Reactant.@compile loglikelihood(device_model, params)
        @test Float64(compiled(device_model, params)) ≈ loglikelihood(model, params)
        check_model(mixture([3, 1, 3], [2, 2, 2]); backends=(DEFAULT_AD,))
        # Fewer draws than categories. Count only the observed pairs.
        check_model(mixture([1, 1], [1, 1]); backends=(DEFAULT_AD,))
        invalid = mixture([1, 4], [1, 1])
        @test loglikelihood(optimize_model(invalid), params) == -Inf
        bad_column = mixture([1, 2, 3], [1, 3, 1])
        @test_throws BoundsError loglikelihood(optimize_model(bad_column), params)

        @wren function simplex_grid()
            @iid α ~ Exponential() size=3
            @iid p ~ Dirichlet(α) size=(2, 3)
            @addloglikelihood sum(abs2, p)
            return p
        end
        grid = simplex_grid()
        reduced = check_model(grid; backends=(DEFAULT_AD, AutoMooncake()))
        @test parameters(reduced, Xoshiro(42)) == parameters(grid, Xoshiro(42))
        # All three sampled concentrations equal one at this point.
        reference = VecModel(grid, AutoForwardDiff())
        check_gradient(VecModel(reduced, DEFAULT_AD), reference, zero(reference.sample))

        @wren function repeated(y)
            p ~ Beta(2.0, 3.0)
            @observe @iid y ~ IntegerPoisson(p)
            @observe @iid y ~ NegativeBinomial(1.5, p)
        end
        check_model(repeated([0, 4, 0, 4, 0, 0]))

        @wren rates(x, η) = @observe @iid x ~ PoissonLog(η)
        for (x, η) in ((zeros(Int, 5), -Inf), ([10^9, 10^9 + 1], log(1e9)))
            model = rates(x, η)
            @test loglikelihood(optimize_model(model), Xoshiro(1)) ≈
                  loglikelihood(model, Xoshiro(1))
        end
    end

    @testset "Positive and bounded observations" begin
        @wren function positive(y)
            a ~ Exponential()
            b ~ Exponential()
            @observe @iid y ~ HalfNormal(a, b)
            @observe @iid y ~ LogNormal(a, b)
            @observe @iid y ~ Exponential(a)
            @observe @iid y ~ Gamma(a, b)
            @observe @iid y ~ InverseGamma(a, b)
            @observe @iid y ~ Beta(a, b)
            @observe @iid y ~ Uniform(0, 1 + b)
        end
        check_model(positive([0.1, 0.3, 0.6, 0.8]))
    end

    @testset "Powers, bounds and repeated values" begin
        @wren function durations(y)
            scale ~ Exponential()
            @observe @iid y ~ Weibull(1.7, scale)
        end
        check_model(durations([0.25, 0.75, 1.0, 3.0]))
        @wren mixed_weibull(y) = @observe @iid y ~ Weibull(1.7f0, 2)
        model = mixed_weibull([1, 2])
        @test loglikelihood(optimize_model(model), Xoshiro(1)) ≈
              loglikelihood(model, Xoshiro(1))
        for y in ([0.0, 1.0], [-1.0, 1.0])
            model = durations(y)
            @test optimize_model(model) === model
        end

        @wren failures(y, p) = @observe @iid y ~ NegativeBinomial(2.5, p)
        for y in (zeros(Int, 4), [0, 1, 2, 3], [0, 4, 1000]), p in (0.25, 1.0)
            model = failures(y, p)
            @test loglikelihood(optimize_model(model), Xoshiro(1)) ≈
                  loglikelihood(model, Xoshiro(1))
        end

        @wren function bounds_only(y)
            @observe @iid y ~ TruncatedFlat(0, 2)
            @observe @iid y ~ PositiveFlat()
            @observe @iid y ~ Flat()
        end
        for y in ([0.0, 1.0, 2.0], [-1.0, 0.0, 0.0], [1.0, 3.0, 1.0])
            model = bounds_only(y)
            @test optimize_model(model) !== model
            @test loglikelihood(optimize_model(model), Xoshiro(1)) ==
                  loglikelihood(model, Xoshiro(1))
        end

        @wren function rounded(y)
            m ~ Normal()
            s ~ Exponential()
            @observe @iid y ~ Cauchy(m, s)
            @observe @iid y ~ Logistic(m, s)
        end
        check_model(rounded([0.2, 0.2, 0.2, 0.5]))
        distinct = rounded([0.2, 0.3, 0.4, 0.5])
        @test optimize_model(distinct) === distinct

        @wren function limits(y, group, lo)
            for i in eachindex(y)
                @observe y[i] ~ TruncatedFlat(lo[group[i]], 2.0)
            end
        end
        model = limits(zeros(4), [1, 1, 1, 2], [-1.0, 1.0])
        @test loglikelihood(optimize_model(model), Xoshiro(1)) == -Inf
    end

    @testset "Independent vector observations" begin
        @wren function compositions(y, n)
            @iid α ~ Exponential() size=3
            @observe @iid y ~ Dirichlet(α) size=n
        end
        y = [0.2 0.3; 0.5 0.6; 0.3 0.1]
        check_model(compositions(y, 2))
        for model in
            (compositions(y, 3), compositions(zeros(3, 2), 2), compositions(y ./ 2, 2))
            @test optimize_model(model) === model
        end
        wrong_size = compositions(fill(0.5, 2, 3), 3)
        @test_throws DimensionMismatch loglikelihood(optimize_model(wrong_size), Xoshiro(1))
        nonnative = compositions(y, Int32(2))
        @test optimize_model(nonnative) === nonnative

        @wren function repeated_counts(y)
            @iid w ~ Exponential() size=3
            p = w ./ sum(w)
            @observe y ~ iid(Multinomial(5, p), (2, 2))
        end
        counts = reshape(repeat([1 0; 3 4; 1 1], 1, 2), 3, 2, 2)
        check_model(repeated_counts(counts))
        check_model(repeated_counts(counts); aggressive=true)
        counts[1, 1, 2] += 1
        invalid = repeated_counts(counts)
        @test optimize_model(invalid) === invalid

        @wren deterministic(y, p, n) = @observe @iid y ~ Multinomial(n, p) size=6
        n = 1_000_002
        for p in (Float32[1, 0], Float64[1, 0])
            model = deterministic(repeat([n, 0], 1, 6), p, n)
            @test loglikelihood(optimize_model(model), Xoshiro(1)) == 0
        end

        @wren function correlated(y, L)
            @iid μ ~ Normal() size=2
            @observe @iid y ~ MvNormalScale(μ, L) size=size(y, 2)
        end
        x = collect(1.0:12)
        check_model(correlated(permutedims(hcat(x, 2x)), [2.0 0.0; 0.4 1.5]))
    end

    @testset "Repeated selectors" begin
        @wren function grouped(y, group)
            @iid m ~ Normal() size=maximum(group)
            s ~ Exponential()
            for i in eachindex(y)
                @observe y[i] ~ Normal(m[group[i]], s)
            end
        end
        check_model(grouped([0.3, 1.2, 0.7, 1.5, 2.3], [3, 1, 3, 3, 1]))
        check_model(grouped([0.3, 1.2, 0.7, 1.5, 2.3, 0.9], [3, 1, 3, 3, 1, 1]))
        check_model(grouped([0.3, 1.2, 0.7, 1.5, 2.3], [2, 1, 2, 2, 1]); aggressive=true)

        @wren function indexed(y, group)
            @iid m ~ Normal() size=2
            μ = m[group]
            @batch for i in eachindex(y)
                @observe y[i] ~ Normal(μ[i])
            end
        end
        check_model(indexed([0.3, 1.2, 0.7, 1.5, 2.3], [2, 1, 2, 2, 1]))

        @wren function slopes(y, group, x)
            @iid a ~ Normal() size=2
            @iid b ~ Normal() size=2
            μ = a[group] .+ b[group] .* x
            @batch for i in eachindex(y)
                @observe y[i] ~ Normal(μ[i])
            end
        end
        check_model(slopes(collect(1.0:6.0), [1, 2, 1, 1, 1, 2], [1, 1, 2, 1, 2, 1]))
        unique_rows = slopes(zeros(3), [1, 1, 2], [1, 2, 3])
        @test optimize_model(unique_rows) === unique_rows

        @wren function shifted(y, group, x, offset)
            a ~ Normal()
            @iid b ~ Normal() size=2
            μ = a .+ (x .- offset) .* b[group]
            @batch for i in eachindex(y)
                @observe y[i] ~ Normal(μ[i])
            end
        end
        check_model(shifted([1, 2, 3, 5, 6, 8], [2, 1, 2, 1, 2, 1], collect(1:6), 3))

        @wren function two_features(y, group, x, z)
            @iid a ~ Normal() size=2
            @iid b ~ Normal() size=2
            μ = a[group] .+ b[1] .* x .+ b[2] .* z
            @batch for i in eachindex(y)
                @observe y[i] ~ Normal(μ[i])
            end
        end
        check_model(
            two_features(
                collect(1:6),
                [1, 2, 1, 2, 1, 1],
                [1, 2, 1, 2, 1, 1],
                [0, 0, 1, 0, 0, 1],
            ),
        )

        @wren function tuple_element(y, b, x)
            a = (b, b)
            μ = a[1] .+ x
            for i in eachindex(y)
                @observe y[i] ~ Normal(μ[i])
            end
        end
        rows = tuple_element(zeros(4), collect(1.0:4.0), zeros(4))
        @test optimize_model(rows) === rows
    end

    @testset "Crossed effects" begin
        @wren function grid(y, g, h)
            @iid a ~ Normal() size=2
            @iid b ~ Normal() size=3
            σ ~ Exponential()
            @track μ = a[g] .+ b[h]
            @batch for i in eachindex(y)
                @observe y[i] ~ Normal(μ[i], σ)
            end
        end
        g = [1, 2, 1, 2, 1, 2]
        h = [2, 3, 1, 2, 3, 1]
        y = sin.(1:12)
        model = grid(y, repeat(g, 2), repeat(h, 2))
        fast = check_model(model)
        @test tracked_quantities(simulate(fast, Xoshiro(17))) ==
              tracked_quantities(simulate(model, Xoshiro(17)))
        b = 1e14 .+ [0.0, 0.015625, 0.03125]
        shifted = grid(b[h], g, h)
        params = VarNamedTuple(a=zeros(2), b=b, σ=0.01)
        @test loglikelihood(optimize_model(shifted), params) ≈
              loglikelihood(shifted, params)
        # Matching marginal counts alone does not guarantee a balanced grid.
        unbalanced = grid(y[1:6], g, [1, 2, 1, 3, 2, 3])
        @test optimize_model(unbalanced) === unbalanced

        @wren function invalid_gather(x, g)
            z ~ Normal()
            a = exp(z)
            @track pred = a[g]
            @batch for i in eachindex(x)
                @observe x[i] ~ Normal(pred[i])
            end
        end
        invalid = invalid_gather(ones(4), ones(Int, 4))
        @test optimize_model(invalid) === invalid
    end

    @testset "Known observation scales" begin
        @wren function scaled(y, σ)
            @iid θ ~ Normal() size=length(y)
            @batch for i in eachindex(y)
                @observe y[i] ~ Normal(θ[i], σ[i])
            end
        end
        check_model(scaled([1, 3, 6], [1.0, 3.0, 2.0]))
        invalid = scaled([1, 2], [0.0, 1.0])
        @test optimize_model(invalid) === invalid

        @wren function measurements(y, g, e)
            @iid μ ~ Normal() size=3
            s ~ Exponential()
            @batch for i in eachindex(y)
                @observe y[i] ~ Normal(μ[g[i]], s * e[i])
            end
        end
        check_model(measurements([1.0, 3.0, 2.0, 0.1], [3, 1, 3, 1], [0.1, 2.0, 0.5, 1.0]))

        @wren function log_measurements(y, g, e)
            @iid μ ~ Normal() size=2
            @track η = μ[g]
            @batch for i in eachindex(y)
                @observe y[i] ~ LogNormal(η[i], e[i])
            end
        end
        check_model(
            log_measurements([1.0, 3.0, 2.0, 0.1], [2, 1, 2, 1], [0.1, 2.0, 0.5, 1.0]),
        )
    end

    @testset "Repeated GLM predictors" begin
        @wren function indicators(x, y)
            @iid b ~ Normal() size=2
            μ = b[1] .+ b[2] .* x
            @batch for i in eachindex(y)
                @observe y[i] ~ Normal(μ[i])
            end
        end
        check_model(indicators([0, 1, 0, 1], [1, 2, 1, 0]))

        @wren function votes(y, trials, x, g)
            @iid a ~ Normal() size=2
            b ~ Normal()
            @track η = a[g] .+ b .* x
            for i in eachindex(y)
                @observe y[i] ~ BinomialLogit(trials[i], η[i])
            end
        end
        x = [0.0, 0.0, 1.0, 0.0, 1.0, 0.0]
        g = [1, 2, 1, 2, 1, 1]
        model = votes([0, 1, 2, 0, 1, 3], [0, 3, 5, 1, 1, 4], x, g)
        fast = check_model(model)
        @test tracked_quantities(simulate(fast, Xoshiro(17))) ==
              tracked_quantities(simulate(model, Xoshiro(17)))
        distinct = votes(model.args.y, model.args.trials, collect(1.0:6.0), g)
        @test optimize_model(distinct) === distinct

        @wren certain(y, η) = @observe @iid y ~ BernoulliLogit(η)
        for η in (-Inf, Inf)
            m = certain(fill(η > 0, 3), η)
            @test loglikelihood(optimize_model(m), Xoshiro(1)) == 0
        end

        @wren function incidents(y, x, scale)
            b ~ Normal(0, scale)
            η = b .* x
            @batch for i in eachindex(y)
                @observe y[i] ~ PoissonLog(η[i])
            end
        end
        check_model(incidents([0, 0, 1, 0, 0, 0], x, 1.0))
        for (k, T) in ((1_000_000, Float32), (10^12, Float64))
            m = incidents(fill(k, 2), ones(T, 2), one(T))
            point = [log(T(k))]
            @test lp_and_grad(VecModel(optimize_model(m), DEFAULT_AD), point) ==
                  lp_and_grad(VecModel(m, DEFAULT_AD), point)
        end
    end

    @testset "Student-t log scales" begin
        @wren function centered(y)
            s ~ Exponential(0.02)
            ν ~ Exponential(10.0)
            h = zeros(length(y))
            h[1] ~ Normal(0.0, s)
            for i in 2:length(y)
                h[i] ~ Normal(h[i-1], s)
            end
            σ = exp.(h)
            @batch for i in eachindex(y)
                @observe y[i] ~ TDist(ν, 0.0, σ[i])
            end
            return nothing
        end
        @wren function innovations(y)
            s ~ Exponential(0.02)
            ν ~ Exponential(10.0)
            @iid z ~ Normal() size=length(y)
            σ = exp.(cumsum(s .* z))
            @batch for i in eachindex(y)
                @observe y[i] ~ TDist(ν, 0.5, σ[i])
            end
            return nothing
        end
        y = collect(-16:16) ./ 8
        check_model(centered(y))
        check_model(innovations(y))

        @wren function scales(y, h, ν)
            σ = exp.(h)
            @batch for i in eachindex(y)
                @observe y[i] ~ TDist(ν, 0.0, σ[i])
            end
        end
        for (h, ν) in ((-708.0, 4.0), (0.0, Int8(127)))
            model = scales(fill(10.0, 2), fill(h, 2), ν)
            @test loglikelihood(optimize_model(model), Xoshiro(1)) ==
                  loglikelihood(model, Xoshiro(1))
        end
    end

    @testset "Varying log scales" begin
        @wren function regression(y, X)
            @iid β ~ Normal() size=size(X, 2)
            h = X * β
            σ = exp.(h)
            @batch for i in eachindex(y)
                @observe y[i] ~ Normal(0.25, σ[i])
            end
        end
        y = collect(1:33) ./ 8
        check_model(regression(y, [ones(33) log.(y)]))

        @wren function positive(y)
            α ~ Exponential(2.0)
            @iid h ~ Normal() size=length(y)
            for i in eachindex(y)
                @observe y[i] ~ Gamma(α, exp(h[i]))
            end
            @batch for i in eachindex(y)
                @observe y[i] ~ InverseGamma(α, exp(h[i]))
                @observe y[i] ~ LogNormal(0.25, exp(h[i]))
                @observe y[i] ~ Exponential(exp(h[i]))
                @observe y[i] ~ HalfNormal(0.0, exp(h[i]))
                @observe y[i] ~ HalfCauchy(0.0, exp(h[i]))
            end
        end
        check_model(positive(y))

        # Near the mode, summing log scales separately can reverse a small
        # likelihood difference once the shape multiplies the rounding error.
        @wren function concentrated(y, h, α)
            for i in eachindex(y)
                @observe y[i] ~ Gamma(α, exp(h[i]))
            end
        end
        n, α, δ = 1024, 1e5, 3e-6
        function at_offset(t)
            m = concentrated(ones(n), fill(-log(α) + t, n), α)
            return loglikelihood(optimize_model(m), Xoshiro(1))
        end
        @test at_offset(δ) - at_offset(0.0) ≈ n * α * (δ - expm1(δ)) atol=1e-6

        @wren function symmetric(y)
            @iid z ~ Normal() size=length(y)
            σ = exp.(cumsum(z))
            @batch for i in eachindex(y)
                @observe y[i] ~ Cauchy(0.25, σ[i])
            end
            @batch for i in eachindex(y)
                @observe y[i] ~ Laplace(0.25, exp(z[i]))
                @observe y[i] ~ Logistic(0.25, exp(z[i]))
            end
        end
        check_model(symmetric(y))

        @wren function reused(y)
            @iid h ~ Normal() size=length(y)
            σ = exp.(h)
            @batch for i in eachindex(y)
                @observe y[i] ~ Normal(0.25, σ[i])
            end
            return σ
        end
        model = reused(y)
        p = VarNamedTuple(h=log.(y))
        @test return_value(optimize_model(model), p) == return_value(model, p)
        @wren function shifted_half(y)
            @iid h ~ Normal() size=length(y)
            for i in eachindex(y)
                @observe y[i] ~ HalfCauchy(0.25, exp(h[i]))
            end
        end
        half = shifted_half(y)
        # The shifted truncation constant still depends on each scale.
        # Only the standard Normal prior can use a reduction.
        fast=check_model(half; backends=(DEFAULT_AD, AutoMooncake()))
        @test length(WrenOpt.explain(fast).rewritten)==1
        small=shifted_half(y[1:31])
        @test optimize_model(small)===small
    end

    @testset "Binary regression" begin
        @wren function logistic_model(y, X)
            a ~ Normal()
            @iid β ~ Normal() size=size(X, 2)
            η = X * β .+ a
            @batch for i in eachindex(y)
                @observe y[i] ~ BernoulliLogit(η[i])
            end
        end
        X = [0.2 0.1; -0.5 0.4; 1.0 0.0]
        check_model(logistic_model([0, 1, 0], X))
        large = reshape(collect(1.0:360.0) ./ 180, 180, 2)
        check_model(logistic_model(repeat([0, 1], 90), large); backends=ALL_BACKENDS)
        @wren function logit_line(y, x, z)
            a ~ Normal()
            b ~ Normal()
            c ~ Normal()
            for i in eachindex(y)
                @observe y[i] ~ BernoulliLogit(a + b*x[i] + z[i]*c)
            end
        end
        check_model(logit_line(isodd.(1:180), large[:, 1], large[:, 2]))
        # A partial last block and zeros in both the design and the logits.
        thin = zeros(65, 32)
        for i in axes(thin, 1)
            thin[i, mod1(i, 32)] = i / 65
        end
        binary = logistic_model(zeros(Int, 65), thin)
        fast = check_model(binary)
        p = zeros(33)
        score, gradient = lp_and_grad(VecModel(fast, DEFAULT_AD), p)
        @test score ≈ lp(VecModel(binary, nothing), p)
        @test gradient ≈ last(lp_and_grad(VecModel(binary, AutoForwardDiff()), p))
        for a in (-50.0, 1000.0)
            point = VarNamedTuple(; a, β=zeros(32))
            @test loglikelihood(fast, point) ≈ -65 * WrenDists.log1pexp(a)
        end
        infinite = VarNamedTuple(a=0.0, β=fill(-Inf, 32))
        @test isnan(loglikelihood(fast, infinite))
        # A finite directional derivative can overflow in a product of 32 factors.
        thin[1, 1] = 1e300
        huge = optimize_model(logistic_model(zeros(Int, 65), thin))
        @test last(lp_and_grad(VecModel(huge, AutoForwardDiff()), p))[2] ≈ -5e299
        check_model(logistic_model([0, 1, 0, 1, 1, 0], [X; X]))
        invalid = logistic_model([0, 2, 1], X)
        @test optimize_model(invalid) === invalid

        @wren function live(y, X)
            @iid β ~ Normal() size=size(X, 2)
            η = X * β
            @batch for i in eachindex(y)
                @observe y[i] ~ BernoulliLogit(η[i])
            end
            return η
        end
        model = live([0, 1, 0], X)
        @test optimize_model(model) === model

        @wren function before_sample(X, β, y)
            η = X * β
            for i in eachindex(y)
                @observe y[i] ~ BernoulliLogit(η[i])
            end
            @iid β ~ Normal() size=1
        end
        shadowed = before_sample(ones(2, 1), zeros(1, 2), [0, 1])
        @test optimize_model(shadowed) === shadowed
    end

    @testset "Symmetric observations and comparisons" begin
        @wren function symmetric(y, m)
            b ~ Exponential()
            @observe @iid y ~ Cauchy(m, b)
            @observe @iid y ~ Logistic(m, b)
            @observe @iid y ~ TDist(4.0, m, b)
        end
        check_model(symmetric([-1.0, 5.0, 4.0, 0.0], 2.0))
        @wren function shifts(y, s)
            μ ~ Normal()
            @observe @iid y ~ Logistic(μ, s)
        end
        s=0x1p-60
        narrow=shifts(s .* repeat([1.0, 3.0, -1.0, -3.0], 8), s)
        native=VecModel(narrow, DEFAULT_AD)
        counted=VecModel(optimize_model(narrow), DEFAULT_AD)
        @test last(lp_and_grad(native, [0.0]))==last(lp_and_grad(counted, [0.0]))
        @wren function matches(y, n, g, h)
            @iid θ ~ Normal() size=2
            for i in eachindex(y)
                @observe y[i] ~ BinomialLogit(n[i], θ[g[i]]-θ[h[i]])
            end
        end
        m = matches([1, 1], [3, 5], [1, 2], [2, 1])
        fast = check_model(m)
        point = VarNamedTuple(θ=[log(3.0), 0.0])
        # Reverse the second match. The coefficients are still 3 and 5.
        @test loglikelihood(fast, point) ≈ log(15*0.75^5*0.25^3)
        point32 = VarNamedTuple(θ=Float32[0.5, -1])
        @test loglikelihood(fast, point32) === loglikelihood(m, point32)
        kernel = optimize_model(m; aggressive=true)
        for p in (point, point32)
            @test loglikelihood(kernel, p) ≈ loglikelihood(m, p) - log(15) rtol=1e-6
        end
        @wren function gaps(y, g, h)
            @iid θ ~ Normal() size=3
            @track η = θ[g] .- θ[h]
            @batch for i in eachindex(y)
                @observe y[i] ~ Normal(η[i])
            end
        end
        m = gaps([0.2, 0.3, -0.4, 0.8], [1, 2, 2, 3], [2, 1, 3, 2])
        fast = check_model(m)
        @test tracked_quantities(simulate(fast, Xoshiro(3))) ==
              tracked_quantities(simulate(m, Xoshiro(3)))
    end

    @testset "Independent observations in one batch" begin
        @wren function totals(y, k, n, e)
            a ~ Normal()
            p ~ Beta(2.0, 3.0)
            η = a .+ e
            @batch for i in eachindex(y)
                @observe y[i] ~ PoissonLog(η[i])
                @observe k[i] ~ Binomial(n[i], p)
            end
        end
        m = totals([0, 2, 1], [1, 0, 2], [1, 0, 3], log.([1.0, 2.0, 3.0]))
        fast = check_model(m)
        point = VarNamedTuple(a=0.0, p=0.5)
        @test loglikelihood(fast, point) ≈ log(6.0) - 6 + log(3/16)
        @test return_value(simulate(fast, Xoshiro(2))) === nothing
        @wren function mixed(y, z)
            @batch for i in eachindex(y)
                @observe y[i] ~ Normal(16_777_216, 1.0f0)
                @observe z[i] ~ Exponential(1.0)
            end
        end
        m = mixed(fill(16_777_217, 2), ones(2))
        @test loglikelihood(optimize_model(m), Xoshiro(2)) ≈ loglikelihood(m, Xoshiro(2))
    end

    @testset "Failure counts" begin
        @wren function dispersed(y)
            r ~ Exponential()
            p ~ Beta(2.0, 3.0)
            @observe @iid y ~ NegativeBinomial(r, p)
        end
        m = dispersed([0, 1, 2, 0, 1, 2])
        fast = check_model(m)
        for r in (1e-20, 1.0, 17.5)
            point = VarNamedTuple(; r, p=0.25)
            @test loglikelihood(fast, point) ≈ loglikelihood(m, point)
        end
        sparse = dispersed([0, 10^6, 0, 10^6])
        point = VarNamedTuple(r=2.3, p=0.25)
        @test loglikelihood(optimize_model(sparse), point) ≈ loglikelihood(sparse, point)

        @wren function varying(y, r, n)
            @iid p ~ Beta() size=length(y)
            @batch for i in eachindex(y)
                @observe y[i] ~ Binomial(n[i], p[i])
                @observe y[i] ~ NegativeBinomial(r[i], p[i])
            end
        end
        m = varying([0, 1, 3], [0.5, 1.3, 5.0], [1, 1, 4])
        check_model(m)
        check_model(m; aggressive=true)
        @wren function rare(y, n, p)
            @batch for i in eachindex(y)
                @observe y[i] ~ Binomial(n[i], p[i])
            end
        end
        model = rare([0, 0], fill(100_000_000, 2), fill(1.0f-8, 2))
        @test loglikelihood(optimize_model(model), Xoshiro(2)) ==
              loglikelihood(model, Xoshiro(2))

        @wren function failures(y, r, g)
            @iid p ~ Beta() size=3
            for i in eachindex(y)
                @observe y[i] ~ NegativeBinomial(r[i], p[g[i]])
            end
        end
        check_model(failures([0, 1, 0, 2], [0.2, 1.3, 2.0, 3.5], [3, 1, 3, 1]))
        @wren function grouped(y, g)
            @iid p ~ Beta() size=2
            for i in eachindex(y)
                @observe y[i] ~ NegativeBinomial(2.0, p[g[i]])
            end
        end
        check_model(grouped([0, 1, 2, 1], [1, 2, 1, 2]))
    end

    @testset "Poisson offsets and exposure groups" begin
        @wren function offset_counts(y, x)
            a ~ Normal()
            for i in eachindex(y)
                @observe y[i] ~ PoissonLog(a + x[i])
            end
        end
        m = offset_counts([0, 1, 2], [1000.0, 1000.5, 999.0])
        fast = optimize_model(m)
        @test fast !== m
        point = VarNamedTuple(a=-1000.0)
        @test loglikelihood(fast, point) ≈ loglikelihood(m, point)
        check_model(offset_counts([0, 0, 0], [-1.0, 0.3, 0.4]))
        @wren function by_group(y, e, g)
            @iid λ ~ Gamma(2.0, 1.0) size=3
            @iid η ~ Normal() size=3
            rate = λ[g] .* e
            @batch for i in eachindex(y)
                @observe y[i] ~ Poisson(rate[i])
            end
            for i in eachindex(y)
                @observe y[i] ~ PoissonLog(e[i] + η[g[i]])
            end
        end
        check_model(by_group([0, 2, 0, 4], [1.0, 0.5, 1.5, 2.0], [3, 1, 3, 1]))
    end

    @testset "Unequal Gaussian errors" begin
        @wren function calibrated(y, x, e)
            a ~ Normal()
            b ~ Normal()
            s ~ Exponential()
            for i in eachindex(y)
                @observe y[i] ~ Normal(a+b*x[i], s*e[i])
            end
        end
        x = collect(1.0:8.0)
        e = repeat([1.0, 2.0], 4)
        y = copy(x)
        y[end] = 10.0
        fast = check_model(calibrated(y, x, e))
        point = VarNamedTuple(a=0.0, b=1.0, s=1.0)
        expected = -4log(2π)-4log(2.0)-0.5
        @test loglikelihood(fast, point) ≈ expected
        @wren function transformed(y, X, e)
            @iid b ~ Normal() size=size(X, 2)
            a ~ Normal()
            fit = X*b
            μ = a .+ fit
            s ~ Exponential()
            @batch for i in eachindex(y)
                @observe y[i] ~ LogNormal(μ[i], e[i]*s)
            end
        end
        model = transformed(exp.(y), reshape(x, :, 1), e)
        fast = check_model(model)
        @test loglikelihood(fast, VarNamedTuple(a=0.0, b=[1.0], s=1.0)) ≈ expected-sum(y)
        vm = VecModel(fast, DEFAULT_AD; latent_source=FromPrior(Xoshiro(42)))
        @test (@inferred lp(vm, vm.sample)) ≈ first(@inferred lp_and_grad(vm, vm.sample))
        sites(m) = recorded(m, Sites(Any[]))[:Sites].entries
        @test sites(fast) == sites(model)
        bad = calibrated(y, x, zeros(8))
        @test optimize_model(bad) === bad
    end

    @testset "Lagged observations" begin
        @wren function lag_rows(y, p)
            a ~ Normal()
            @iid β ~ Normal() size=p
            s ~ Exponential()
            for t in (p+1):length(y)
                μ = a
                for k in 1:p
                    μ += β[k] * y[t-k]
                end
                @observe y[t] ~ Normal(μ, s)
            end
            return nothing
        end
        y = sin.(1:40)
        for p in (1, 3)
            check_model(lag_rows(y, p))
        end
        short = lag_rows(y[1:8], 3)
        @test optimize_model(short) === short

        @wren function innovations(y)
            a ~ Normal()
            b ~ Normal()
            x = zeros(typeof(a), length(y))
            x[1] = a
            for i in 2:length(y)
                x[i] = a + b * (y[i-1] - x[i-1])
            end
            @batch for t in eachindex(y)
                @observe y[t] ~ Normal(x[t], 1.0)
            end
            return nothing
        end
        check_model(innovations(y[1:10]))

        @wren function changing_scale(y, initial)
            μ ~ Normal()
            a ~ Exponential()
            b ~ Uniform()
            s = zeros(typeof(μ), length(y))
            s[1] = initial
            for i in 2:length(y)
                s[i] = sqrt(a + 0.1 * (y[i-1] - μ)^2 + b * s[i-1]^2)
            end
            @batch for t in eachindex(y)
                @observe y[t] ~ Normal(μ, s[t])
            end
            return nothing
        end
        m = changing_scale(y[1:10], 0.25)
        fast = check_model(m; backends=ALL_BACKENDS)
        narrow = VarNamedTuple(μ=0.1f0, a=0.2f0, b=0.3f0)
        @test loglikelihood(fast, narrow) ≈ loglikelihood(m, narrow) rtol=eps(Float32)
        # A finite standardized residual may have an infinite square before scaling.
        large = changing_scale([0.0, 1e160], 1.0)
        p = VarNamedTuple(μ=0.0, a=1e200, b=0.5)
        @test loglikelihood(optimize_model(large), p) ≈ loglikelihood(large, p)

        # Flush across two block boundaries and a final partial block.
        # At row 17 the previous observation forces a scalar fallback.
        data = zeros(38)
        data[16] = 1e6
        mixed = changing_scale(data, 0.25)
        reduced = check_model(mixed; backends=(DEFAULT_AD, AutoMooncake()))
        for a in (0x1p-42, 0x1p-30, 0x1p30, 0x1p42)
            p = VarNamedTuple(μ=0.0, a=a, b=0.0)
            @test loglikelihood(reduced, p) ≈ loglikelihood(mixed, p)
        end

        # A signed term can cancel the preceding variance exactly if the
        # square root and its rounding are eliminated.
        @wren function signed_scale(y)
            b ~ Normal()
            s = zeros(typeof(b), length(y))
            s[1] = 1.0
            for i in 2:length(y)
                s[i] = sqrt(0.75 + 0.3125 * y[i-1]^2 + b * abs2(s[i-1]))
            end
            @batch for i in eachindex(y)
                @observe y[i] ~ Normal(0.0, s[i])
            end
            return nothing
        end
        signed = signed_scale([2.0, 0.0, 0.0])
        p = VarNamedTuple(b=-0.5)
        @test loglikelihood(optimize_model(signed), p) ≈ loglikelihood(signed, p)

        @wren function returned_path(y)
            a ~ Normal()
            x = zeros(typeof(a), length(y))
            x[1] = a
            for i in 2:length(y)
                x[i] = a * x[i-1]
            end
            @batch for t in eachindex(y)
                @observe y[t] ~ Normal(x[t], 1.0)
            end
            return x
        end
        m = returned_path(y)
        @test optimize_model(m) === m
    end

    @testset "Small matrix factors" begin
        @wren function loadings(y, k)
            @iid W ~ Normal() size=(size(y, 1), k)
            @iid Z ~ Normal() size=(k, size(y, 2))
            @iid μ ~ Normal() size=size(y, 1)
            s ~ Exponential()
            fit = W * Z .+ μ
            @batch for i in eachindex(y)
                @observe y[i] ~ Normal(fit[i], s)
            end
            return y
        end
        y = reshape(sin.(1:60), 10, 6)
        check_model(loadings(y, 2))
        dense = loadings(y, 4)
        # The wider product stays on BLAS. Only the 40-entry prior on W
        # qualifies for a separate reduction.
        fast=check_model(dense)
        @test WrenCore.occurs_in_expr(only(WrenOpt.explain(fast).rewritten), :W)
        small=loadings(y[1:6, :], 4)
        @test optimize_model(small)===small

        @wren function factors(y, k, d)
            @iid X ~ Normal() size=(k, size(y, 1))
            @iid μ ~ Normal() size=size(y, 1)
            L = cholesky(Symmetric(X' * X + d * I)).L
            @observe y ~ WrenCore.iid(MvNormalScale(μ, L), size(y, 2))
        end
        check_model(factors(y, 2, 0.1))
        # A tiny diagonal or a wide factor retains the original Cholesky score.
        for (k, d) in ((2, 1e-10), (7, 0.1))
            m = factors(y, k, d)
            p = VarNamedTuple(X=ones(k, 10), μ=zeros(10))
            @test logjoint(optimize_model(m), p) == logjoint(m, p)
        end
    end

    @testset "Growing categorical weights" begin
        @wren function partition(n, α, k)
            counts = zeros(Int, n)
            labels = zeros(Int, n)
            for i in 1:n
                labels[i] ~ Categorical(vcat(counts[1:k], α) ./ (i - 1 + α))
                j = Int(labels[i])
                counts[j] += 1
                k = max(k, j)
            end
            return labels
        end
        for α in (1, 2.5)
            model = partition(8, α, 0)
            fast = optimize_model(model)
            @test fast !== model
            for seed in 1:4
                point = parameters(model, Xoshiro(seed))
                @test simulate(fast, Xoshiro(seed)) == simulate(model, Xoshiro(seed))
                @test logjoint(fast, point) == logjoint(model, point)
            end
        end
        bad = partition(3, 1, 4)
        @test_throws BoundsError simulate(optimize_model(bad), Xoshiro(1))
        @wren function self_update()
            counts = fill(2, 1)
            for i in 1:1
                counts[i] ~ Categorical(vcat(counts[1:1], 1) ./ 3)
            end
            return counts
        end
        m = self_update()
        @test optimize_model(m) === m
    end

    @testset "Fixed selection matrices" begin
        @wren function schedule(y, C)
            @iid increments ~ Normal() size=(size(y, 1), size(C, 1))
            path = cumsum(increments * C; dims=2)
            @batch for i in eachindex(y)
                @observe y[i] ~ Normal(path[i], 1.0)
            end
            return path
        end
        events = Float64[j == 3i for i in 1:6, j in 1:18]
        y = reshape(cos.(1:36), 2, :)
        m = schedule(y, events)
        fast = check_model(m)
        point = parameters(m, Xoshiro(42))
        @test return_value(simulate(m, point)) ≈ return_value(simulate(fast, point))
        for bad in (reverse(events; dims=2), 0.5 .* events, events .+ events[1:1, :])
            other = schedule(y, bad)
            @test optimize_model(other) === other
        end

        @wren function class_effects(y, C)
            @iid weights ~ Exponential(1.0) size=size(C, 1)
            μ = (weights ./ sum(weights))' * C
            @batch for i in eachindex(y)
                @observe y[i] ~ Normal(μ[i], 1.0)
            end
            return μ
        end
        groups = Float64[i == mod1(j, 20) for i in 1:20, j in 1:60]
        m = class_effects(ones(1, 60), groups)
        fast = check_model(m)
        p = parameters(m, Xoshiro(13))
        before, after = simulate(m, p), simulate(fast, p)
        @test typeof(before) === typeof(after)
        @test return_value(before) ≈ return_value(after)

        @wren function grouped(C)
            y = (group ~ group_weights(C))
            @addloglikelihood -sum(abs2, y)
            return y
        end
        @wren function projected(C)
            y = (group ~ group_effects(C))
            @addloglikelihood -sum(abs2, y)
            return y
        end
        @wren function changed(C)
            change_first!(C)
            group ~ group_weights(C)
        end
        @wren function custom(C)
            x = (group ~ custom_product(C))
            return x
        end
        # A day with no event contributes zero. Reusing the same evaluator
        # with different event dates must select the new columns.
        first_fit = grouped(events)
        fast = check_model(first_fit)
        other = grouped(reverse(events; dims=2))
        next = check_model(other)
        for (m, f) in ((first_fit, fast), (other, next))
            p = parameters(m, Xoshiro(21))
            @test return_value(simulate(f, p)) == return_value(simulate(m, p))
        end
        for m in (changed(events), grouped(0.5 .* events))
            @test optimize_model(m) === m
        end
        m = custom(groups)
        @test return_value(simulate(optimize_model(m))) == return_value(simulate(m)) == 1.0
        # Repeated columns contribute to the same entry in the gradient.
        m = projected(hcat(events, events))
        fast = check_model(m)
        # An infinite effect still multiplies the zeros in the dense product.
        p = parameters(m, Xoshiro(21))
        p[@vn(group.effects)][1, 1] = Inf
        @test isequal(return_value(simulate(fast, p)), return_value(simulate(m, p)))
        signed = copy(events)
        signed[1, 1] = -0.0
        @test return_value(simulate(optimize_model(custom(signed)))) === -0.0
    end

    @testset "Shared negative binomial shape" begin
        @wren function inline_means(y, μ, prior)
            r ~ prior
            @batch for i in eachindex(y)
                @observe y[i] ~ NegativeBinomial(r, r / (r + μ[i]))
            end
        end
        @wren function varying_means(y)
            r ~ Exponential()
            @iid μ ~ LogNormal() size=size(y)
            p = r ./ (r .+ μ)
            @batch for i in eachindex(y)
                @observe y[i] ~ NegativeBinomial(r, p[i])
            end
            return nothing
        end
        @wren function varying_probability(y)
            r ~ Exponential()
            @iid p ~ Beta() size=size(y)
            @batch for i in eachindex(y)
                @observe y[i] ~ NegativeBinomial(r, p[i])
            end
            return nothing
        end
        @wren function independent_means(expected)
            dispersion ~ HalfNormal(0.0, 1.0)
            r = inv(dispersion^2)
            p = r ./ (r .+ expected)
            cases ~ WrenCore.independent(NegativeBinomial.(r, p))
            return cases
        end
        cases = Float64[0 1 4; 3 2 0]
        prior = HalfNormal(0.0, 20.0)
        inline = inline_means(vec(cases), [0.0, 4.0, 1.0, 2.5, 5.0, 3.0], prior)
        reduced = check_model(inline)
        wide = VarNamedTuple(r=1.0e6)
        @test loglikelihood(reduced, wide) == loglikelihood(inline, wide)
        mismatched = inline_means(vec(cases), [1.0], prior)
        @test optimize_model(mismatched) === mismatched
        check_model(varying_means(cases))
        check_model(varying_probability(vec(cases)))
        model = independent_means(cases .+ 1) | (; cases)
        # Reactant cannot materialize an array of distribution objects.
        # The equivalent @batch form above covers both backends.
        fast = check_model(model; backends=(DEFAULT_AD,))
        point = VarNamedTuple(dispersion=0.25)
        @test return_value(simulate(fast, point)) == cases
        near_zero = VarNamedTuple(dispersion=1e-6)
        @test logjoint(fast, near_zero) == logjoint(model, near_zero)
        other = (; cases=cases .+ 2)
        @test logjoint(fast | other, point) ≈ logjoint(model | other, point)
        certain = optimize_model(varying_probability(zeros(Int, 128)))
        @test iszero(loglikelihood(certain, VarNamedTuple(r=10_000.0, p=ones(128))))
        invalid = varying_means([0.3, 1.0, 2.0])
        @test optimize_model(invalid) === invalid
        @test loglikelihood(
            optimize_model(varying_probability([0, 2])),
            VarNamedTuple(r=2.0, p=[1.0, 0.5]),
        ) ≈ logdensityof(NegativeBinomial(2.0, 0.5), 2)
    end

    @testset "Broadcast densities in conditioned models" begin
        @wren function panel()
            slope ~ Normal()
            rows ~ residuals(slope)
            return slope
        end
        @wren function panels()
            slope ~ Normal()
            total = abs2(batch ~ panel_sum(slope))
            return total
        end
        @wren function measured_penalty(y)
            μ ~ Normal()
            @observe y ~ ShiftedPenalty(μ, 2.0)
        end
        @wren function mutable_input(y)
            μ ~ Normal()
            change_first!(y)
            @observe y ~ ShiftedPenalty(μ, 2.0)
        end
        @wren function branched()
            μ ~ Normal()
            y ~ BranchedPenalty(μ)
        end
        y = Float64[1 4; 2 3]
        m = panel() | (; rows=(; y))
        fast = check_model(m)
        vm = VecModel(fast, nothing; latent_source=FromPrior(Xoshiro(12)))
        @test (@inferred lp(vm, vm.sample)) isa Float64
        point = parameters(m, Xoshiro(16))
        @test return_value(fast, point) == return_value(m, point)
        other = (; rows=(; y=y .+ 0.25))
        @test logjoint(fast | other, point) ≈ logjoint(m | other, point)
        @test logjoint(optimize_model(m | other), point) ≈ logjoint(m | other, point)
        nested = panels() | (; batch=(; noise=(; y)))
        prepared = check_model(nested)
        p = parameters(nested, Xoshiro(17))
        @test logjoint(WrenCore._copy_for_thread(prepared), p) ≈ logjoint(nested, p)
        @test return_value(simulate(prepared, p)) == abs2(sum(y))
        replacement = (; batch=(; noise=(; y=y .+ 0.25)))
        @test logjoint(prepared | replacement, p) ≈ logjoint(nested | replacement, p)
        @test logjoint(optimize_model(prepared | replacement), p) ≈
              logjoint(nested | replacement, p)
        shared = panels() | (; batch=(; noise=(; y)), other=y)
        @test optimize_model(shared) === shared
        direct = residuals(0.7) | (; y)
        trace = check_model(direct)
        @test return_value(simulate(trace, VarNamedTuple(σ=1.5))) == y
        check_model(measured_penalty(y))
        mutable_data = mutable_input(y)
        @test optimize_model(mutable_data) === mutable_data
        alias = residuals(0.7) | (; y, other=y)
        @test optimize_model(alias) === alias
        conditional = branched() | (; y)
        guarded = optimize_model(conditional)
        @test guarded !== conditional
        for μ in (-0.4, 0.0, 0.8)
            point = VarNamedTuple(; μ)
            @test logjoint(guarded, point) ≈ logjoint(conditional, point)
        end
    end

    @testset "Proposal-dependent branches" begin
        @wren function split_law(y)
            m ~ Normal()
            @observe y ~ Threshold(m)
        end
        @wren function split_batch(y)
            m ~ Normal()
            if m > 0
                @observe @iid y ~ Normal(m, 2.0)
            else
                @batch for i in eachindex(y)
                    @observe y[i] ~ Normal(m, 0.5)
                end
            end
            return m
        end
        @wren function split_loop(y)
            m ~ Normal()
            if m > 0
                for i in eachindex(y)
                    @observe y[i] ~ Normal(m, 2.0)
                end
            else
                @observe @iid y ~ Normal(m, 0.5)
            end
            return m
        end
        @wren function split_path(y)
            m ~ Normal()
            if m > 0
                @addloglikelihood 2.0
                @observe @iid y ~ Normal(m, 2.0)
            end
            return m
        end
        y = collect(range(0.1, 0.7; length=24))
        for model in (split_loop(y), split_batch(y), split_law(y), split_path(y))
            ref = VecModel(model, AutoForwardDiff(); latent_source=FromPrior(Xoshiro(2)))
            native = VecModel(model, DEFAULT_AD; latent_source=FromPrior(Xoshiro(2)))
            for aggressive in (false, true)
                fast = optimize_model(model; aggressive)
                @test fast !== model
                vm = VecModel(fast, DEFAULT_AD; latent_source=FromPrior(Xoshiro(2)))
                for m in (-0.8, 0.0, 0.4)
                    point = VarNamedTuple(; m)
                    @test logjoint(fast, point) ≈ logjoint(model, point)
                    @test return_value(simulate(fast, point)) ==
                          return_value(simulate(model, point))
                    # At a discontinuity ForwardDiff breaks a tie with the tangent.
                    # Compare the selected path with the original native evaluator.
                    check_gradient(vm, iszero(m) ? native : ref, [m])
                end
            end
        end
        # The two scales select one shared density on the device.
        raw = split_batch(y)
        vm = VecModel(optimize_model(raw), REACTANT_AD; latent_source=FromPrior(Xoshiro(2)))
        ref = VecModel(raw, DEFAULT_AD; latent_source=FromPrior(Xoshiro(2)))
        for m in (-0.8, 0.0, 0.4)
            check_gradient(vm, ref, [m])
        end
    end

    @testset "Regression with a separate noise scale per group" begin
        @wren function groups(y, X, g)
            @iid s ~ Exponential() size=3
            @iid b ~ Normal() size=size(X, 2)
            a ~ Normal()
            μ = a .+ X * b
            @batch for i in eachindex(y)
                @observe y[i] ~ Normal(μ[i], s[g[i]])
            end
        end
        @wren function lines(y, x, g)
            @iid s ~ Exponential() size=3
            a ~ Normal()
            b ~ Normal()
            for i in eachindex(y)
                @observe y[i] ~ LogNormal(a+b*x[i], s[g[i]])
            end
        end
        x = collect(range(-1.0, 1.0; length=60))
        y = sin.(x)
        g = [3; repeat([1, 2, 1], 19); 2; 1]
        # One group has a single reading. The design is rank deficient.
        check_model(groups(y, hcat(x, x), g); backends=ALL_BACKENDS)
        check_model(lines(exp.(y), x, g))
        large = groups(fill(1e16, 60), hcat(x, x), g)
        p = VarNamedTuple(s=ones(3), a=1e16, b=[1.0, 0.0])
        @test loglikelihood(optimize_model(large), p) == loglikelihood(large, p)

        @wren function slopes(y, x, g)
            b ~ Normal()
            @iid s ~ Exponential() size=3
            for i in eachindex(y)
                @observe y[i] ~ Normal(b*x[i], s[g[i]])
            end
        end
        m = slopes(zeros(60), ones(60), g)
        fast = optimize_model(m)
        @test fast !== m
        for b in (1.0, 1e308)
            p = VarNamedTuple(; b, s=fill(b, 3))
            @test loglikelihood(fast, p) ≈ loglikelihood(m, p)
        end
    end

    @testset "Gaussian regression" begin
        @wren function regression(y, X)
            @iid β ~ Normal() size=size(X, 2)
            a ~ Normal()
            σ ~ Exponential()
            μ = a .+ X * β
            @batch for i in eachindex(y)
                @observe y[i] ~ WrenDists.Normal(μ[i], σ)
            end
        end
        x = collect(range(-2.0, 2.0; length=30))
        check_model(regression(sin.(x), hcat(x, 2x)); backends=ALL_BACKENDS)
        check_model(regression(sin.(x), hcat((x .^ j for j in 1:9)...)))

        @wren function line(x, y)
            a ~ Normal()
            b ~ Normal()
            σ ~ Exponential()
            for i in eachindex(y)
                @observe y[i] ~ Normal(x[i] * b + a, σ)
            end
        end
        check_model(line(x, sin.(x)))

        @wren function plane(y, x, z)
            a ~ Normal()
            b ~ Normal()
            c ~ Normal()
            σ ~ Exponential()
            for i in eachindex(y)
                @observe y[i] ~ Normal(a + x[i]*b + c*z[i], σ)
            end
        end
        check_model(plane(sin.(x), x, x .^ 2))
        # A longer column is legal in a loop that only visits the response.
        longer = plane(sin.(x), x, [x; 0.0])
        values = parameters(longer, Xoshiro(8))
        @test logjoint(optimize_model(longer), values) ≈ logjoint(longer, values)

        @wren function tracked_plane(y, x, z)
            @iid b ~ Normal() size=3
            @track μ = b[2] .+ x .* b[3] .+ b[1] .* z
            @batch for i in eachindex(y)
                @observe y[i] ~ Normal(μ[i])
            end
        end
        m = tracked_plane(sin.(x), x, x .^ 2)
        fit = check_model(m)
        point = parameters(m, Xoshiro(8))
        @test tracked_quantities(simulate(fit, point)) ==
              tracked_quantities(simulate(m, point))

        # A large offset should not dominate the residual of an exact fit.
        @wren function exact_line(x, y, a, b)
            for i in eachindex(y)
                @observe y[i] ~ Normal(a + x[i] * b, 0.001)
            end
        end
        shifted_x = 1.0e12 .+ collect(1:12) ./ 4
        exact = exact_line(shifted_x, 2 .* shifted_x .- 1.0e12, -1.0e12, 2.0)
        fast = optimize_model(exact)
        @test fast !== exact
        @test loglikelihood(fast, Xoshiro(1)) ≈ loglikelihood(exact, Xoshiro(1))

        @wren function broadcast_line(x, y)
            a ~ Normal()
            b ~ Normal()
            μ = a .+ x .* b
            @batch for i in eachindex(y)
                @observe y[i] ~ Normal(μ[i])
            end
        end
        check_model(broadcast_line(collect(1:30), sin.(x)))
        # Rounding the QR factor can create a nonzero residual at an exact fit.
        single = line(fill(1.0f6, 12), fill(3.0f6, 12))
        @test optimize_model(single) === single
    end

    @testset "Absolute and scaled residuals" begin
        @wren function deviations(y)
            m ~ Normal()
            s ~ Exponential()
            @observe @iid y ~ Laplace(m, s)
            @addloglikelihood Base.:(-)(sum(abs, (y .- m) ./ s)) - sum(abs.(y .- m))
            @addloglikelihood -sum(abs2, (m .- y) ./ s)
        end
        y = [3.0, 0.0, -2.0, 0.0, 3.0]
        model = deviations(y)
        fast = check_model(model)
        for m in (-8.0, -2.0, 0.0, 3.0, 4.0)
            values = VarNamedTuple(; m, s=0.3)
            @test loglikelihood(fast, values) ≈ loglikelihood(model, values)
        end
        # Compare each backend to its own convention for the derivative at zero.
        for ad in (DEFAULT_AD, AutoForwardDiff())
            a, b = VecModel(model, ad), VecModel(fast, ad)
            @test last(lp_and_grad(a, zeros(2))) ≈ last(lp_and_grad(b, zeros(2)))
        end
        # Dividing first can keep the norm finite even when squaring the
        # unscaled deviations would lose the entire spread.
        @wren function standardized(y)
            m ~ Normal()
            s ~ Exponential()
            @track r=(y .- m) ./ s
            @addloglikelihood -sum(abs2, r)
        end
        for (y, m, s) in (
            ([1e-200, -1e-200], 0.0, 1e-200),
            (fill(floatmax(Float32), 2), -floatmax(Float32), floatmax(Float32)),
        )
            original=standardized(y)
            point=VarNamedTuple(; m, s)
            @test loglikelihood(optimize_model(original), point)==loglikelihood(
                original,
                point,
            )
        end
    end

    @testset "Squared residuals" begin
        @wren function penalty(y)
            μ ~ Normal()
            @addloglikelihood name=:penalty -sum(abs2, y .- μ) / 2
        end
        check_model(penalty([0.3 1.2; 1.7 2.5]))

        @wren function least_squares(y, X)
            @iid β ~ Normal() size=2
            a ~ Normal()
            @addloglikelihood -sum(abs2, y .- (a .+ X * β)) / 2
        end
        x = collect(1.0:12)
        check_model(least_squares(sin.(x), hcat(x, 2x)))

        @wren scaled(y, μ, s) = @addloglikelihood -sum(abs2, (y .- μ) ./ s)
        for m in (scaled([1.0, 3.0], 2.0, 0.0), scaled(fill(1.0f8, 2), 100000001, 2.0))
            @test loglikelihood(optimize_model(m), Xoshiro(1)) ==
                  loglikelihood(m, Xoshiro(1))
        end

        @wren squares(y, μ) = @addloglikelihood -(sum((μ .- y) .^ 2) + sum(abs2.(y .- μ)))
        data = Float32[1, 4, 8]
        model = squares(data, 3.0f0)
        fast = optimize_model(model)
        @test fast !== model
        @test loglikelihood(fast, Xoshiro(1)) ≈ -60
        for μ in (reverse(data), fill(3.0f0))
            vector = squares(data, μ)
            @test optimize_model(vector) === vector
        end

        @wren function bounds(y)
            s = sum(abs2, y .- 0.0)
            @addloglikelihood -Int(sum(abs2, y .- 0.0))
            @observe s ~ Uniform(0, 2)
        end
        model = bounds([-1.0, 1.0])
        @test loglikelihood(optimize_model(model), Xoshiro(1)) == -2 - log(2)
    end

    @testset "Transforms of repeated inputs" begin
        @wren function kernel(distances)
            s ~ Exponential()
            K = exp.(-0.5 .* distances ./ s^2)
            @addloglikelihood -sum(K) - sum(tanh.(distances .+ s))
            return K
        end
        x = 1:8
        model = kernel((x .- x') .^ 2)
        fast = check_model(model)
        values = VarNamedTuple(s=1.5)
        @test return_value(simulate(fast, values)) == return_value(simulate(model, values))

        # A long prefix of different values can still be exactly half
        # of the data. Keep the repeated map and restore every position.
        levels=collect(range(0.0, 1.0; length=2048))
        table=kernel(reshape([levels; reverse(levels)], 64, 64))
        cached=optimize_model(table)
        @test cached !== table
        @test logjoint(cached, values) ≈ logjoint(table, values)
        @test return_value(simulate(cached, values))==return_value(simulate(table, values))

        @wren function decay(times)
            rate ~ LogNormal()
            @addloglikelihood -sum(exp.(-rate .* times))
        end
        check_model(decay([0.0, 0.5, 0.5, 1.5, 0.5, 0.0]))

        @wren function covariance(d)
            a ~ Normal()
            s ~ Exponential()
            K = a^2 .* exp.(-0.5 .* d ./ s^2)
            @addloglikelihood -sum(K)
            return K
        end
        for n in (5, 18)
            t = collect(1:n)
            m = covariance((t .- t') .^ 2)
            result = check_model(m)
            @test typeof(return_value(result, Xoshiro(2))) === typeof(m.args.d .* 1.0)
        end

        @wren function mixed_inputs(x, y)
            s ~ Normal()
            @addloglikelihood -sum(exp.(x .+ y .+ s))
        end
        mixed = mixed_inputs(zeros(4), collect(1:4))
        @test optimize_model(mixed) === mixed
        x1=[1, 0, 1, 1, 0, 1]
        x2=[0.0, 0.0, 1.0, 0.0, 0.0, 1.0]
        check_model(mixed_inputs(x1, x2))
        @wren function residuals(x, y)
            s ~ Normal()
            @track r=tanh.(s .* x .- y)
            @addloglikelihood -sum(abs2, r)
            return nothing
        end
        penalties=residuals(x1, x2)
        reduced=check_model(penalties; backends=ALL_BACKENDS)
        # Both the tracked array and its sole score must change together.
        @test length(WrenOpt.explain(reduced).rewritten)==2
        @test tracked_quantities(simulate(reduced, values))==tracked_quantities(
            simulate(penalties, values),
        )
        # A multiplicity of three would overflow each of two opposite slopes.
        extreme=residuals(repeat([1e308, -1e308], 3), ones(6))
        a, b=VecModel(extreme, AutoForwardDiff()),
        VecModel(optimize_model(extreme), AutoForwardDiff())
        @test last(lp_and_grad(a, [0.0]))==last(lp_and_grad(b, [0.0]))

        @wren function additional_reader(x)
            s ~ Normal()
            @track r=exp.(s .* x)
            @addloglikelihood -sum(abs, r)
            return r
        end
        returned=additional_reader(x2)
        @test return_value(simulate(optimize_model(returned), values))==return_value(
            simulate(returned, values),
        )
        outer=mixed_inputs(x1, reshape(x2, 1, :))
        @test optimize_model(outer)===outer

        @wren function observed_grid(x, y)
            s ~ Normal()
            K=exp.(s .* x .- y)
            @addloglikelihood -sum(K)
            return K
        end
        grid=observed_grid(reshape(x1, 2, :), reshape(x2, 2, :))
        compressed=check_model(grid)
        @test return_value(simulate(compressed, values))==return_value(
            simulate(grid, values),
        )

        @wren function implicit(x)
            m ~ Normal()
            exp.(x .+ m)
        end
        model = implicit([0.0, 1.0, 1.0, 0.0])
        @test simulate(optimize_model(model), Xoshiro(3)) == simulate(model, Xoshiro(3))

        @wren function batched(x)
            @batch for i in eachindex(x)
                θ ~ Normal()
            end
            @addloglikelihood -sum(tanh.(x .+ θ))
        end
        model = batched(zeros(4))
        @test optimize_model(model) === model
    end

    @testset "Nested likelihood sums" begin
        @wren function deviations(y)
            a ~ Normal()
            d = abs.(y .- a)
            @addloglikelihood -sum(abs, abs2.(abs.(d)))
        end
        y = [0.0, -0.5, 0.25, 1.0]
        m = deviations(y)
        fast = check_model(m)
        point = VarNamedTuple(a=0.25)
        @test loglikelihood(fast, point) ≈ -sum(abs2, y .- 0.25)

        @wren function squares(y)
            a ~ Normal()
            @addloglikelihood -sum(abs.((y .+ a) .^ 2))
        end
        m = squares(y)
        fast = optimize_model(m; aggressive=true)
        @test fast !== m
        @test loglikelihood(fast, point) ≈ -sum(abs2, y .+ 0.25)

        @wren function fourth(y)
            a ~ Normal()
            @addloglikelihood -sum(abs2, abs2.(y .- a))
        end
        m = fourth(y)
        @test loglikelihood(optimize_model(m; aggressive=true), point) ≈
              -sum((y .- 0.25) .^ 4)

        @wren function translated(x)
            a ~ Normal()
            b ~ Normal()
            @addloglikelihood -sum(exp.(a .- (x .+ b))) - sum(exp.(a .- (b .- x)))
        end
        m = translated(y)
        fast = check_model(m; aggressive=true)
        point = VarNamedTuple(a=0.4, b=-0.3)
        other = translated([0.3, 1.0, 3.5])
        @test loglikelihood(optimize_model(other; aggressive=true), point) ≈
              loglikelihood(other, point)
        @test loglikelihood(fast, point) ≈ loglikelihood(m, point)

        @wren function affine(x)
            a ~ Normal()
            b ~ Normal()
            c ~ Normal()
            y = a .- (x .* b .+ c)
            @addloglikelihood -sum(abs2, abs.(y ./ 2.0)) + sum(b .* (a .- (x .+ c)))
        end
        m = affine(y)
        fast = check_model(m; aggressive=true)
        for b in (-1.5, 0.0, 0.8)
            point = VarNamedTuple(a=0.25, b=b, c=-0.5)
            @test loglikelihood(fast, point) ≈ loglikelihood(m, point)
        end
        @wren function inverse(x)
            a ~ Normal()
            @addloglikelihood -sum(abs2, a ./ (x .+ 1.0))
        end
        m = inverse(y)
        @test optimize_model(m; aggressive=true) === m
        @wren function weights(x, k)
            a ~ Normal()
            @addloglikelihood -sum(abs2, (x .- a) .* k)
        end
        m = weights([-1.0, 1.0], Inf)
        @test loglikelihood(optimize_model(m; aggressive=true), VarNamedTuple(a=0.0)) ==
              -Inf
    end

    @testset "Single-use likelihood calculations" begin
        @wren function nested_maps(x)
            t ~ Normal()
            @addloglikelihood -sum(exp.(abs.(log.(x)) .- t))
        end
        check_model(nested_maps([0.5, 1.0, 3.0]))

        @wren function chain(y, X)
            @iid b ~ Normal() size=size(X, 2)
            a ~ Normal()
            fit = X*b
            pred = a .+ fit
            residual = y .- pred
            ss = sum(abs2, residual)
            @addloglikelihood -ss/2
        end
        x = collect(1.0:12.0) ./ 13
        X = hcat(sin.(x), x)
        check_model(chain(x, X))
        @wren function waiting(x)
            a ~ Normal()
            t ~ Exponential()
            logs = x .- a
            z = exp.(logs)
            r = sum(z)
            @addloglikelihood -r-sum(exp.(a .- x))-sum(x ./ t)
        end
        check_model(waiting(x))
        shifted = waiting([1000.0, 1001.0])
        p = VarNamedTuple(a=1000.0, t=1.0)
        @test loglikelihood(optimize_model(shifted), p) ≈ loglikelihood(shifted, p)
        @wren function unused_maximum(y, X)
            @iid b ~ Normal() size=size(X, 2)
            z = X*b
            w = exp.(z)
            h = w .^ 2
            v = h ./ y
            u = maximum(v)
            @addloglikelihood -sum(b)
        end
        m = unused_maximum(x, X)
        @test optimize_model(m) !== m
        bad = unused_maximum(x[1:10], X)
        @test_throws DimensionMismatch loglikelihood(optimize_model(bad), Xoshiro(7))
        empty = unused_maximum(Float64[], zeros(0, 2))
        @test_throws ArgumentError loglikelihood(optimize_model(empty), Xoshiro(7))
    end

    @testset "Redundant computations" begin
        @wren function repeated_sum(y)
            m ~ Normal()
            a = sum(exp.(y .- m))
            b = sum(exp.(y .- m))
            @addloglikelihood -(a + b)
            @track total = b
            return a
        end
        data = [1.0, 3.0, -2.0]
        model = repeated_sum(data)
        fast = check_model(model)
        @test simulate(fast, Xoshiro(2)) == simulate(model, Xoshiro(2))

        @wren function ignored(y)
            _ = sum(exp.(y))
            s = sum(exp.(y))
            @addloglikelihood -s
        end
        @test loglikelihood(optimize_model(ignored(data)), Xoshiro(1)) == -sum(exp.(data))

        @wren function unused(y)
            a = exp.(y)
            b = abs2.(a)
            x = exp.(y)
            z = exp.(y)
            @track saved = x
            @addloglikelihood -sum(z)
            result = (x, z)
        end
        model = unused(data)
        fast = optimize_model(model)
        @test fast !== model
        result = simulate(fast, Xoshiro(1))
        @test result == simulate(model, Xoshiro(1))
        x, z = return_value(result)
        @test x !== z

        @wren function changed(y)
            v = y
            a = sum(exp.(v))
            v = -y
            b = sum(exp.(v))
            @addloglikelihood -(a + b)
        end
        model = changed(data)
        @test optimize_model(model) === model

        @wren function discarded(X, β)
            μ = X * β
            ss = sum(abs2, μ)
            @addloglikelihood -sum(β)
        end
        model = discarded(ones(4, 3), data)
        @test optimize_model(model) !== model
        @test loglikelihood(optimize_model(model), Xoshiro(1)) == -sum(data)
        bad = discarded(ones(3, 4), data)
        @test_throws DimensionMismatch simulate(optimize_model(bad), Xoshiro(1))

        @wren function guarded(y)
            a = log.(y)
            b = exp.(y)
            result = abs2.(y)
        end
        @test_throws DomainError simulate(optimize_model(guarded(data)), Xoshiro(1))
        @test return_value(simulate(optimize_model(guarded(abs.(data))), Xoshiro(1))) ==
              abs2.(data)
    end

    @testset "Site names, types and scalar precision" begin
        @wren function named(y)
            for i in 1:length(y)
                @observe y[i] ~ Normal(0.5f0, 0.75f0) name=:measurement
            end
        end
        model = named(Float32[0.3, 0.7, 0.5])
        fast = optimize_model(model)
        @test fast !== model
        likelihood(m, extra...) = recorded(m, LogLikelihoodAccumulator{Float32}(), extra...)
        @test loglikelihood(likelihood(fast)) isa Float32
        @test loglikelihood(likelihood(fast)) ≈ loglikelihood(likelihood(model))
        before = likelihood(model, Sites(Any[]))[:Sites].entries
        after = likelihood(fast, Sites(Any[]))[:Sites].entries
        @test length(before) == 3
        @test before == after

        @wren function mixed_scales(y, μ, σ)
            @batch for i in eachindex(y)
                @observe y[i] ~ Normal(μ[i], σ[i])
            end
        end
        scales = mixed_scales(Float32[1, 2], zeros(Float32, 2), [1, 2])
        result = loglikelihood(likelihood(optimize_model(scales)))
        @test result isa typeof(loglikelihood(likelihood(scales)))
        @test result ≈ loglikelihood(likelihood(scales))

        # A Float64 response does not widen a Float32 predictor until after
        # the small increments have rounded away.
        @wren function small_steps(a, b, x, y)
            μ = a .+ b .* x
            @batch for i in eachindex(y)
                @observe y[i] ~ Normal(μ[i], 0.01f0)
            end
        end
        @wren function grouped_steps(a, b, x, y, g, σ)
            μ = a[g] .+ b .* x
            @batch for i in eachindex(y)
                @observe y[i] ~ Normal(μ[i], σ)
            end
        end
        for m in (
            small_steps(1.0f6, 0.01f0, repeat([1, 2], 4), fill(1e6, 8)),
            grouped_steps(Float32[1e6], 0.01f0, [1, 2], fill(1e6, 2), [1, 1], 0.01f0),
            grouped_steps(Float32[0], 1.0f0, [1, 2], [1, 2], [1, 1], 2),
        )
            @test loglikelihood(likelihood(optimize_model(m))) ===
                  loglikelihood(likelihood(m))
        end
    end

    @testset "Independent model statements" begin
        @wren function switched(X, y, prior_only)
            @iid b ~ Normal() size=size(X, 2)
            a ~ Normal()
            if !prior_only
                f = a .+ X * b
                @batch for i in eachindex(y)
                    @observe y[i] ~ Normal(f[i], 2.0)
                end
            end
            return a
        end
        X = reshape(collect(1.0:24.0), 12, 2)
        check_model(switched(X, sin.(X[:, 1]), false))
        m = switched(X, zeros(3), true)
        @test optimize_model(m) === m

        @wren function annotated(y, label)
            m ~ Normal()
            @observe @iid y ~ Normal(m)
            return (label, to_celsius(m))
        end
        for label in (:first, "first")
            model = annotated([1.0, 3.0, 4.0], label)
            fast = check_model(model)
            @test return_value(simulate(fast, Xoshiro(1))) ===
                  return_value(simulate(model, Xoshiro(1)))
        end
        @wren function separate(y, z)
            m ~ Normal()
            alias = y
            change_first!(alias)
            @observe @iid y ~ Normal(m)
            @observe @iid z ~ Normal(m)
        end
        m = separate(ones(4), zeros(3))
        fast = optimize_model(m)
        @test fast !== m
        report = WrenOpt.explain(m)
        @test WrenCore.occurs_in_expr(only(report.rewritten), :z)
        @test :(change_first!(alias)) in report.blocked
        @test WrenOpt.explain(fast) == report
        @test m.args.y == fast.args.y == ones(4)
        point = VarNamedTuple(m=0.1)
        @test loglikelihood(fast, point) ≈ loglikelihood(m, point)
        @test_throws ArgumentError marginalize(m, :m)
        data = ones(4)
        shared = m | (; y=data, z=data)
        @test optimize_model(shared) === shared
        apart = m | (; y=data, z=copy(data))
        fast = optimize_model(apart)
        @test fast !== apart
        @test loglikelihood(fast, point) ≈ loglikelihood(apart, point)
        @wren function ambiguous(y)
            var"~" = y
            change_first!(var"~")
            @observe @iid y ~ Normal()
        end
        m = ambiguous(ones(4))
        @test optimize_model(m) === m

        @wren function conversions_and_loop(f, y)
            μ ~ Normal()
            @batch for i in eachindex(f)
                @observe f[i] ~ Normal(to_celsius(μ))
            end
            for i in eachindex(y)
                @observe y[i] ~ Normal(μ)
            end
        end
        check_model(conversions_and_loop([0.0, 1.0], [1.0, 2.0, 3.0]))
    end

    @testset "Fresh data for repeated model definitions" begin
        @wren function readings(y)
            m ~ Normal()
            @observe @iid y ~ Normal(m)
        end
        first_model = readings([1.0, 3.0])
        second_model = readings([7.0, 2.0, 1.0])
        p = VarNamedTuple(m=0.25)
        fits = map((first_model, second_model)) do m
            Threads.@spawn optimize_model(m)
        end
        a, b = fetch.(fits)
        @test typeof(a) === typeof(b)
        @test logjoint(a, p) ≈ logjoint(first_model, p)
        @test logjoint(b, p) ≈ logjoint(second_model, p)
        posterior_only = optimize_model(b; aggressive=true)
        @test typeof(optimize_model(first_model)) === typeof(a)
        @test typeof(optimize_model(posterior_only)) === typeof(b)
        @test typeof(optimize_model(a; aggressive=true)) === typeof(posterior_only)
        second_model.args.y[2] = 9.0
        c = optimize_model(second_model)
        @test logjoint(c, p) ≈ logjoint(second_model, p)
        @test logjoint(b, p) != logjoint(c, p)
        @test return_value(simulate(b, p)) == [7.0, 2.0, 1.0]
        @test return_value(simulate(c, p)) == [7.0, 9.0, 1.0]

        # Folding a prior scale creates a new @iid expression. The same
        # expression can share compiled code across different group sizes.
        @wren effects(counts, variance) =
            @iid x ~ Normal(0.0, sqrt(variance)) size=sum(counts)
        small = optimize_model(effects([2], 4.0))
        large = optimize_model(effects([2, 1], 4.0))
        @test typeof(small) === typeof(large)
        @test simulate(large, Xoshiro(42)) == simulate(effects([2, 1], 4.0), Xoshiro(42))
        changed = optimize_model(effects([2], 9.0))
        @test typeof(changed) === typeof(small)
        point = VarNamedTuple(x=[0.1, 0.3])
        @test logjoint(changed, point) ≈ logjoint(effects([2], 9.0), point)
        @test logjoint(small, point) ≈ logjoint(effects([2], 4.0), point)

        # A scalar and a singleton batch retain their observation sites.
        # Changing a folded scale should only change the evaluator inputs.
        @wren function measurements(y, z, offsets)
            m ~ Normal()
            @observe y ~ Normal(m, sqrt(sum(abs2, offsets)))
            @observe @iid z ~ Normal(m, sqrt(2.0))
        end
        x = measurements(1.0, [0.25], [0.3, 0.4])
        y = measurements(2.0, [0.5], [1.0, 2.0, 3.0])
        first_fit = optimize_model(x)
        next_fit = check_model(y)
        @test typeof(first_fit) === typeof(next_fit)
        @test logjoint(first_fit, p) ≈ logjoint(x, p)
        @test logjoint(next_fit, p) ≈ logjoint(y, p)

        # Both the scale guard and the likelihood need the current inputs.
        @wren function positive(y, k)
            @iid h ~ Normal() size=length(y)
            for i in eachindex(y)
                @observe y[i] ~ Gamma(sqrt(k), exp(h[i]))
            end
        end
        short = optimize_model(positive([1.0, 0.5], 4.0))
        long = check_model(positive([1.0, 2.0, 3.0], 9.0))
        @test typeof(short) === typeof(long)
    end

    @testset "Independent summaries" begin
        @wren function measurements(x, y, z)
            m ~ Normal()
            @observe @iid x ~ Normal(m)
            for i in eachindex(y)
                @observe y[i] ~ LogNormal(m)
            end
            @observe @iid z ~ Exponential(exp(m))
        end
        data = repeat([1.0, 2.0], 10_000)
        model = measurements(data, data .+ 0.1, data .+ 0.2)
        parallel = optimize_model(model)
        serial = optimize_model(model; threaded=false)
        p = VarNamedTuple(m=0.25)
        @test logjoint(serial, p) ≈ logjoint(model, p)
        @test logjoint(parallel, p) === logjoint(serial, p)
        @test return_value(simulate(parallel, p)) == model.args.z
    end

    @testset "Unsupported expressions retain their semantics" begin
        @wren function mutable_input(y)
            y[1] = 3.0
            @observe @iid y ~ Normal()
        end
        @wren mismatched(y) = @observe y ~ iid(Normal(), 3)
        @wren unsupported(y) = @observe @iid y ~ LogNormal()
        @wren function partial(y)
            for i in 2:length(y)
                @observe y[i] ~ Normal()
            end
        end
        @wren function dependent(y)
            for i in eachindex(y)
                @observe y[i] ~ Normal(y[max(i - 1, 1)])
            end
        end
        @wren shadowed(y, Normal) = @observe @iid y ~ Normal()
        for model in (
            mutable_input(ones(2)),
            unsupported([-1.0, 1.0]),
            partial(ones(3)),
            dependent(ones(3)),
            shadowed(ones(3), WrenDists.LogNormal),
        )
            @test optimize_model(model) === model
        end
        @test_throws DimensionMismatch loglikelihood(
            optimize_model(mismatched(ones(2))),
            Xoshiro(1),
        )
    end
end

include("submodels.jl")

end # module WrenOptTests

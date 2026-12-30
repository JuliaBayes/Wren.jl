# Use the same functions as the WrenDists logistic likelihood.
const logit = parentmodule(WrenDists.log1pexp).logit
const logaddexp = parentmodule(WrenDists.log1pexp).logaddexp
const log1pexp = WrenDists.log1pexp

@testset "Zero counts with uncertain membership" begin
    @wren function zeros_only(n, rows)
        w~Uniform()
        @iid logits~Normal() size=3
        @addloglikelihood sum(logaddexp.(log(w) .- n .* log1pexp.(logits[rows]), log1p(-w)))
    end
    rows=repeat([2, 1, 2, 3, 1], 7)
    model=zeros_only(5, rows)
    fast=check_model(model; backends=ALL_BACKENDS)
    for w in (0.0, 0.3, prevfloat(1.0), 1.0)
        values=VarNamedTuple(; w, logits=[-1000.0, 0.0, 1000.0])
        @test loglikelihood(fast, values) ≈ loglikelihood(model, values)
    end
    # Each zero has probability close enough to one to round to one.
    values=VarNamedTuple(w=0.6, logits=fill(-60.0, 3))
    expected=length(rows)*log1p(0.6*expm1(-5log1p(exp(-60.0))))
    @test loglikelihood(fast, values) ≈ expected

    @wren function all_zeros()
        w~Uniform()
        @iid logits~Normal() size=4
        @addloglikelihood sum(logaddexp.(log(w) .- log1pexp.(logits), log1p(-w)))
    end
    check_model(all_zeros(); backends=(DEFAULT_AD,))

    @wren function shifted_zeros()
        w~Uniform()
        @iid logits~Normal() size=4
        @addloglikelihood sum(logaddexp.(log(w) .- log1pexp.(logits), log1p(-w/2)))
    end
    other=shifted_zeros()
    values=VarNamedTuple(w=0.3, logits=zeros(4))
    @test loglikelihood(optimize_model(other), values) ≈ loglikelihood(other, values)
end

@testset "Binomial observations with a population probability" begin
    @wren function panel(y, n, cap=1.5)
        p ~ Uniform()
        s ~ Uniform(0.0, cap)
        @iid z ~ Normal() size=length(y)
        η = logit(p) .+ s .* z
        @batch for j in eachindex(y)
            @observe y[j] ~ BinomialLogit(n, η[j])
        end
    end
    # The probability of one success is 1/2 for every scale by symmetry.
    # Integrating the probability and standard Normal gives P(p>1/2|y).
    m = panel([1], 1)
    draws = posterior_draws(Xoshiro(2), m, 4000)
    @test keys(NamedTuple(first(draws))) == (:p, :s, :z)
    @test abs(mean(d -> d[@vn(s)], draws)-0.75) < 0.04
    @test abs(mean(d -> d[@vn(p)]>0.5, draws)-0.73180) < 0.04
    @test all(d -> isfinite(logjoint(m, d)), draws)
    @test_throws ArgumentError posterior_draws(Xoshiro(2), panel([3], 2), 1)

    @wren function members(y, n, seen, missing_rows, cap, M=2)
        @iid z ~ Normal() size=M
        s ~ Uniform(0.0, cap)
        q ~ Uniform()
        w ~ Uniform()
        @track odds = logit(q) .+ s .* z
        x = odds[seen]
        @batch for i in eachindex(y)
            @observe y[i] ~ BinomialLogit(n, x[i])
        end
        @addloglikelihood length(seen)*log(w) + sum(
            logaddexp.(log(w) .- n .* log1pexp.(odds[missing_rows]), log1p(-w)),
        )
    end
    # One known member succeeded, the other row is a zero of unknown
    # membership. Write h=E_z[logistic(logit(q)+s*z)]. Integrating w
    # leaves h/2-h²/3. Quadrature over q, s and z gives these means.
    m = members([1], 1, [2], [1], 1.5)
    draws = posterior_draws(Xoshiro(23), m, 5000)
    @test keys(NamedTuple(first(draws))) == (:z, :s, :q, :w)
    @test abs(mean(d -> d[@vn(w)], draws)-0.60338) < 0.03
    @test abs(mean(d -> d[@vn(q)], draws)-0.59173) < 0.03
    @test abs(mean(d -> d[@vn(z)][1], draws)+0.13337) < 0.08
    @test abs(mean(d -> d[@vn(z)][2], draws)-0.26674) < 0.08
    @test all(d -> isfinite(logjoint(m, d)), draws)
    wide = members([1], 1, [2], [1], 5.0)
    @test all(d -> isfinite(logjoint(wide, d)), posterior_draws(Xoshiro(2), wide, 4))
    # Given q and s, let h denote the mean detection probability. The
    # likelihood is w*h*(1-w*h)^4. Quadrature over q, w, s and a standard
    # Normal gives the same mean for all four unclassified individuals.
    ids=[5, 1, 2, 4]
    several=members([1], 1, [3], ids, 5.0, 5)
    draws=posterior_draws(Xoshiro(65), several, 5000)
    @test draws[1:4]==posterior_draws(Xoshiro(65), several, 4)
    @test abs(mean(d->d[@vn(q)], draws)-0.47722)<0.03
    @test abs(mean(d->d[@vn(w)], draws)-0.49777)<0.03
    @test abs(mean(d->d[@vn(s)], draws)-2.58170)<0.13
    @test abs(mean(d->d[@vn(z)][3], draws)-0.61371)<0.08
    for i in ids
        @test abs(mean(d->d[@vn(z)][i], draws)+0.18697)<0.08
    end

    # Skip unused count classes, including a gap across the midpoint.
    sparse=panel([0, 5, 11, 16], 16)
    draws=posterior_draws(Xoshiro(45), sparse, 2500)
    @test abs(mean(d->d[@vn(p)], draws)-0.5)<0.04
    @test abs(mean(d->d[@vn(s)], draws)-1.31705)<0.04
    @test abs(mean(d->d[@vn(z)][1], draws)+1.92446)<0.08
    @test all(d->isfinite(logjoint(sparse, d)), draws)
    # A rare count can make the tangent tails at 4.5 too loose.
    for cap in (1.5, 5.0)
        rare=panel([fill(16, 9); fill(3, 76)], 16, cap)
        @test all(d->isfinite(logjoint(rare, d)), posterior_draws(Xoshiro(2), rare, 32))
    end
    for wrong in ([2], Int[], [3])
        m = members([1], 1, [2], wrong, 1.5)
        @test_throws ArgumentError posterior_draws(Xoshiro(4), m, 1)
    end
    for cap in (5e-322, 8.0)
        @test_throws ArgumentError posterior_draws(
            Xoshiro(4),
            members([1], 1, [2], [1], cap),
            1,
        )
    end

    @wren function penalty(y)
        p ~ Uniform()
        s ~ Uniform(0.0, 1.5)
        @iid z ~ Normal() size=length(y)
        x = logit(p) .+ s .* z
        @batch for i in eachindex(y)
            @observe y[i] ~ BinomialLogit(2, x[i])
        end
        @addloglikelihood -s
    end
    @test_throws ArgumentError posterior_draws(Xoshiro(4), penalty([1]), 1)

    @wren function wrong_weight(y, n, seen, unseen)
        p ~ Uniform()
        s ~ Uniform()
        w ~ Uniform()
        @iid e ~ Normal() size=2
        a = logit(p) .+ s .* e
        x = a[seen]
        @batch for i in eachindex(y)
            @observe y[i] ~ BinomialLogit(n, x[i])
        end
        @addloglikelihood length(seen)*log(w) +
                          sum(logaddexp.(log(p) .- n .* log1pexp.(a[unseen]), log1p(-w)))
    end
    @test_throws ArgumentError posterior_draws(
        Xoshiro(5),
        wrong_weight([1], 1, [2], [1]),
        1,
    )
end

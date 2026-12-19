# Each update returns a normalized conditional law and the log integral of
# this likelihood against the prior. The integral can depend on other sites.
function update(d::WD.Beta, s)
    post = WD.Beta(d.α + s.yes, d.β + s.no)
    value =
        s.coefficient + WD._logbeta(post.α, post.β) - WD._logbeta(float(d.α), float(d.β))
    return post, value
end

function update(d::WD.Dirichlet, s)
    post = WD.Dirichlet(d.α .+ s.totals)
    value = s.coefficient + WD.logmvbeta(post, Float64) - WD.logmvbeta(d, Float64)
    return post, value
end

# WrenDists parameterizes Gamma by scale. Accumulate in rate coordinates
# for Gamma, or equivalently on the reciprocal for InverseGamma.
function update(d::Union{WD.Gamma,WD.InverseGamma}, s)
    a = float(d.α)
    b = d isa WD.Gamma ? inv(d.θ) : d.θ
    shape, rate = a + s.shape, b + s.rate
    post = d isa WD.Gamma ? WD.Gamma(shape, inv(rate)) : WD.InverseGamma(shape, rate)
    value =
        s.constant + WD.loggamma(shape) - WD.loggamma(a) + a * log(b) - shape * log(rate)
    return post, value
end

function update(d::WD.Normal, s)
    r = hypot(d.σ, s.width)
    shift = (s.origin - d.μ) + s.offset
    # Compute the mean relative to the more precise of the two locations.
    μ = WD.select(
        d.σ <= s.width,
        () -> d.μ + (d.σ / r)^2 * shift,
        () -> s.origin + (s.offset - (s.width / r)^2 * shift),
    )
    σ = min(d.σ, s.width) * (max(d.σ, s.width) / r)
    value = s.peak + log(s.width) - log(r) - abs2(shift / r) / 2
    return WD.Normal(μ, σ), value
end

function normal_observations(s, σ)
    peak = -s.n * (log(σ) + WD.log2π / 2) - abs2(s.residual / σ) / 2 - s.jac
    return (; s.origin, s.offset, width=σ / sqrt(s.n), peak)
end

function normal_observations(y, σ, logscale)
    if logscale
        all(>(0), y) || return nothing
        y = log.(Float64.(y))
    end
    s = weighted_normal(y, σ)
    s === nothing && return nothing
    return logscale ? merge(s, (; peak=s.peak-sum(y))) : s
end

# The observation is a*z+b plus independent Normal noise. This includes
# centered effects (a=1, b=0) and standardized effects (z ~ Normal()).
function normal_evidence(d::WD.Normal, y, σ, a, b)
    μ, τ = a * float(d.μ) + b, a * float(d.σ)
    term(yi, si) = logdensityof(WD.Normal(μ, hypot(τ, si)), yi)
    WD.within_compile() && return sum(term.(y, σ))
    return sum(i -> term(y[i], σ[i]), eachindex(y))
end

function normal_step(d::WD.Normal, y, σ, a, b)
    t = a * float(d.σ)
    r = hypot(t, σ)
    centered = float(y) - b
    δ = centered - a * float(d.μ)
    μ = WD.select(
        abs(t) <= σ,
        () -> d.μ + d.σ * (t / r) * (δ / r),
        () -> (centered - (σ / r)^2 * δ) / a,
    )
    return WD.Normal(μ, d.σ * (σ / r))
end

function normal_conditional(d::WD.Normal, y, σ, a, b)
    laws = broadcast((yi, si) -> normal_step(d, yi, si, a, b), y, σ)
    return WrenCore.independent(laws)
end

function trial_observations(D, y, n)
    if D === WD.NegativeBinomial
        n isa Real || return nothing
        s = summarize(D, y, n)
        s === nothing && return nothing
        return (; yes=s.n * Float64(n), no=s.total, coefficient=-s.correction)
    end
    n isa Vector && return varying_trials(y, n)
    return summarize(D, y, n)
end

function category_observations(D, y, n, k)
    if D === WD.Categorical
        totals = zeros(k)
        for i in y
            isinteger(i) && 1 <= i <= k || return nothing
            totals[Int(i)] += 1
        end
        return (; totals, coefficient=0.0)
    end
    size(y, 1) == k || return nothing
    return summarize(WD.Multinomial, reshape(y, k, :), n)
end

function count_observations(y, e)
    if e === nothing
        all(k -> isinteger(k) && k >= 0, y) || return nothing
        constant = -sum(k -> WD.loggamma(Float64(k) + 1), y)
        return (; shape=sum(Float64, y), rate=length(y), constant)
    end
    s = poisson_exposure(y, e)
    s === nothing && return nothing
    constant = s.peak - s.total * log(s.center) + s.exposure * s.center
    return (; shape=s.total, rate=s.exposure, constant)
end

function scale_observations(D, y, shape)
    if D === WD.Exponential || (D === WD.Gamma && shape == 1)
        s = summarize(WD.Exponential, y)
        s === nothing && return nothing
        return (; shape=s.n, rate=s.total, constant=0.0)
    end
    shape isa Real && shape > 0 && isfinite(shape) || return nothing
    a = Float64(shape)
    s = summarize(D, y)
    s === nothing && return nothing
    power = D === WD.Gamma ? a-1 : -a-1
    return (; shape=a*s.n, rate=s.total, constant=power*s.logsum-s.n*WD.loggamma(a))
end

function variance_observations(D, y, μ)
    μ isa Real && isfinite(μ) || return nothing
    s = summarize(D, y)
    s === nothing && return nothing
    ss = abs2(s.residual) + s.n * abs2((μ - s.origin) - s.offset)
    return (; shape=s.n / 2, rate=ss / 2, constant=-s.n * WD.log2π / 2 - s.jac)
end

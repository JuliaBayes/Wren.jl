# Two orthogonal sets of Gaussian contrasts share the measurement
# variance v. Draw the three scales and let the existing marginal
# reconstruction restore the population means and group coefficients.
struct ContrastDrawPlan{O,S,P}
    order::O
    sites::S
    plan::P
end

function contrast_limit(graph, name)
    p = get(graph.priors, name, nothing)
    p !== nothing && p.shape == () && length(uses_of(graph, name, p.i)) == 1 ||
        return nothing
    p.D <: WD.PositiveFlat && return Inf
    p.D === WD.Uniform || return nothing
    prior = group_scale_prior(graph.scope, p)
    return prior === nothing ? nothing : prior.limit
end

function contrast_mean(s, d, unit)
    δ = s.offset/unit + ((s.origin - d.μ)/unit)*s.q
    return (; variance=s.count*(s.q*(d.σ/unit))^2, square=s.count*δ^2)
end

# Read the summaries already produced by population_block! and
# crossed_block!. Only the grand mean couples the two crossed margins.
function contrast_draw_plan(graph, term, eliminated)
    length(eliminated) == 4 && term isa AddLogLikelihood && isexpr(term.expr, :call, 7) ||
        return nothing
    f, stats, σ, a, τa, b, τb = term.expr.args
    f in (population_score, crossed_evidence) || return nothing
    sites = (σ, τa, τb)
    allunique(sites) && isdisjoint(sites, eliminated) || return nothing
    limits = map(x -> contrast_limit(graph, x), sites)
    any(isnothing, limits) && return nothing
    s = stats.value
    # Work in residual units. Squaring the original spreads can lose
    # a finite part of the tail when the response has a large scale.
    unit = s.residual
    positive_scale(unit) || return nothing
    if f === population_score
        left = (s.a.count, s.a.q, s.a.spread)
        right = (s.b.count, s.b.q, s.b.spread)
        means = (contrast_mean(s.a, a.value, unit), contrast_mean(s.b, b.value, unit))
        df = s.df
    else
        left = (s.p, sqrt(s.n/s.p), s.row)
        right = (s.q, sqrt(s.n/s.q), s.col)
        da = margin_mean(a.args[2].value, a.args[3].value, 0.0, s.p)
        db = margin_mean(b.args[2].value, b.args[3].value, 0.0, s.q)
        # A shift between the margins leaves their sum unchanged. Either
        # prior can anchor it closely enough to resolve group contrasts.
        shift = min(max(abs(da.μ), da.σ), max(abs(db.μ), db.σ))
        small_design(shift, sqrt(s.n)/unit) || return nothing
        δ = ((s.origin-da.μ)-db.μ)+s.offset
        means = ((; variance=s.n*((da.σ/unit)^2+(db.σ/unit)^2), square=s.n*(δ/unit)^2),)
        df = s.n-s.p-s.q+1
    end
    _, obs = only(graph.data)
    tol = s.n*eps()*norm(obs.y)
    min(s.residual, last(left), last(right)) > tol || return nothing
    plan = contrast_envelope((df-1)/2, unit, left, right, means, limits ./ unit)
    return plan === nothing ? nothing :
           ContrastDrawPlan(source_order(graph.priors), Val(sites), plan)
end

function contrast_ratio(means, v, t, u)
    ratio(m, x) = projected_ratio((m.variance,), (m.square,), x)
    length(means) == 1 && return ratio(only(means), t+(u-v))
    return ratio(first(means), t) + ratio(last(means), u)
end

# For t = v + q²τ² the flat scale prior gives dt/sqrt(t-v), up to a
# constant. Write f(t) = t^(-h) exp(-b/t). The density f(t)/(Z sqrt(t))
# is inverse gamma. For t ≥ 2v multiply it by sqrt(2) to dominate the
# target. Below 2v use max(f) instead, with mass 2 max(f) sqrt(v)/Z.
function contrast_factor(unit, n, q, spread)
    a, b = (n-2)/2, (spread/unit)^2/2
    a > 0 && positive_scale(q) && positive_scale(b) && isfinite(inv(b)) || return nothing
    h = a+0.5
    logmass = log(2.0) + h*(log(h)-1) - log(b)/2 - WD.loggamma(a)
    return (; q, h, logmass, mode=b/h, proposal=WD.InverseGamma(a, b))
end

function contrast_envelope(a, unit, left, right, means, limits)
    b = 0.5
    a > 1 && all(>(0), limits) || return nothing
    all(m -> positive_scale(m.variance) && isfinite(m.square), means) || return nothing
    x, y = contrast_factor(unit, left...), contrast_factor(unit, right...)
    (x === nothing || y === nothing) && return nothing
    # Each low region contributes sqrt(v), reducing the inverse gamma
    # shape by 1/2. Weight the four regions by their integrated bounds.
    V = b/(a-1)
    half = (log(2.0)+log(b))/2 + WD.loggamma(a-0.5) - WD.loggamma(a)
    masses = [log(2.0), x.logmass+half, y.logmass+half, x.logmass+y.logmass+log(V)]
    # On v ≤ V ≤ t,u the two inverse gamma reference densities are
    # lower bounds. Each mean factor has its minimum at an endpoint.
    V = min(V, limits[1]^2)
    positive_scale(V) && isfinite(b/V) || return nothing
    floor = WD.loggammaq(a, b/V)
    highs = map((x, y), Base.tail(limits)) do c, limit
        d = c.proposal
        min((c.q*limit)^2, d.θ/WD.gammaquantile(d.α, 0.01))
    end
    for (c, high) in zip((x, y), highs)
        d = c.proposal
        high > V && isfinite(d.θ/V) || return nothing
        mass = exp(WD.loggammap(d.α, d.θ/V)) - exp(WD.loggammap(d.α, d.θ/high))
        mass > 0 || return nothing
        floor += log(mass)
    end
    floor += minimum(
        contrast_ratio(means, 0.0, t, u) for t in (0.0, highs[1]), u in (0.0, highs[2])
    )
    regions=proposal_regions(masses, (floor,))
    regions===nothing && return nothing
    return (; a, b, x, y, means, limits, unit, regions...)
end

function propose_contrast(rng, c, v, low)
    if low
        z = sqrt(v)*rand(rng)
        t = v+z^2
        u = log(t)-log(c.mode)
        ratio = -c.h*(expm1(-u)+u)
    else
        t = proposal_variance(rng, c.proposal)
        2v <= t < Inf || return nothing
        z = sqrt(t-v)
        ratio = -log(2*(1-v/t))/2
    end
    τ = z/c.q
    return positive_scale(τ) ? (; τ, t, ratio) : nothing
end

function propose(rng, g::ContrastDrawPlan)
    (; a, b, x, y, means, limits, unit, cdf, correction) = g.plan
    for _ in 1:10000
        j = choose_region(rng, cdf)
        low_a, low_b = iseven(j), j>2
        v = b / proposal_gamma(rng, a-(low_a+low_b)/2)
        positive_scale(v) && sqrt(v) <= limits[1] || continue
        r = propose_contrast(rng, x, v, low_a)
        r !== nothing && r.τ <= limits[2] || continue
        s = propose_contrast(rng, y, v, low_b)
        s !== nothing && s.τ <= limits[3] || continue
        ratio = r.ratio + s.ratio + contrast_ratio(means, v, r.t, s.t) - correction[j]
        accept_ratio(rng, ratio) &&
            return named_draw(g.sites, unit*sqrt(v), unit*r.τ, unit*s.τ)
    end
    error("contrast proposal failed to accept a draw")
end

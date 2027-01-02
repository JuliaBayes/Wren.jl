# Reconstruction needs only the new law. Keep the log normalizers
# in update so only the marginal score pays for them.
function count_parameters(d::WD.Beta, yes, no)
    # Evaluate both normalizers in the same precision, even for Float32
    # hyperparameters and Float64 totals.
    α, β, yes, no = promote(float(d.α), float(d.β), yes, no)
    return (; post=WD.Beta(α + yes, β + no), α, β)
end

function update(d::WD.Beta, s)
    (; post, α, β) = count_parameters(d, s.yes, s.no)
    value = s.coefficient + WD._logbeta(post.α, post.β) - WD._logbeta(α, β)
    return post, value
end

function update(d::WD.Dirichlet, s)
    post = WD.Dirichlet(d.α .+ s.totals)
    value = s.coefficient + WD.logmvbeta(post, Float64) - WD.logmvbeta(d, Float64)
    return post, value
end

# WrenDists parameterizes Gamma by scale. Accumulate in rate coordinates
# for Gamma, or equivalently on the reciprocal for InverseGamma.
function count_parameters(d::Union{WD.Gamma,WD.InverseGamma}, da, db)
    a, θ, da, db = promote(float(d.α), float(d.θ), da, db)
    b = d isa WD.Gamma ? inv(θ) : θ
    shape, rate = a + da, b + db
    post = d isa WD.Gamma ? WD.Gamma(shape, inv(rate)) : WD.InverseGamma(shape, rate)
    return (; post, a, b, shape, rate)
end

function update(d::Union{WD.Gamma,WD.InverseGamma}, s)
    (; post, a, b, shape, rate) = count_parameters(d, s.shape, s.rate)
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

# Integrating independent effects leaves one Normal likelihood per distinct
# observation scale. Only the conditional draw needs the individual readings.
function marginal_observations(y, σ)
    if y isa Vector{Float64}
        if !(σ isa Vector)
            return something(summarize(WD.Normal, y), y), σ
        elseif σ isa Vector{Float64} && !allunique(Iterators.take(σ, 128))
            groups = group_statistics(σ) do rows
                summarize(WD.Normal, view(y, rows))
            end
            groups === nothing || return columns(groups.stats), groups.labels
        end
    end
    return y, σ
end

# The observation is a*z+b plus independent Normal noise. This includes
# centered effects (a=1, b=0) and standardized effects (z ~ Normal()).
function normal_evidence(d::WD.Normal, y, σ, a, b)
    μ, τ = a * float(d.μ) + b, a * float(d.σ)
    law(si) = WD.Normal(μ, hypot(τ, si))
    if y isa NamedTuple
        σ isa AbstractVector || return score(law(σ), y)
        if WD.within_compile()
            cells = broadcast(σ, values(y)...) do si, fields...
                score(law(si), NamedTuple{keys(y)}(fields))
            end
            return sum(cells)
        end
        return sum(i -> score(law(σ[i]), stat_row(y, i)), eachindex(σ))
    end
    term(yi, si) = logdensityof(law(si), yi)
    WD.within_compile() && return sum(term.(y, σ))
    return sum(i -> term(y[i], group_value(σ, i)), eachindex(y))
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

function trial_observations(D, y, n; aggressive=false)
    if native_family(D) === WD.NegativeBinomial
        n isa AbstractVector && return varying_shapes(D, y, n; aggressive)
        n isa Real || return nothing
        s = summarize(D, y, n; aggressive)
        s === nothing && return nothing
        return (; s.z, yes=s.n * Float64(n), no=s.total, coefficient=-s.correction)
    end
    n isa AbstractVector && return varying_trials(y, n; aggressive)
    return summarize(D, y, n; aggressive)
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
        all(valid_count, y) || return nothing
        constant = -sum(k -> WD.loggamma(Float64(k) + 1), y)
        return (; shape=sum(Float64, y), rate=length(y), constant)
    end
    s = poisson_exposure(y, e)
    s === nothing && return nothing
    constant = s.peak - s.total * log(s.center) + s.exposure * s.center
    return (; shape=s.total, rate=s.exposure, constant)
end

function scale_observations(D, y, shape)
    shape isa Vector && return varying_shapes(D, y, shape)
    if D === WD.Exponential || (D === WD.Gamma && shape == 1)
        s = summarize(WD.Exponential, y)
        s === nothing && return nothing
        return (; shape=s.n, rate=s.total, constant=0.0)
    end
    positive_scale(shape) || return nothing
    a = Float64(shape)
    s = summarize(D, y)
    s === nothing && return nothing
    power = D === WD.Gamma ? a-1 : -a-1
    return (; shape=a*s.n, rate=s.total, constant=power*s.logsum-s.n*WD.loggamma(a))
end

function laplace_observations(s, m)
    n=length(s.x)
    return (; shape=n, rate=absolute_sum(s, m, 1.0), constant=-n*WD.logtwo)
end

# Independent errors add to the same shape and rate as a count block.
# Keep the LogNormal Jacobian even when several groups share the same totals.
function add_errors!(a, b, D, y, μ, groups)
    μ===nothing && return nothing
    laplace=D===WD.Laplace
    constant=-length(y)*(laplace ? WD.logtwo : WD.log2π/2)
    for i in eachindex(y)
        j=group_value(groups, i)
        1<=j<=length(a) || return nothing
        v=y[i]
        if D===WD.LogNormal
            v>0 || return nothing
            v=log(v)
            constant-=v
        end
        # WrenDists takes the log and subtracts before the scale promotes z.
        δ=Float64(v-group_value(μ, i))
        rate=laplace ? abs(δ) : abs2(δ)/2
        isfinite(rate) && (iszero(δ) || rate>=floatmin(Float64)) || return nothing
        a[j]+=laplace ? 1.0 : 0.5
        b[j]+=rate
    end
    return constant
end

function add_counts!(a, b, scope, prior, obs, assigned)
    (; y, idx, D, args) = obs
    idx === nothing && return nothing
    if prior.D in (WD.Beta, WD.Uniform)
        D in (WD.Bernoulli, WD.Binomial, WD.NegativeBinomial, WD.Geometric) ||
            return nothing
    elseif D in ERROR_LAWS
        assigned===nothing || return nothing
    else
        D === WD.Poisson && prior.D!==WD.InverseGamma || return nothing
    end
    length(args) == (D in (WD.Binomial, WD.NegativeBinomial, ERROR_LAWS...) ? 2 : 1) ||
        return nothing
    x = prior.site.lhs
    parameter = assigned === nothing ? last(args) : assigned
    exposure = 1.0
    if D in ERROR_LAWS
        parameter=error_parameter(scope, D, parameter, prior.D!==WD.InverseGamma)
    elseif D === WD.Poisson && isexpr(parameter, :call)
        pair =
            row_factor(scope, parameter, assigned === nothing ? idx : nothing, length(y), *)
        pair === nothing && return nothing
        parameter, exposure = pair
    end
    isexpr(parameter, :ref, 2) && first(parameter.args) === x || return nothing
    key = last(parameter.args)
    groups = if assigned !== nothing
        fixed(scope, key)
    elseif key === idx
        eachindex(y)
    else
        indexed_vector(scope, key, idx, length(y))
    end
    groups isa AbstractVector{<:Base.BitInteger} && length(groups) == length(y) ||
        return nothing
    D in ERROR_LAWS &&
        return add_errors!(a, b, D, y, data_argument(scope, first(args), obs), groups)
    trials = if D === WD.Binomial
        trial_counts(scope, first(args), idx, length(y))
    elseif D === WD.NegativeBinomial
        data_argument(scope, first(args), obs)
    else
        1
    end
    trials === nothing && return nothing
    constant = 0.0
    for i in eachindex(y)
        j, t = groups[i], group_value(trials, i)
        1 <= j <= length(a) && valid_count(y[i]) || return nothing
        v = Float64(y[i])
        if D === WD.Poisson
            e = group_value(exposure, i)
            isfinite(e) && (e > 0 || (iszero(e) && iszero(v))) || return nothing
            a[j] += v
            b[j] += e
            iszero(v) || (constant += v * log(e))
            constant -= WD.loggamma(v + 1)
        elseif D in (WD.NegativeBinomial, WD.Geometric)
            isfinite(t) && t > 0 || return nothing
            a[j] += t
            b[j] += v
            D === WD.NegativeBinomial && (constant += failure_coefficient(v, Float64(t)))
        else
            y[i] <= t || return nothing
            a[j] += v
            b[j] += t - v
            D === WD.Binomial && (constant += WD.logbinom(Float64(t), v))
        end
    end
    return constant
end

# Independent prior draws can share hyperparameters. Accumulate every
# likelihood that reads the block before integrating any of its draws.
function count_block(scope, prior, observations)
    length(prior.shape) == 1 || return nothing
    k = only(prior.shape)
    k > 0 || return nothing
    d = prior_law(scope, prior)
    d === nothing && return nothing
    a, b = zeros(k), zeros(k)
    constant = 0.0
    for (obs, assigned) in observations
        term = add_counts!(a, b, scope, prior, obs, assigned)
        term === nothing && return nothing
        constant += term
    end
    isfinite(constant) && all(isfinite, a) && all(isfinite, b) || return nothing
    # Keep one conditional per draw, including unused groups. For the
    # marginal likelihood equal totals share one normalizer ratio. The
    # factorials or binomial coefficients still belong to individual rows.
    stats=d isa Expr ? fixed_rates(scope, prior, a, b) : nothing
    stats===nothing && (stats=block_totals(a, b))
    if !(d isa Expr)
        evidence = constant + block_evidence(d, stats)
        isfinite(evidence) || return nothing
        return (; law=QuoteNode(block_conditional(d, a, b)), evidence)
    end
    law = :($block_conditional($d, $(QuoteNode(a)), $(QuoteNode(b))))
    evidence = :($(+)($constant, $block_evidence($d, $(QuoteNode(stats)))))
    return (; law, evidence)
end

function block_totals(a, b)
    counts = Dict{Tuple{Float64,Float64},Int}()
    for pair in zip(a, b)
        pair == (0.0, 0.0) && continue
        counts[pair] = get(counts, pair, 0) + 1
    end
    totals = collect(keys(counts))
    return (; a=first.(totals), b=last.(totals), n=collect(values(counts)))
end

# Cache the rate factors when only the common prior shape varies. Groups
# with the same shape increment now share one log-gamma evaluation.
function fixed_rates(scope, prior, shapes, rates)
    prior.D in (WD.Gamma, WD.InverseGamma) || return nothing
    θ=length(prior.rhs.args)==2 ? 1.0 : fixed(scope, last(prior.rhs.args))
    positive_scale(θ) || return nothing
    b=prior.D===WD.Gamma ? inv(Float64(θ)) : Float64(θ)
    positive_scale(b) || return nothing
    slope=offset=0.0
    weights=Dict{Float64,Int}()
    for (a, r) in zip(shapes, rates)
        iszero(a) || (weights[a]=get(weights, a, 0)+1)
        slope-=log1p(r/b)
        offset-=a*log(b+r)
    end
    isfinite(slope) && isfinite(offset) || return nothing
    return (; shape=collect(keys(weights)), n=collect(values(weights)), slope, offset)
end

function block_evidence(d, s::NamedTuple{(:shape, :n, :slope, :offset)})
    a=1.0*d.α
    return WD.select(
        isfinite(a)&(a>0),
        ()->begin
            c=s.offset+a*s.slope
            isempty(s.n) && return c
            # At large shapes even a+1 can round to a. Difference the
            # Stirling expansions before evaluating the two large terms.
            large=a>=16
            z=WD.select(large, ()->WD._stirlerr_series(a), ()->WD.loggamma(a))
            term(x, n) =
                n*WD.select(
                    large,
                    ()->x*log(a)+(a+x-0.5)*log1p(x/a)-x+WD._stirlerr_series(a+x)-z,
                    ()->WD.loggamma(a+x)-z,
                )
            WD.within_compile() && return c+sum(term.(s.shape, s.n))
            return c+sum(i->term(s.shape[i], s.n[i]), eachindex(s.n))
        end,
        ()->-Inf,
    )
end

count_step(d::WD.Beta, yes, no) = update(d, (; yes, no, coefficient=0.0))
count_step(d::Union{WD.Gamma,WD.InverseGamma}, shape, rate) =
    update(d, (; shape, rate, constant=0.0))

function block_conditional(d, a, b)
    return WrenCore.independent(map((x, y) -> count_parameters(d, x, y).post, a, b))
end

function block_evidence(d, s)
    # Gamma and its reciprocal require the same positive, finite parameters.
    params=d isa WD.InverseGamma ? WD.Gamma(d.α, d.θ) : d
    return WD.select(
        WD.checkparams(params),
        () -> begin
            isempty(s.n) && return 0.0
            term(a, b, n) = n * last(count_step(d, a, b))
            WD.within_compile() && return sum(term.(s.a, s.b, s.n))
            sum(i -> term(s.a[i], s.b[i], s.n[i]), eachindex(s.n))
        end,
        () -> -Inf,
    )
end

# A log intercept shifts every log rate by the same amount. Its conditional
# in total-rate coordinates is a Gamma truncated at two moving endpoints.
function poisson_intercept(scope, prior, obs, expr, alias)
    obs.D === WD.PoissonLog && obs.idx !== nothing && length(obs.args)==1 || return nothing
    binding(scope, :+) === (+) || return nothing
    args=prior.rhs.args
    length(args)==3 || return nothing
    lo, hi=fixed(scope, args[2]), fixed(scope, args[3])
    lo isa Real && hi isa Real || return nothing
    lo, hi = Float64(lo), Float64(hi)
    isfinite(hi-lo) && hi-lo>sqrt(eps()) || return nothing
    x = prior.site.lhs
    # Follow the additive path only. The rest of the predictor may contain
    # live effects, but must not depend on x again.
    function remove(term)
        term===x && return 0.0
        isexpr(term, :call, 3) && first(term.args)===:.+ || return nothing
        _, left, right=term.args
        if WrenCore.occurs_in_expr(right, x)
            left, right=right, left
        end
        WrenCore.occurs_in_expr(right, x) && return nothing
        rest=remove(left)
        return rest===nothing ? nothing : :($rest .+ $right)
    end
    offset = remove(expr)
    offset===nothing && return nothing
    s = count_observations(obs.y, nothing)
    s!==nothing && 0<s.shape<=1_000_000 || return nothing
    k = Int(s.shape)
    data = (;
        k,
        y=obs.y,
        lo=Float64(lo),
        hi=Float64(hi),
        constant=s.constant+WD.loggamma(s.shape)-log(hi-lo),
    )
    info=QuoteNode(data)
    replacement = WrenExpr(:(=), Any[alias, offset])
    return (;
        replacement,
        law=:($lograte_law($alias, $info)),
        evidence=:($lograte_evidence($alias, $info)),
    )
end

struct LogRateConditional{T}
    k::Int
    center::T
    lo::Float64
    hi::Float64
end

function lograte_rows(r, s)
    r isa AbstractArray || return [r[i] for i in eachindex(s.y)]
    r isa AbstractVector && length(r)==length(s.y) && return r
    return vec(r)[1:length(s.y)]
end
function lograte_law(offset, s)
    r = lograte_rows(offset, s)
    peak=maximum(r)
    return LogRateConditional(s.k, peak+log(sum(exp.(r .- peak))), s.lo, s.hi)
end

# Use the smaller Gamma tail before taking a difference. At large integer
# shapes the fixed-length traced Gamma expansion runs out of terms. Sum
# the corresponding Poisson probabilities on the device instead.
function rate_tail(k, u, lower)
    if WD.within_compile()
        last = k+ceil(Int, 12sqrt(k))+64
        j = lower ? collect(k:last) : collect(0:(k-1))
        terms = u .* j .- WD.loggamma.(j .+ 1.0)
        m = maximum(terms)
        return m-exp(u)+log(sum(exp.(terms .- m)))
    end
    u > log(floatmax(Float64)) && return lower ? zero(u) : oftype(u, -Inf)
    if u < log(eps())
        p=k*u-WD.loggamma(k+1.0)
        return lower ? p : WD.log1mexp(p)
    end
    return lower ? WD.loggammap(Float64(k), exp(u)) : WD.loggammaq(Float64(k), exp(u))
end

function rate_mass(k, l, h, width)
    threshold=log(k)
    if !WD.within_compile()
        l > log(floatmax(Float64)) && return oftype(l, -Inf)
        h < log(eps()) && return k*h-WD.loggamma(k+1.0)+WD.log1mexp(-k*width)
    end
    if !WD.within_compile() && l<threshold<h
        # A Chernoff bound proves both discarded tails underflow, even
        # after scaling by k in the gradient.
        dl, dh = l-threshold, h-threshold
        k*min(expm1(dl)-dl, expm1(dh)-dh)>800 && return zero(l)
    end
    # P(k,x) and Q(k,x) each have a stable half of the domain. The far
    # endpoint can cross the mode even when the interval is very wide.
    if WD.within_compile()
        lp = rate_tail(k, min(l, threshold), true)
        hp = rate_tail(k, min(h, threshold), true)
        lq = rate_tail(k, max(l, threshold), false)
        hq = rate_tail(k, max(h, threshold), false)
        lower = WD.select(l<threshold, ()->WD.log1mexp(lp), ()->lq)
        top = WD.select(h<threshold, ()->hp, ()->lower)
        bottom = WD.select(h<threshold, ()->lp, ()->hq)
        return top+WD.log1mexp(bottom-top)
    end
    if h<threshold
        top=rate_tail(k, h, true)
        return top + WD.log1mexp(rate_tail(k, l, true)-top)
    end
    bottom=l<threshold ? WD.log1mexp(rate_tail(k, l, true)) : rate_tail(k, l, false)
    return bottom + WD.log1mexp(rate_tail(k, h, false)-bottom)
end

function lograte_evidence(offset, s)
    r = lograte_rows(offset, s)
    peak=maximum(r)
    if WD.within_compile()
        offsets=r .- peak
        normalizer=log(sum(exp.(offsets)))
        weighted=sum(ifelse.(iszero.(s.y), zero(eltype(r)), s.y .* offsets))
    else
        isfinite(peak) || return oftype(peak, -Inf)
        total=weighted=zero(peak)
        for i in eachindex(r, s.y)
            x=r[i]-peak
            total+=exp(x)
            iszero(s.y[i]) || (weighted+=s.y[i]*x)
        end
        normalizer=log(total)
    end
    center=normalizer+peak
    return s.constant+weighted-s.k*normalizer+rate_mass(
        s.k,
        center+s.lo,
        center+s.hi,
        s.hi-s.lo,
    )
end

function Base.rand(rng::WrenCore.AbstractRNG, d::LogRateConditional)
    (; k, center, lo, hi)=d
    mode=log(k)-center
    c=clamp(mode, lo, hi)
    m=mode==c ? Float64(k) : exp(center+c)
    isfinite(m) || throw(ArgumentError("nonfinite conditional rate"))
    rate=max(sqrt(k), abs(k-m))
    left, right=expm1(rate*(lo-c)), -expm1(rate*(c-hi))
    # A truncated Laplace proposal also works deep in either tail. At a
    # boundary the tangent bounds the kernel. Otherwise its log ratio
    # peaks at most one above the mode for every integer k ≥ 1.
    while true
        u=left+(right-left)*rand(rng)
        abs(u)<1 || continue
        x=copysign(-log1p(-abs(u))/rate, u)
        log(rand(rng)) <= k*x-m*expm1(x)+rate*abs(x)-1 && return clamp(c+x, lo, hi)
    end
end

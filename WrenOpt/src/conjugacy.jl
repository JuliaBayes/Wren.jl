# Each update returns a normalized conditional law and the log integral of
# this likelihood against the prior. The integral can depend on other sites.
function update(d::WD.Beta, s)
    # Evaluate both normalizers in the same precision, even for Float32
    # hyperparameters and Float64 totals.
    α, β, yes, no = promote(float(d.α), float(d.β), s.yes, s.no)
    post = WD.Beta(α + yes, β + no)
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
function update(d::Union{WD.Gamma,WD.InverseGamma}, s)
    a, θ, da, db = promote(float(d.α), float(d.θ), s.shape, s.rate)
    b = d isa WD.Gamma ? inv(θ) : θ
    shape, rate = a + da, b + db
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
    if D === WD.NegativeBinomial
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

function variance_observations(D, y, μ)
    μ isa Real && isfinite(μ) || return nothing
    s = summarize(D, y)
    s === nothing && return nothing
    ss = abs2(s.residual) + s.n * abs2((μ - s.origin) - s.offset)
    return (; shape=s.n / 2, rate=ss / 2, constant=-s.n * WD.log2π / 2 - s.jac)
end

function add_counts!(a, b, scope, prior, obs, assigned)
    (; y, idx, D, args) = obs
    idx === nothing && return nothing
    if prior.D in (WD.Beta, WD.Uniform)
        D in (WD.Bernoulli, WD.Binomial, WD.NegativeBinomial, WD.Geometric) ||
            return nothing
    else
        D === WD.Poisson || return nothing
    end
    length(args) == (D in (WD.Binomial, WD.NegativeBinomial) ? 2 : 1) || return nothing
    x = prior.site.lhs
    parameter = assigned === nothing ? last(args) : assigned
    exposure = 1.0
    if D === WD.Poisson && isexpr(parameter, :call)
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
    counts = Dict{Tuple{Float64,Float64},Int}()
    for pair in zip(a, b)
        pair == (0.0, 0.0) && continue
        counts[pair] = get(counts, pair, 0) + 1
    end
    totals = collect(keys(counts))
    stats = (; a=first.(totals), b=last.(totals), n=collect(values(counts)))
    if !(d isa Expr)
        evidence = constant + block_evidence(d, stats)
        isfinite(evidence) || return nothing
        return (; law=QuoteNode(block_conditional(d, a, b)), evidence)
    end
    law = :($block_conditional($d, $(QuoteNode(a)), $(QuoteNode(b))))
    evidence = :($(+)($constant, $block_evidence($d, $(QuoteNode(stats)))))
    return (; law, evidence)
end

count_step(d::WD.Beta, yes, no) = update(d, (; yes, no, coefficient=0.0))
count_step(d::WD.Gamma, shape, rate) = update(d, (; shape, rate, constant=0.0))

function block_conditional(d, a, b)
    return WrenCore.independent(map((x, y) -> first(count_step(d, x, y)), a, b))
end

function block_evidence(d, s)
    return WD.select(
        WD.checkparams(d),
        () -> begin
            isempty(s.n) && return 0.0
            term(a, b, n) = n * last(count_step(d, a, b))
            WD.within_compile() && return sum(term.(s.a, s.b, s.n))
            sum(i -> term(s.a[i], s.b[i], s.n[i]), eachindex(s.n))
        end,
        () -> -Inf,
    )
end

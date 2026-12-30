"""
    WrenOpt.exponential_family(::Type{<:MyDistribution})

Opt a univariate distribution into reduction of independent observations
with shared parameters. Return a named tuple of two pure functions.
`statistics(x)` returns `(logh, T₁, …)` and `canonical(d)` returns
`(A, η₁, …)`, where the log density is `logh + sum(η .* T) - A`.
Return `nothing` from `statistics` to keep the original likelihood.

The support must be independent of the parameters. The constructor and
density must be pure. Choose floating-point statistics that preserve the
density's result type and stay accurate after summation. The default
method declines the optimization.
"""
exponential_family(::Type) = nothing
native_family(D) = D
convertible(d) = d isa WD.WrenDist
native_distribution(d) = d
has_summary(D) = native_family(D) !== D || exponential_family(D) !== nothing
summary_plan(scope, D, rhs, stats) = (; value=summary_expr(rhs, stats), guard=true)

struct FamilySummary{S,F}
    n::Int
    totals::S
    canonical::F
end

function add_statistics(x, y)
    (x === nothing || y === nothing) && return nothing
    length(x) == length(y) || throw(DimensionMismatch("inconsistent statistic lengths"))
    return map(+, x, y)
end

function family_score(d, s::FamilySummary)
    params = s.canonical(d)
    length(params) == length(s.totals) ||
        throw(DimensionMismatch("expected one natural parameter per statistic"))
    value = first(s.totals) - s.n * first(params)
    return sum(map(*, Base.tail(s.totals), Base.tail(params)); init=value)
end

function summary_expr(rhs, stats)
    f = stats isa FamilySummary ? family_score : score
    return :($f($rhs, $(QuoteNode(stats))))
end

# Centre relative to an observation so even a sub-ulp mean offset survives.
function centered_moments(data; mean_only=false)
    n = length(data)
    origin = Float64(first(data))
    offset = sum(x -> Float64(x) - origin, data) / n
    if mean_only
        isfinite(offset) || return nothing
        return (; n, z=zero(eltype(data)), origin, offset)
    end
    ss = sum(x -> abs2((Float64(x) - origin) - offset), data)
    isfinite(ss) || return nothing
    # Scaling the deviations before squaring can preserve a spread that
    # would underflow here. Only a constant sample has exactly zero spread.
    ss < n*floatmin(Float64) && (!iszero(ss) || !allequal(data)) && return nothing
    return (; n, z=zero(eltype(data)), origin, offset, ss)
end

const StudentLaw=Union{WD.TDist,WD.Cauchy,WD.HalfTDist,WD.HalfCauchy}
student_dof(d) = d isa Union{WD.TDist,WD.HalfTDist} ? d.ν : 1.0

function student_range(d, bounds)
    WD.within_compile() && return false
    ν, μ, σ=student_dof(d), d.μ, d.σ
    all(v -> v isa Union{Float64,Int}, (ν, μ, σ)) || return false
    # At tiny scales a rounding error in a sum of opposite derivatives
    # gets amplified by 1/σ. Keep the original sum for narrow laws.
    isfinite(μ) && sqrt(eps())<=σ<=1e80 && sqrt(eps())<=ν<=1e12 || return false
    lo, hi=bounds
    d isa Union{WD.HalfCauchy,WD.HalfTDist} && lo<0 && return false
    # A heavily truncated t can cancel almost all of the kernel
    # against the normalizer. Preserve the rowwise order in that case.
    d isa WD.HalfTDist && μ<0 && return false
    # Each factor is at most 1 + 2^28. A product of 32 stays under
    # 2^897, leaving headroom for its derivatives.
    return max(abs(lo-μ), abs(hi-μ))<=σ*sqrt(ν)*0x1p14
end

function student_score(d, x)
    ν, μ=student_dof(d), d.μ
    scale=inv(d.σ)^2/ν
    total=0.0
    stop=length(x)-mod(length(x), 32)
    @inbounds for base in 1:32:stop
        # Track the product minus one. Pair adjacent factors so equal
        # and opposite residuals share the same derivative multiplier.
        p=0.0
        for j in base:2:(base+31)
            a=abs2(x[j]-μ)*scale
            b=abs2(x[j+1]-μ)*scale
            p+=(1+p)*(a+b+a*b)
        end
        total+=log1p(p)
    end
    for j in (stop+1):length(x)
        total+=log1p(abs2(x[j]-μ)*scale)
    end
    # Keep the original normalizer, including the probability of truncation.
    c=d isa Union{WD.HalfCauchy,WD.HalfTDist} ? -d.lognorm : logdensityof(d, Float64(μ))
    return length(x)*c-(ν+1)/2*total
end

# Keep the original statement on a miss. An iid density and a scalar
# loop can have different limits at the edge of their domains.
function summary_plan(scope, ::Type{<:StudentLaw}, rhs, s::NamedTuple{(:readings, :bounds)})
    value=:($student_score($rhs, $(QuoteNode(s.readings))))
    guard=:($student_range($rhs, $(QuoteNode(s.bounds))))
    return (; value, guard)
end

function score(d::StudentLaw, s::NamedTuple{(:readings, :bounds)})
    student_range(d, s.bounds) && return student_score(d, s.readings)
    return logdensityof(WrenCore.iid(d, size(s.readings)), s.readings)
end

# Frequencies reorder location derivatives too. Keep their original order
# at narrow scales. IIDTDist promotes before subtraction and handles a
# degree of freedom that halves to zero differently from the scalar law.
function stable_counts(d, ::Type{T}) where {T}
    WD.within_compile() && return false
    scale=d isa WD.Logistic ? d.θ : d.σ
    scale>=sqrt(eps()) || return false
    d isa WD.TDist || return true
    return d.ν>=sqrt(eps()) && (T===Float64 || d.μ isa Float64)
end

function summary_plan(scope, ::Type{<:Union{StudentLaw,WD.Logistic}}, rhs, s::Tuple)
    guard=:($stable_counts($rhs, $(eltype(first(s)))))
    return (; value=summary_expr(rhs, s), guard)
end

const Counted = Union{
    WD.Categorical,
    WD.NegativeBinomial,
    WD.Weibull,
    WD.Cauchy,
    WD.TDist,
    WD.HalfCauchy,
    WD.HalfTDist,
    WD.Logistic,
}

# For unknown r, the coefficient of a negative binomial count k is
# ∏(1 + (r-1)/j) for j=1:k. Each factor occurs once per count ≥ j.
struct CountTail{T}
    z::T
    n::Int
    total::Float64
    weights::Vector{Int}
end

function count_tail(levels, counts, n, z)
    all(valid_count, levels) || return nothing
    hi = maximum(levels)
    # Keep the ordinary histogram for sparse counts and isolated outliers.
    0 < hi <= 2 * length(counts) || return nothing
    weights = zeros(Int, Int(hi))
    for (k, frequency) in zip(levels, counts)
        iszero(k) || (weights[Int(k)] = frequency)
    end
    reverse_counts!(weights)
    return CountTail(z, n, sum(Float64, weights), weights)
end

function reverse_counts!(weights)
    for i in (length(weights)-1):-1:1
        weights[i] += weights[i+1]
    end
    return weights
end

# A short range of counts lets us evaluate log beta once per occupied bin.
# For sparse, large counts, avoid allocating storage up to the maximum.
function negative_binomial_correction(y, r)
    function term(x)
        k = Float64(x)
        return -failure_coefficient(k, r)
    end
    hi = maximum(y)
    hi < length(y) || return sum(term, y)
    bins = zeros(Int, Int(hi) + 1)
    for k in y
        bins[Int(k)+1] += 1
    end
    return sum(i -> iszero(bins[i]) ? 0.0 : bins[i] * term(i - 1), eachindex(bins))
end

# Some scores convert the total to the observation precision before
# scaling it. Finite rows alone do not ensure that the sum still fits.
finite_total(x, y) = isfinite(x) && (eltype(y) === Float64 || x <= floatmax(Float32))

# Summarise fixed observations once. Keep the data type for WrenDists' promotion rules.
# Return nothing when the reduction is unsafe or cannot save work.
function summarize(::Type{D}, y, parameter=nothing; aggressive=false) where {D}
    n = length(y)
    z = zero(eltype(y))
    if D <: Union{WD.Bernoulli,WD.BernoulliLogit}
        all(x -> iszero(x) || isone(x), y) || return nothing
        yes = count(isone, y)
        return (; z, yes, no=n-yes, coefficient=0.0)
    elseif D <: Union{WD.Binomial,WD.BinomialLogit}
        trials = parameter
        trials isa Integer || return nothing
        all(x -> isinteger(x) && 0 <= x <= trials, y) || return nothing
        if y isa Tuple && !aggressive
            k = only(y)
            return (; k, trials, coefficient=WD.logbinom(Float64(trials), Float64(k)))
        end
        yes = sum(Float64, y)
        no = sum(x -> Float64(trials) - Float64(x), y)
        coefficient =
            aggressive ? 0.0 : sum(x -> WD.logbinom(Float64(trials), Float64(x)), y)
        return (; z, yes, no, coefficient)
    elseif D <: WD.Geometric
        all(valid_count, y) || return nothing
        total = sum(Float64, y)
        finite_total(total, y) || return nothing
        return (; z, yes=n, no=total, coefficient=0.0)
    elseif D <: Union{WD.Poisson,WD.PoissonLog}
        all(valid_count, y) || return nothing
        total = sum(Float64, y)
        isfinite(total) || return nothing
        # Centre the likelihood at its maximum. This avoids subtracting two
        # large, nearly equal log factorial and log rate terms.
        rate = total / n
        center = iszero(total) ? 0.0 : log(rate)
        peak =
            aggressive || iszero(total) ? 0.0 :
            sum(x -> logdensityof(WD.PoissonLog(center), x), y)
        # Match the full score at the empirical rate. The same centered
        # kernel as a single count then supplies WrenDists' k - exp(η) rule.
        correction = -peak / n - (WD.log2π + center) / 2
        return (; z, n, rate, correction)
    elseif D === WD.NegativeBinomial && parameter isa Real
        r = Float64(parameter)
        positive_scale(r) && all(valid_count, y) || return nothing
        total = sum(Float64, y)
        correction = aggressive ? 0.0 : negative_binomial_correction(y, r)
        isfinite(correction) && isfinite(total) || return nothing
        return (; n, z, total, correction)
    elseif D === WD.Weibull && parameter isa Real
        α = Float64(parameter)
        positive_scale(α) && all(positive_scale, y) || return nothing
        # Scale the powers before summing so that even a large shape is safe.
        ref = Float64(maximum(y))
        powers = sum(x -> (Float64(x) / ref)^α, y)
        logs = aggressive ? 0.0 : sum(x -> log(Float64(x)), y)
        return (; n, z, ref, powers, logs)
    elseif D <: Counted
        # With a fixed center these densities only see the absolute distance.
        # Keep an actual observation to avoid rounding a reflected value.
        symmetric =
            D in (WD.Cauchy, WD.Logistic, WD.TDist) &&
            eltype(y) === Float64 &&
            parameter isa Real &&
            isfinite(parameter)
        T = eltype(y)
        packets=D <: StudentLaw && y isa Array{Float64} && n>=32
        # One grouped log product can cost less than a few scalar scores.
        limit=packets ? max(4, n÷16) : n÷2
        key=symmetric ? (x->convert(T, abs(x-parameter))) : identity
        table=distinct_values(y; counted=true, key, limit)
        if table===nothing
            packets || return nothing
            return (; readings=copy(y), bounds=extrema(y))
        end
        if D === WD.NegativeBinomial
            tail = count_tail(table..., n, z)
            tail === nothing || return tail
        end
        return table
    end

    all(isfinite, y) || return nothing
    if D === WD.Normal || D === WD.HalfNormal || D === WD.LogNormal
        D === WD.HalfNormal && any(<(0), y) && return nothing
        D === WD.LogNormal && any(<=(0), y) && return nothing
        data = D === WD.LogNormal ? log.(y) : y
        # With a fixed scale, the residual sum of squares is constant in μ.
        if aggressive && D !== WD.HalfNormal && positive_scale(parameter)
            return centered_moments(data; mean_only=true)
        end
        moments = centered_moments(data)
        moments === nothing && return nothing
        jac = D === WD.LogNormal && !aggressive ? sum(Float64, data) : 0.0
        return (;
            n,
            z=moments.z,
            moments.origin,
            moments.offset,
            residual=sqrt(moments.ss),
            jac,
        )
    elseif D === WD.Exponential
        any(<(0), y) && return nothing
        total = sum(Float64, y)
        finite_total(total, y) || return nothing
        return (; n, z, total)
    elseif D === WD.Gamma || D === WD.InverseGamma
        any(<=(0), y) && return nothing
        total = D === WD.Gamma ? sum(Float64, y) : sum(x -> inv(Float64(x)), y)
        isfinite(total) || return nothing
        aggressive && positive_scale(parameter) && return (; n, z, total)
        return (; n, z, total, logsum=sum(x -> log(Float64(x)), y))
    elseif D === WD.Beta
        all(x -> 0 < x < 1, y) || return nothing
        return (; n, z, a=sum(x -> log(Float64(x)), y), b=sum(x -> log1p(-Float64(x)), y))
    elseif D === WD.Laplace && eltype(y) === Float64
        if parameter isa Real && isfinite(parameter)
            distance = sum(x -> abs(x - parameter), y)
            isfinite(distance) && return (; n, distance)
        end
        y isa Array && return absolute_summary(y)
    elseif D <: Union{WD.Uniform,WD.TruncatedFlat,WD.PositiveFlat,WD.Flat}
        lo, hi = extrema(y)
        return (; n, lo, hi)
    end
    family = exponential_family(D)
    family === nothing && return nothing
    totals = mapreduce(family.statistics, add_statistics, y)
    (totals === nothing || !all(isfinite, totals)) && return nothing
    aggressive && (totals = (zero(first(totals)), Base.tail(totals)...))
    return FamilySummary(n, totals, family.canonical)
end

valid_count(x) = isinteger(x) && x >= 0
positive_scale(x) = x isa Real && isfinite(x) && x > 0

# Columns are independent vector observations. Validate support on the full
# columns before collapsing any of them, including the per-draw trial count.
function summarize(::Type{WD.Dirichlet}, y::Matrix, _; aggressive=false)
    y isa Matrix{Float64} && all(>(0), y) || return nothing
    d = WD.Dirichlet(first(eachcol(y)))
    all(x -> WD.insupport(d, x), eachcol(y)) || return nothing
    return (; n=size(y, 2), logs=vec(sum(log, y; dims=2)))
end

function score(d::WD.Dirichlet, s)
    size(d) == size(s.logs) || throw(DimensionMismatch("wrong Dirichlet dimension"))
    T = promote_type(eltype(d.α), eltype(s.logs))
    lognorm = WD.logmvbeta(d, T)
    value = sum((d.α .- one(T)) .* s.logs) - s.n * lognorm
    return WD.select(WD.checkparams(d), () -> value, () -> convert(T, -Inf))
end

function summarize(::Type{WD.Multinomial}, y::Matrix, trials; aggressive=false)
    trials isa Integer && trials >= 0 || return nothing
    d = WD.Multinomial(trials, first(eachcol(y)))
    all(x -> WD.insupport(d, x), eachcol(y)) || return nothing
    totals = vec(sum(Float64, y; dims=2))
    aggressive && return (; totals, z=zero(eltype(y)))
    norm = WD.loggamma(Float64(trials) + 1)
    coefficient = sum(eachcol(y)) do col
        norm - sum(k -> WD.loggamma(Float64(k) + 1), col)
    end
    return (; totals, coefficient)
end

function score(d::WD.Multinomial, s)
    size(d) == size(s.totals) || throw(DimensionMismatch("wrong Multinomial dimension"))
    value = sum(WD.xlogy.(s.totals, d.p))
    hasproperty(s, :coefficient) && return s.coefficient + value
    T = float(promote_type(typeof(d.n), eltype(d.p), typeof(s.z)))
    return convert(T, value)
end

# Right multiplication by an orthogonal matrix preserves the squared norm
# after whitening. Include a column of ones for the unknown mean.
function summarize(::Type{WD.MvNormalScale}, y::Matrix, _; aggressive=false)
    p, n = size(y)
    y isa Matrix{Float64} && n > 2 * (p + 1) && all(isfinite, y) || return nothing
    origin = y[:, 1]
    A = Matrix{Float64}(undef, n, p + 1)
    A[:, 1:p] .= transpose(y .- origin)
    A[:, end] .= 1
    R = qr!(A).R
    all(isfinite, R) || return nothing
    return (; n, origin, data=permutedims(R[:, 1:p]), weights=R[:, end])
end

function score(d::WD.MvNormalScale, s)
    size(d) == size(s.origin) || throw(DimensionMismatch("wrong MvNormalScale dimension"))
    residual = s.data .- (d.μ .- s.origin) .* transpose(s.weights)
    ss = sum(abs2, WD._whiten_batch(d.L, residual))
    T = float(typeof(ss))
    p = length(d.μ)
    norm = -(p * T(WD.log2π)) / 2 - WD._logdet_factor_batch(d.L, p, T)
    return s.n * norm - ss / 2
end

const Trials =
    Union{WD.Bernoulli,WD.BernoulliLogit,WD.Binomial,WD.BinomialLogit,WD.Geometric}

@inline function score(d::Trials, s::NamedTuple{(:k, :trials, :coefficient)})
    # Rounding a precomputed Float64 coefficient to Float32 can differ substantially
    # from evaluating the three log gamma terms in the original precision.
    T = WD.masstype(d, s.k)
    k, n = convert(T, s.k), convert(T, s.trials)
    if d isa WD.Bernoulli
        # Indexed Binomial rows use the batch convention. In particular,
        # 1 - p can round to one before the log at low precision.
        p = convert(T, d.p)
        c = WD.basefloat(T) === Float64 ? s.coefficient : WD.logbinom(n, k)
        return c + WD.xlogy(k, p) + WD.xlogy(n - k, one(T) - p)
    end
    if WD.basefloat(T) !== Float64
        d isa WD.BernoulliLogit &&
            return WD.binomiallogit_logmass(n, k, convert(T, d.logitp))
        return logdensityof(d, s.k)
    end
    return score(d, (; z=zero(s.k), yes=k, no=n-k, s.coefficient))
end

@inline function score(d::Trials, s)
    # Omit absent outcomes. Zero times an infinite log mass would give NaN.
    coin =
        d isa Union{WD.BernoulliLogit,WD.BinomialLogit} ? WD.BernoulliLogit(d.logitp) :
        WD.Bernoulli(d.p)
    T = WD.masstype(d, s.z)
    yes, no = convert(T, s.yes), convert(T, s.no)
    if coin isa WD.BernoulliLogit && T <: AbstractFloat
        # Both outcomes share one softplus. Mask the linear term for
        # a zero count at an infinite logit. Keep the two fixed signs
        # below for AD types that reuse a tape across changes of sign.
        η = convert(T, coin.logitp)
        positive = η >= zero(T)
        a = ifelse(positive, -η, η)
        c = ifelse(positive, no, yes)
        return convert(T, s.coefficient) + c * ifelse(iszero(c), zero(T), a) -
               (yes + no) * WD.log1pexp(a)
    end
    a = WD.select(iszero(s.yes), () -> zero(T), () -> yes * logdensityof(coin, one(s.z)))
    b = WD.select(iszero(s.no), () -> zero(T), () -> no * logdensityof(coin, s.z))
    return convert(T, s.coefficient) + a + b
end

@inline function score(d::Union{WD.Poisson,WD.PoissonLog}, s)
    T = WD.masstype(d, s.z)
    return WD.select(
        iszero(s.rate),
        () -> s.n * logdensityof(d, s.z),
        () -> begin
            η = d isa WD.PoissonLog ? convert(T, d.logλ) : log(convert(T, d.λ))
            rate = ifelse(iszero(s.rate), one(T), convert(T, s.rate))
            s.n * WD._poissonlog_logpmf(η, rate, convert(T, s.correction))
        end,
    )
end

function score(d::Counted, table)
    levels, counts=table
    if WD.within_compile()
        return sum(broadcast((x, n) -> n * logdensityof(d, x), levels, counts))
    end
    result = first(counts) * logdensityof(d, first(levels))
    for i in 2:length(counts)
        result += counts[i] * logdensityof(d, levels[i])
    end
    return result
end

function score(d::WD.NegativeBinomial, s::CountTail)
    T = WD.masstype(d, s.z)
    r, p = convert(T, d.r), convert(T, d.p)
    value = s.n * (r * log(p)) + convert(T, s.total) * log1p(-p)
    return value + tail_coefficient(r, s.weights)
end

function tail_coefficient(r, weights)
    isempty(weights) && return zero(r)
    # The first factor is r. Subtracting one first can lose small r entirely.
    value = first(weights) * log(r)
    length(weights) == 1 && return value
    js = 2:length(weights)
    if WD.within_compile()
        return value + sum(weights[js] .* log1p.((r - one(r)) ./ js))
    end
    for j in js
        value += weights[j] * log1p((r - one(r)) / j)
    end
    return value
end

@inline function score(d::WD.NegativeBinomial, s::NamedTuple)
    T = WD.masstype(d, s.z)
    k, r, p = convert(T, s.total), convert(T, d.r), convert(T, d.p)
    failures = k * log1p(ifelse(iszero(k), zero(p), -p))
    return s.n * (r * log(p)) + failures - convert(T, s.correction)
end

@inline function score(d::WD.Weibull, s::NamedTuple)
    T = float(promote_type(typeof(s.z / d.θ), typeof(d.α)))
    α, θ = convert(T, d.α), convert(T, d.θ)
    scale = abs(convert(T, s.ref) / θ)
    return WD.select(
        isinf(scale),
        () -> convert(T, -Inf),
        () -> begin
            logθ = log(θ)
            s.n * (log(α) - logθ) + (α - 1) * (convert(T, s.logs) - s.n * logθ) -
            convert(T, s.powers) * scale^α
        end,
    )
end

@inline function score(
    d::Union{WD.Normal,WD.LogNormal},
    s::NamedTuple{(:n, :z, :origin, :offset)},
)
    T = WD.masstype(d, s.z)
    delta = (convert(T, d.μ) - convert(T, s.origin)) - convert(T, s.offset)
    return -s.n * abs2(delta / convert(T, d.σ)) / 2
end

@inline function score(d::Union{WD.Normal,WD.LogNormal,WD.HalfNormal}, s)
    T = WD.masstype(d, s.z)
    μ, σ = convert(T, d.μ), convert(T, d.σ)
    delta = (μ - convert(T, s.origin)) - convert(T, s.offset)
    norm = d isa WD.HalfNormal ? -d.lognorm : logdensityof(WD.Normal(zero(μ), σ), zero(μ))
    return s.n * (norm - abs2(delta / σ) / 2) - abs2(convert(T, s.residual) / σ) / 2 -
           convert(T, s.jac)
end

@inline function score(d::WD.Exponential, s)
    T = WD.masstype(d, s.z)
    θ = convert(T, d.θ)
    return -convert(T, s.total) / θ - s.n * log(θ)
end

@inline function score(d::Union{WD.Gamma,WD.InverseGamma}, s::NamedTuple{(:n, :z, :total)})
    T = WD.masstype(d, s.z)
    θ = convert(T, d.θ)
    total = convert(T, s.total)
    norm = s.n * convert(T, d.α) * log(θ)
    return d isa WD.Gamma ? -norm - total / θ : norm - θ * total
end

@inline function score(d::Union{WD.Gamma,WD.InverseGamma}, s)
    T = WD.masstype(d, s.z)
    α, θ = convert(T, d.α), convert(T, d.θ)
    lg = WD.select(α > zero(T), () -> WD.loggamma(α), () -> convert(T, NaN))
    total, logsum = convert(T, s.total), convert(T, s.logsum)
    if d isa WD.Gamma
        return (α - 1) * logsum - total / θ - s.n * (lg + α * log(θ))
    end
    return s.n * (α * log(θ) - lg) - (α + 1) * logsum - θ * total
end

@inline function score(d::WD.Beta, s)
    T = WD.masstype(d, s.z)
    α, β = convert(T, d.α), convert(T, d.β)
    # A traced logbeta can form gamma(α + β) before taking the log.
    # Even Beta(100, 100) then overflows, although its log density is finite.
    lognorm = if WD.within_compile()
        WD.loggamma(α) + WD.loggamma(β) - WD.loggamma(α + β)
    else
        WD._logbeta(α, β)
    end
    value = (α - 1) * convert(T, s.a) + (β - 1) * convert(T, s.b) - s.n * lognorm
    return WD.select(WD.checkparams(d), () -> value, () -> convert(T, -Inf))
end

@inline function score(d::Union{WD.Uniform,WD.TruncatedFlat,WD.PositiveFlat,WD.Flat}, s)
    # Both endpoints must lie in the support.
    lo = logdensityof(d, s.lo)
    return WD.select(s.n == 1, () -> lo, () -> (s.n - 1) * lo + logdensityof(d, s.hi))
end

# Sum distances from each side of a sorted sample to its nearest endpoint.
# Adding adjacent gaps avoids subtracting two large cumulative sums.
function absolute_summary(data)
    x = sort(vec(data))
    left = zeros(length(x))
    right = similar(left)
    right[end] = 0
    for i in 2:length(x)
        left[i] = left[i-1] + (i-1) * (x[i] - x[i-1])
    end
    for i in (length(x)-1):-1:1
        right[i] = right[i+1] + (length(x)-i) * (x[i+1] - x[i])
    end
    isfinite(last(left)) && isfinite(first(right)) || return nothing
    return (; x, left, right)
end

function absolute_sum(s, μ::Number, b::Number)
    x, n = s.x, length(s.x)
    # Dual numbers can order tied values by their derivatives.
    (WD.within_compile() || !(μ isa Union{AbstractFloat,Integer})) &&
        return sum(abs, (x .- μ) ./ b)
    i = searchsortedfirst(x, μ; lt=<)
    j = searchsortedlast(x, μ; lt=<)
    total = zero(float(promote_type(eltype(x), typeof(μ), typeof(b))))
    if i > 1
        total += (s.left[i-1] + (i-1) * (μ - x[i-1])) / abs(b)
    end
    if j < n
        total += (s.right[j+1] + (n-j) * (x[j+1] - μ)) / abs(b)
    end
    # Keep the distribution's derivative convention at a tied location.
    if i <= j
        total += (j-i+1) * abs((x[i] - μ) / b)
    end
    return total
end

function score(d::WD.Laplace, s::NamedTuple{(:n, :distance)})
    b = d.b * 1.0
    return -s.distance / b - s.n * (WD.logtwo + log(b))
end

function score(d::WD.Laplace, s)
    distance = absolute_sum(s, d.μ, d.b)
    return -distance - length(s.x) * (WD.logtwo + log(oftype(distance, d.b)))
end

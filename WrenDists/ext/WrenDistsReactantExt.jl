module WrenDistsReactantExt

using WrenDists: WrenDists, GAMMAINC_TERMS, GAMMAQUANTILE_STEPS, TDISTQUANTILE_STEPS
using WrenDists: basefloat, floortiny, select
using WrenDists: gammaquantile_start, gammaquantile_step
using WrenDists: tdistquantile_start, tdistquantile_step
using FillArrays: Fill
using Reactant: Reactant, TracedRNumber, TracedRArray, @trace
using SpecialFunctions: SpecialFunctions, loggamma
using Test

WrenDists.basefloat(::Type{TracedRNumber{T}}) where {T} = WrenDists.basefloat(T)

# Seed native RNGs once so a traced loop advances its state.
_loop_rng(rng::Reactant.ReactantRNG) = rng
_loop_rng(rng) = Reactant.ReactantRNG(rand(rng, UInt64, 2))

function WrenDists._iid_rand_reactant(rng, d, n)
    T = eltype(d)
    x = zeros(T <: TracedRNumber ? T : TracedRNumber{T}, n)
    iszero(n) && return x
    rng = _loop_rng(rng)
    # Keep fixed parameters such as a Binomial trial count static in the loop.
    Reactant.@allowscalar @trace track_numbers=false for i in 1:n
        x[i] = rand(rng, d)
    end
    return x
end

const CountDist = Union{WrenDists.Poisson,WrenDists.PoissonLog,WrenDists.NegativeBinomial}

Reactant.@reactant_overlay function Base.rand(
    rng::WrenDists.AbstractRNG,
    d::Union{CountDist,WrenDists.Mixture},
)
    return Reactant.@allowscalar only(WrenDists._iid_rand_reactant(rng, d, 1))
end

_poisson_rates(rng, d::WrenDists.Poisson, n) = fill(TracedRNumber{Float64}(d.λ), n)
_poisson_rates(rng, d::WrenDists.PoissonLog, n) =
    fill(exp(TracedRNumber{Float64}(d.logλ)), n)

function _poisson_logmass(λ, k)
    x = max(k, 1.0)
    err = ifelse(x < 16, WrenDists._stirlerr(x), WrenDists._stirlerr_series(x))
    return ifelse(k == 0, -λ, WrenDists._poissonlog_logpmf(log(λ), x, err))
end

function WrenDists._iid_rand_reactant(rng, dist::CountDist, n)
    rng = _loop_rng(rng)
    λ = _poisson_rates(rng, dist, n)
    valid = (λ .>= 0) .& (WrenDists._poisson_limit.(λ) .< Float64(typemax(Int)))
    λ = ifelse.(valid, λ, 0.0)
    k = zeros(TracedRNumber{Int64}, n)
    # Count arrivals for small rates. Each entry stops at its own rate.
    t = -log1p.(-rand(rng, Float64, n))
    active = (λ .< 10) .& (t .< λ)
    @trace track_numbers=false while any(active)
        k = k .+ active
        t = t .- log1p.(-rand(rng, Float64, n))
        active = active .& (t .< λ)
    end

    # Hörmann (1993), transformed rejection with the location from Table 1.
    # Add the integer part separately to preserve unit steps above 2^53.
    center = floor.(Int64, λ)
    shift = (λ .- center) .+ 0.445
    b = @. 0.931 + 2.53 * sqrt(max(λ, 10.0))
    a = @. 0.02483 * b - 0.059
    scale = @. 1.1239 + 1.1328 / (b - 3.4)
    pending = λ .>= 10
    @trace track_numbers=false while any(pending)
        u = rand(rng, Float64, n) .- 0.5
        v = rand(rng, Float64, n)
        w = 0.5 .- abs.(u)
        proposal = @. center + floor(Int64, u * (2 * a / w + b) + shift)
        k = ifelse.(pending, proposal, k)
        logheight = @. log(v * scale / (a / (w * w) + b))
        pending = @. pending & !((w > 0) & (k >= 0) & (logheight <= _poisson_logmass(λ, k)))
    end
    R = eltype(dist)
    if R <: Integer
        # Saturate large counts and keep the invalid marker in the requested type.
        counts = TracedRNumber{R}.(min.(k, clamp(typemax(R), Int64)))
        return ifelse.(valid, counts, WrenDists.INVALID_INT_VALUE % R)
    end
    T = basefloat(R)
    return ifelse.(valid, TracedRNumber{T}.(k), T(NaN))
end

# Draw the gamma mixing rates by rejection (Marsaglia and Tsang, 2000).
function _poisson_rates(rng, dist::WrenDists.NegativeBinomial, n)
    r = TracedRNumber{Float64}(dist.r)
    p = TracedRNumber{Float64}(dist.p)
    valid = isfinite(r) & (r > 0) & (p > 0) & (p <= 1)
    d = ifelse(r < 1, r + 1, r) - 1 / 3
    c = inv(sqrt(9 * d))
    v = zeros(TracedRNumber{Float64}, n)
    pending = fill(valid & (p < 1), n)
    @trace track_numbers=false while any(pending)
        x = randn(rng, Float64, n)
        u = rand(rng, Float64, n)
        v = @. ifelse(pending, max(1 + c * x, 0.0)^3, v)
        pending = @. pending & !(log(u) < x^2 / 2 + d * (1 - v + log(v)))
    end
    # For r < 1, multiply a Gamma(r + 1) draw by U^(1/r).
    boost = rand(rng, Float64, n) .^ inv(r)
    return @. ifelse(valid, d * v * ifelse(r < 1, boost, 1.0) * (1 - p) / p, NaN)
end

# Draw the noise in bulk where a batched sampler already does so.
WrenDists._iid_rand_reactant(rng, d::WrenDists.Exponential, n) =
    rand(rng, WrenDists.BatchedExponential(Fill(d.θ, n)))
WrenDists._iid_rand_reactant(rng, d::WrenDists.LogNormal, n) =
    rand(rng, WrenDists.BatchedLogNormal(Fill(d.μ, n), Fill(d.σ, n)))
WrenDists._iid_rand_reactant(rng, d::WrenDists.Bernoulli, n) =
    rand(rng, WrenDists.BatchedBernoulli(Fill(d.p, n)))
WrenDists._iid_rand_reactant(rng, d::WrenDists.BernoulliLogit, n) =
    rand(rng, WrenDists.BatchedBernoulliLogit(Fill(d.logitp, n)))

# A traced array can hold numbers, but its elements cannot be distribution structs.
WrenDists._mixture_params(x::AbstractVector{<:TracedRNumber}) =
    Reactant.@allowscalar Tuple(x)

function WrenDists._compiled_mixture_logdensityof(d::WrenDists.Mixture, x)
    T = WrenDists.masstype(d, zero(eltype(x)))
    return select(
        WrenDists.checkparams(d),
        () -> _mixture_sum(d, x),
        () -> convert(T, -Inf),
    )
end

function _mixture_sum(d, x)
    # One row per observation and one column per component.
    columns = map(c -> Base.Fix1(WrenDists.logdensityof, c).(x), Tuple(d.components))
    lps = hcat(columns...)
    w = reshape(d.weights, 1, :)
    m = maximum(ifelse.(iszero.(w), oftype.(lps, -Inf), lps); dims=2)
    r = exp.(lps .- m)
    s = sum(w .* ifelse.(isfinite.(r), r, zero.(r)); dims=2)
    return sum(ifelse.(isfinite.(m), m .+ log.(s), m))
end

# A traced index cannot select a Julia distribution. Select between draws instead.
function WrenDists._iid_rand_reactant(source_rng, d::WrenDists.Mixture, n)
    rng = _loop_rng(source_rng)
    u = rand(rng, WrenDists.rngtype(d), n)
    sample(c) = rand(rng, WrenDists.Independent(WrenDists.Repeated(c, (n,))))
    weights = WrenDists._mixture_params(d.weights)
    total = first(weights)
    x = sample(first(d.components))
    for (w, c) in Iterators.drop(zip(weights, d.components), 1)
        x = ifelse.(u .>= total, sample(c), x)
        total += w
    end
    return x
end

function WrenDists.logdensityof(
    d::WrenDists.IndependentArray,
    x::AbstractArray{<:TracedRNumber},
)
    WrenDists._check_size(d, x)
    # Distribution structs cannot be promoted to a traced numeric array by broadcast.
    result = zero(promote_type(eltype(x), eltype(eltype(d.components))))
    Reactant.@allowscalar for i in eachindex(x, d.components)
        result += WrenDists.logdensityof(d.components[i], x[i])
    end
    return result
end

@inline function WrenDists.select(cond::TracedRNumber{Bool}, iftrue, iffalse)
    return ifelse(cond, iftrue(), iffalse())
end

WrenDists.wrappedconditions(::Type{<:TracedRNumber}) = true

# Reactant's min/max tie rules coincide. Opposite maxima split their derivatives instead.
Reactant.@reactant_overlay WrenDists.tdist_lower_scale(a, s) = -max(-s, -a)

function WrenDists.gammap_series_fixed(a::T, x::T) where {T<:TracedRNumber}
    term = one(T)
    total = one(T)
    @trace for n in 1:GAMMAINC_TERMS
        term = term * (x / (a + n))
        total = total + term
    end
    return muladd(a, log(x), -x) - loggamma(a + one(T)) + log(total)
end

function WrenDists.gammaq_cf_fixed(a::T, x::T) where {T<:TracedRNumber}
    F = basefloat(T)
    tiny = convert(T, sqrt(floatmin(F)))
    b = x + one(T) - a
    c = convert(T, inv(sqrt(floatmin(F))))
    d = inv(b)
    h = inv(b)
    two = 2 * one(T)
    @trace for i in 1:GAMMAINC_TERMS
        an = -i * (i - a)
        b = b + two
        d = inv(floortiny(an * d + b, tiny))
        c = floortiny(b + an / c, tiny)
        h = h * (d * c)
    end
    return muladd(a, log(x), -x) - loggamma(a) + log(h)
end

function WrenDists.gammalogquantile_fixed(a::Number, p::TracedRNumber)
    a, p = promote(a, p)
    lower = p <= one(p) / 2
    target = select(lower, () -> log(p), () -> log1p(-p))
    lg = loggamma(a)
    u = gammaquantile_start(a, p)
    @trace for k in 1:GAMMAQUANTILE_STEPS
        u = u - gammaquantile_step(a, lg, u, exp(u), lower, target)
    end
    return u
end

function WrenDists.tdistlowerquantile_fixed(
    ν::Number,
    logp::TracedRNumber,
    logbeta_half::Number,
)
    w = tdistquantile_start(ν, logp)
    @trace for k in 1:TDISTQUANTILE_STEPS
        w = min(w - tdistquantile_step(ν, w, logp, logbeta_half), zero(w))
    end
    return sqrt(ν) * sinh(w)
end

function WrenDists.test_dist_reactant(d, points::AbstractVector)
    d_ra = Reactant.to_rarray(d)
    x_ra = Reactant.to_rarray(first(points); track_numbers=true)
    f = Reactant.@compile WrenDists.logdensityof(d_ra, x_ra)
    for x in points
        x_ra = Reactant.to_rarray(x; track_numbers=true)
        @test Float64(f(d_ra, x_ra)) ≈ WrenDists.logdensityof(d, x)
    end
end

function WrenDists.test_halft_quantile_reactant(d::WrenDists.HalfTDist, us)
    u_ra = Reactant.to_rarray(first(us); track_numbers=true)
    f = Reactant.@compile WrenDists._halft_upper_quantile(d, u_ra)
    for u in us
        u_ra = Reactant.to_rarray(u; track_numbers=true)
        @test Float64(f(d, u_ra)) ≈ WrenDists._halft_upper_quantile(d, u) rtol = 1e-10
    end
end

end

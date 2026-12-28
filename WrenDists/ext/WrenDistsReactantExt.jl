module WrenDistsReactantExt

using WrenDists: WrenDists, GAMMAINC_TERMS, GAMMAQUANTILE_STEPS, TDISTQUANTILE_STEPS
using WrenDists: basefloat, floortiny, select
using WrenDists: gammaquantile_start, gammaquantile_step
using WrenDists: tdistquantile_start, tdistquantile_step
using Reactant: Reactant, TracedRNumber, TracedRArray, @trace
using SpecialFunctions: SpecialFunctions, loggamma
using Test

WrenDists.basefloat(::Type{TracedRNumber{T}}) where {T} = WrenDists.basefloat(T)

function WrenDists._iid_rand_reactant(rng, d, n)
    T = eltype(d)
    x = zeros(T <: TracedRNumber ? T : TracedRNumber{T}, n)
    iszero(n) && return x
    # We need the calls to `rand(rng, d)` in the loop below to advance the state of the
    # `rng`. This can only happen if `rng isa ReactantRNG`, so we need to wrap it here.
    if !(rng isa Reactant.ReactantRNG)
        rng = Reactant.ReactantRNG(rand(rng, UInt64, 2))
    end
    # track_numbers=false ensures that fixed parameters such as a Binomial trial count
    # are static
    Reactant.@allowscalar @trace track_numbers=false for i in 1:n
        x[i] = rand(rng, d)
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

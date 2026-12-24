module WrenOptDistributionsExt

import Distributions as D
import WrenCore
import WrenOpt
import WrenOpt: convertible
import WrenDists as WD

const Gaussian = Union{D.Normal,D.LogNormal}
const LocationScale = Union{Gaussian,D.Cauchy,D.Laplace}
const Continuous = Union{LocationScale,D.Exponential,D.Gamma,D.Beta}
const Counts = Union{D.Binomial,D.Geometric,D.NegativeBinomial}
const Supported = Union{Continuous,Counts,D.Bernoulli,D.Poisson,D.Categorical}

WrenOpt.scalar_prior(d::D.UnivariateDistribution) =
    parentmodule(typeof(d)) === D &&
    isbits(d) &&
    all(t -> t <: WrenOpt.DataNumber, fieldtypes(typeof(d)))

# Only these families have matching parameter order. Use the actual parameters
# after construction, since e.g. Beta(a) expands to Beta(a, a).
WrenOpt.native_family(::Type{<:D.Normal}) = WD.Normal
WrenOpt.native_family(::Type{<:D.LogNormal}) = WD.LogNormal
WrenOpt.native_family(::Type{<:D.Cauchy}) = WD.Cauchy
WrenOpt.native_family(::Type{<:D.Laplace}) = WD.Laplace
WrenOpt.native_family(::Type{<:D.Exponential}) = WD.Exponential
WrenOpt.native_family(::Type{<:D.Gamma}) = WD.Gamma
WrenOpt.native_family(::Type{<:D.Beta}) = WD.Beta
WrenOpt.native_family(::Type{<:D.Poisson}) = WD.Poisson
WrenOpt.native_family(::Type{<:D.Binomial}) = WD.Binomial
WrenOpt.native_family(::Type{<:D.Geometric}) = WD.Geometric
WrenOpt.native_family(::Type{<:D.NegativeBinomial}) = WD.NegativeBinomial
WrenOpt.native_family(::Type{<:D.Bernoulli}) = WD.Bernoulli
WrenOpt.native_family(::Type{<:D.Categorical}) = WD.Categorical

# Preserve the constructor and its parameter checks. In particular, Distributions
# allows a point mass at zero scale, where a Gaussian residual sum is insufficient.
# The vector density can square residuals before dividing by σ². Allow
# headroom for the sum even at the largest possible array length.
const LOCATION_LIMIT = sqrt(floatmax(Float64) / typemax(Int)) / 2
regular_scale(σ) = sqrt(floatmin(Float64)) <= σ <= sqrt(floatmax(Float64))
convertible(d::Union{D.Normal{Float64},D.LogNormal{Float64}}) =
    abs(d.μ) <= LOCATION_LIMIT && regular_scale(d.σ)
convertible(d::D.Exponential{Float64}) = isfinite(d.θ) && isfinite(inv(d.θ)) && d.θ > 0
convertible(d::D.Cauchy{Float64}) = isfinite(d.μ) && 0 < d.σ < Inf
convertible(d::D.Laplace{Float64}) =
    abs(d.μ) <= LOCATION_LIMIT && 0 < d.θ <= floatmax(Float64)/2
# Large shapes magnify cancellation between log normalizers and data terms.
convertible(d::D.Gamma{Float64}) =
    0 < d.α <= 10_000 && 0 < d.θ <= inv(sqrt(floatmin(Float64)))
convertible(d::D.Beta{Float64}) = 0 < d.α <= 10_000 && 0 < d.β <= 10_000
convertible(d::D.Categorical{Float64}) = D.probs(d) isa Union{Vector,WrenOpt.SVector}
convertible(d::D.Poisson{Float64}) = isfinite(d.λ) && d.λ > 0

# At a boundary, keep the source package's conventions for zero counts.
convertible(d::Union{D.Binomial{Float64},D.Geometric{Float64}}) = 0 < d.p < 1
convertible(d::D.NegativeBinomial{Float64}) = 0 < d.p < 1 && 0 < d.r <= 10_000

function WrenOpt.summarize(T::Type{<:Counts}, y, parameter; aggressive=false)
    y isa Array{Int} && all(WrenOpt.valid_count, y) || return nothing
    if T <: D.Binomial
        # The log-gamma difference loses precision at very large trial counts.
        parameter isa Int && 0 <= parameter <= 10_000 || return nothing
    elseif T <: D.NegativeBinomial
        parameter isa Real && !(0 < parameter <= 10_000) && return nothing
        # The source logbeta uses k + 1 in integer arithmetic.
        typemax(Int) in y && return nothing
    end
    stats = WrenOpt.summarize(WrenOpt.native_family(T), y, parameter)
    if T <: D.Geometric && stats !== nothing
        # Versions differ in their definition of zero failures at p = 1.
        return (; stats..., singular=any(iszero, y) && isnan(D.logpdf(D.Geometric(1.0), 0)))
    end
    return stats
end

# Factor the component normalizers out of the observation loop. A table
# of frequencies also avoids revisiting repeated measurements.
function WrenOpt.literal_distribution(scope, ::Type{D.MixtureModel}, call)
    length(call.args) in (2, 3) || return false
    components = call.args[2]
    WrenOpt.isexpr(components, :vect) && !isempty(components.args) || return false
    all(components.args) do c
        WrenOpt.isexpr(c, :call) &&
            WrenOpt.binding(scope, first(c.args)) === D.Normal &&
            WrenOpt.simple_argument(c)
    end || return false
    length(call.args) == 2 && return true
    p = last(call.args)
    return p isa Symbol ||
           (WrenOpt.isexpr(p, :vect) && all(WrenOpt.simple_argument, p.args))
end
function WrenOpt.summarize(::Type{D.MixtureModel}, y, _; aggressive=false)
    y isa Vector{Float64} && all(v -> abs(v) <= LOCATION_LIMIT, y) || return nothing
    table = WrenOpt.distinct_values(y)
    table === nothing && return (; y, count=nothing)
    values, index = table
    count = zeros(Int, length(values))
    for j in index
        count[j] += 1
    end
    return (; y=values, count)
end

regular_mixture(d) = false
function regular_mixture(
    d::D.MixtureModel{D.Univariate,D.Continuous,D.Normal{Float64},<:D.Categorical{Float64}},
)
    return all(convertible, D.components(d)) && all(>(0), D.probs(d))
end

function WrenOpt.summary_plan(scope, ::Type{D.MixtureModel}, rhs, stats)
    return (; value=WrenOpt.summary_expr(rhs, stats), guard=:($regular_mixture($rhs)))
end

function component_term(d, p)
    return (; d.μ, d.σ, base=log(p)+D.logpdf(d, d.μ))
end
@inline component_score(c, x) = c.base - abs2((x-c.μ)/c.σ)/2
@inline function combine(a, b)
    # Both terms can be -Inf far into the tails.
    isinf(a) && return b
    isinf(b) && return a
    return a > b ? a + log1p(exp(b-a)) : b + log1p(exp(a-b))
end
function WrenOpt.score(d::D.MixtureModel, s)
    components, p = D.components(d), D.probs(d)
    if length(p) == 2
        a = component_term(components[1], p[1])
        b = component_term(components[2], p[2])
        return sum(eachindex(s.y)) do i
            v = combine(component_score(a, s.y[i]), component_score(b, s.y[i]))
            s.count === nothing ? v : s.count[i]*v
        end
    end
    terms = map(component_term, components, p)
    return sum(eachindex(s.y)) do i
        x = s.y[i]
        value = component_score(first(terms), x)
        for k in 2:length(terms)
            value = combine(value, component_score(terms[k], x))
        end
        s.count === nothing ? value : s.count[i]*value
    end
end

# Only whole arrays reach the guarded shared-parameter score. Grouped views
# must keep their original elementwise methods.
function WrenOpt.summarize(T::Type{<:Continuous}, y, parameter; aggressive=false)
    y isa Array{Float64} || return nothing
    # Distributions takes log(x/θ) for Gamma. Avoid a change of support
    # from underflow of the ratio. Laplace sums distances before scaling.
    if T <: D.Gamma
        smallest = minimum(y)
        smallest < sqrt(floatmin(Float64)) && return nothing
    end
    T <: D.Laplace && maximum(abs, y) > LOCATION_LIMIT && return nothing
    # A proposal can switch to the original score, so keep its constants.
    stats = WrenOpt.summarize(WrenOpt.native_family(T), y, parameter)
    stats === nothing && return nothing
    T <: D.Gamma && return (; stats..., smallest)
    T <: Gaussian &&
        abs(stats.origin) + abs(stats.offset) + stats.residual > LOCATION_LIMIT &&
        return nothing
    return stats
end
function WrenOpt.summarize(::Type{<:D.Poisson}, y, rate; aggressive=false)
    y isa Array{<:Union{Float64,Int}} || return nothing
    # Keep Distributions' subtraction when its rounding matters near the mode.
    hi = maximum(y)
    hi >= 0 && hi * log1p(hi) <= inv(sqrt(eps(Float64))) || return nothing
    return WrenOpt.summarize(WD.Poisson, y)
end
function WrenOpt.summarize(::Type{<:D.Categorical}, y, p; aggressive=false)
    y isa Array{Int} || return nothing
    return WrenOpt.summarize(WD.Categorical, y)
end
function WrenOpt.summarize(::Type{<:D.Bernoulli}, y, p; aggressive=false)
    y isa Union{Array,BitArray} || return nothing
    return WrenOpt.summarize(WD.Bernoulli, y)
end

# Distributions constructors expect Real. Build a WrenDists distribution
# directly on traced numbers only for scales and shapes of known support.
function positive(scope, x)
    value = WrenOpt.fixed(scope, x)
    value === nothing ||
        return value isa Union{Int,Float64} && WrenOpt.positive_scale(value)
    x isa Symbol && !haskey(scope.conditioned, x) || return false
    prior = get(scope.samples, x, nothing)
    prior isa WrenOpt.Sample && WrenOpt.parameter_shape(scope, x) == () || return false
    T = WrenOpt.native_family(WrenOpt.distribution(scope, prior.rhs))
    return T isa Type && T <: Union{WD.PositiveUnivariateDist,WD.Beta}
end

function can_trace(scope, T, rhs)
    T isa UnionAll && !(T <: D.Categorical) || return false
    if T <: Counts
        length(rhs.args) == (T === D.Geometric ? 2 : 3) || return false
        p = last(rhs.args)
        p isa Symbol || return false
        prior = get(scope.samples, p, nothing)
        prior isa WrenOpt.Sample &&
        !haskey(scope.conditioned, p) &&
        WrenOpt.parameter_shape(scope, p) == () &&
        WrenOpt.distribution(scope, prior.rhs) === WD.Beta || return false
        return T !== D.NegativeBinomial || positive(scope, rhs.args[2])
    end
    params = Iterators.drop(rhs.args, T <: LocationScale ? 2 : 1)
    return all(x -> positive(scope, x), params)
end

function WrenOpt.native_distribution(d::Union{Continuous,Counts,D.Poisson})
    return WrenOpt.native_family(typeof(d))(D.params(d)...)
end
WrenOpt.native_distribution(d::D.Categorical{Float64}) = WD.Categorical(D.probs(d))

function converted(trace, T, args...)
    if trace && WD.within_compile() && !(args isa Tuple{Vararg{Real}})
        T === D.Beta && length(args) == 1 && return WD.Beta(only(args), only(args))
        return WrenOpt.native_family(T)(args...)
    end
    d = T(args...)
    return convertible(d) ? WrenOpt.native_distribution(d) : d
end

function WrenOpt.summary_plan(scope, T::Type{<:Supported}, rhs, stats)
    if T <: D.Bernoulli
        return (;
            value=WrenOpt.summary_expr(rhs, stats),
            guard=:($rhs isa $(D.Bernoulli{Float64})),
        )
    end
    law = :($converted($(can_trace(scope, T, rhs)), $(rhs.args...)))
    value = :($converted_score($law, $(QuoteNode(stats))))
    return (; value, guard=:($law isa $(WD.WrenDist)))
end

# A traced scale can round to zero even with a strictly positive prior.
# Select the point-mass score without branching on a traced value.
point_mass(value, σ, exact) = ifelse(iszero(σ), ifelse(exact, Inf, -Inf), value)
function converted_score(d, s)
    value = WrenOpt.score(d, s)
    if WD.within_compile()
        if d isa Union{WD.Normal,WD.LogNormal}
            exact = iszero(s.residual) & (d.μ == s.origin)
            return point_mass(value, d.σ, exact)
        elseif d isa WD.Geometric
            return ifelse(isone(d.p) & s.singular, NaN, value)
        elseif d isa WD.NegativeBinomial
            return ifelse((d.r > 0) & (d.p > 0), value, -Inf)
        elseif d isa WD.Gamma
            # The smallest observation is the first ratio to underflow.
            lost = iszero(s.smallest / d.θ) & (d.α != 1)
            return ifelse(lost, ifelse(d.α > 1, -Inf, Inf), value)
        end
    end
    return value
end

# Use the original mass function for each present outcome. Distributions rounds
# the complement before taking its logarithm.
function WrenOpt.score(d::D.Bernoulli, s)
    yes = iszero(s.yes) ? zero(d.p) : s.yes * D.logpdf(d, one(s.z))
    no = iszero(s.no) ? zero(d.p) : s.no * D.logpdf(d, s.z)
    return yes + no
end

# Draws and custom accumulators still see the source distribution. A vector
# supplies the value and its original Plaice transform, so only the score changes.
struct VectorLaw{R}
    rhs::R
    trace::Bool
end
function WrenCore.emit_model_expr(law::VectorLaw, accs, conditioned, source, space, ctx)
    rhs = WrenCore.emit_model_expr(law.rhs, accs, conditioned, source, space, ctx)
    return :(
        $source isa $(WrenCore.FromVector) ? $converted($(law.trace), $(rhs.args...)) :
        $rhs
    )
end

function convert_prior(scope, site)
    T = WrenOpt.distribution(scope, site.rhs)
    T isa UnionAll && T <: Union{LocationScale,D.Exponential} || return site
    return WrenCore._with_rhs(site, VectorLaw(site.rhs, can_trace(scope, T, site.rhs)))
end

function converted_regression(s, β, intercept, σ)
    WD.within_compile() || return WrenOpt.regression_score(s, β, intercept, σ)
    width = ifelse(iszero(σ), one(σ), σ)
    ss = WrenOpt.regression_residual(s, β, intercept, width)
    value = s.n * WrenCore.logdensityof(WD.Normal(zero(ss), width), zero(ss)) - ss/2
    return point_mass(value, σ, iszero(ss))
end

# Reuse the native design reduction. A varying scale must pass the same
# constructor checks as the original and a zero scale needs the point mass.
function WrenOpt.regression(scope, T::Type{<:Gaussian}, assigned, rhs, idx, y)
    T in (D.Normal, D.LogNormal) && y isa Vector{Float64} && length(rhs.args) in (2, 3) ||
        return nothing
    T === D.Normal && maximum(abs, y) > LOCATION_LIMIT && return nothing
    σ = length(rhs.args) == 3 ? last(rhs.args) : 1.0
    σ === idx && return nothing
    scale = WrenOpt.fixed(scope, σ)
    if scale === nothing
        # A guard on a removed assignment could run before σ is bound.
        assigned === nothing || return nothing
        σ isa Symbol && WrenOpt.parameter_shape(scope, σ) == () || return nothing
        T <: D.LogNormal && scope.drop_constants && return nothing
    else
        scale isa Union{Int,Float64} && regular_scale(scale) || return nothing
    end
    plan = WrenOpt.regression(
        scope,
        WrenOpt.native_family(T),
        assigned,
        rhs,
        idx,
        y;
        kernel=converted_regression,
    )
    (plan === nothing || scale !== nothing) && return plan
    guard = :($σ isa $Float64 && $regular_scale($σ))
    positive(scope, σ) && (guard = :($(WD.within_compile)() || $guard))
    return (; plan.value, guard=:($guard && $(plan.guard)))
end

end

module WrenOptDistributionsExt

import Distributions as D
import WrenOpt
import WrenDists as WD

const Supported = Union{D.Normal,D.Bernoulli,D.Poisson}

WrenOpt.scalar_prior(d::D.UnivariateDistribution) =
    parentmodule(typeof(d)) === D &&
    isbits(d) &&
    all(t -> t <: WrenOpt.DataNumber, fieldtypes(typeof(d)))

WrenOpt.has_summary(::Type{<:Supported}) = true

# Preserve the constructor and its parameter checks. In particular, Distributions
# allows a point mass at zero scale, where a Gaussian residual sum is insufficient.
WrenOpt.summary_guard(::Type{<:Supported}, rhs) = :($regular($rhs))
regular(d) = false
# The vector density can square residuals before dividing by σ². Allow
# headroom for the sum even at the largest possible array length.
const LOCATION_LIMIT = sqrt(floatmax(Float64) / typemax(Int)) / 2
regular(d::D.Normal{Float64}) =
    abs(d.μ) <= LOCATION_LIMIT && sqrt(floatmin(Float64)) <= d.σ <= sqrt(floatmax(Float64))
regular(d::D.Bernoulli{Float64}) = true
regular(d::D.Poisson{Float64}) = isfinite(d.λ) && d.λ > 0

# Only whole arrays reach the guarded shared-parameter score. Grouped views
# must keep their original elementwise methods.
function WrenOpt.summarize(::Type{<:D.Normal}, y, scale; aggressive=false)
    y isa Array{Float64} || return nothing
    stats = WrenOpt.summarize(WD.Normal, y)
    stats === nothing && return nothing
    abs(stats.origin) + abs(stats.offset) + stats.residual <= LOCATION_LIMIT ||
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
function WrenOpt.summarize(::Type{<:D.Bernoulli}, y, p; aggressive=false)
    y isa Union{Array,BitArray} || return nothing
    return WrenOpt.summarize(WD.Bernoulli, y)
end

WrenOpt.score(d::D.Normal, s) = WrenOpt.score(WD.Normal(D.params(d)...), s)
WrenOpt.score(d::D.Poisson, s) = WrenOpt.score(WD.Poisson(d.λ), s)

# Use the original mass function for each present outcome. Distributions rounds
# the complement before taking its logarithm.
function WrenOpt.score(d::D.Bernoulli, s)
    yes = iszero(s.yes) ? zero(d.p) : s.yes * D.logpdf(d, one(s.z))
    no = iszero(s.no) ? zero(d.p) : s.no * D.logpdf(d, s.z)
    return yes + no
end

end

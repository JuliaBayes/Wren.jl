module WrenOptDelaysExt

import ComposableRecurrences as CR
using CensoredDistributions: primary_censored
using Distributions: Gamma, LogNormal, Weibull, Exponential, Uniform, cdf
using WrenOpt: WrenOpt, WrenExpr, unit_masses, isexpr, positional_call

function WrenOpt.native_operation(::typeof(CR.delay_masses), scope, expr)
    positional_call(expr, 2) || return expr
    isexpr(expr.args[2], :tuple) && return expr
    return WrenExpr(:call, Any[unit_masses, expr.args...])
end

# Double interval censoring first adds a uniform offset, then bins the
# result. Adjacent bins share a boundary. Keep the original censoring law
# and compute its CDF once per boundary, starting at zero on this support.
const Delay = Union{Gamma{Float64},LogNormal{Float64},Weibull{Float64},Exponential{Float64}}
function WrenOpt.unit_masses(f::typeof(CR.delay_masses), d::Delay, n::Int)
    n > 1 || return f(d, n)
    primary = primary_censored(d, Uniform(0.0, 1.0))
    out = Vector{Float64}(undef, n)
    previous = 0.0
    for i in eachindex(out)
        p = cdf(primary, Float64(i))
        out[i] = max(p - previous, 0.0)
        previous = p
    end
    return out
end

end

module WrenOptRecurrencesExt

import ComposableRecurrences as CR
using LinearAlgebra: I, UniformScaling
using WrenOpt: WrenOpt, WrenExpr, binding, isexpr, positional_call

function WrenOpt.native_operation(::typeof(CR.growth), scope, expr)
    positional_call(expr, 2) || return expr
    return WrenExpr(:call, Any[growth, expr.args...])
end

# Independent strata solve separate scalar equations. For one stratum,
# use the same solver with a scalar gain and restore the vector of rates.
growth(f, r, gain) = f(r, gain)
function growth(
    f::typeof(CR.growth),
    r::CR.Recurrence{Vector{Float64},UniformScaling{Int}},
    gain::CR.PerStratum{Vector{Float64}},
)
    length(gain.x) == 1 && r.coupling == I || return f(r, gain)
    result = f(r, only(gain.x))
    return (; rate=[result.rate], profile=result.profile)
end

# A transposed convolution of ones reads a shrinking prefix of the kernel.
# The input and the convolution's working arrays need never be materialized.
function WrenOpt.native_operation(::Nothing, scope, expr)
    length(expr.args) == 2 || return expr
    op, x = expr.args
    isexpr(op, Symbol("'"), 1) && positional_call(x, 2) || return expr
    c = only(op.args)
    positional_call(c, 1) &&
    binding(scope, first(c.args)) === CR.Convolution &&
    binding(scope, first(x.args)) === ones || return expr
    return WrenExpr(:call, Any[window_mass, c, x.args...])
end

window_mass(c, f, rows, days) = c'(f(rows, days))
function window_mass(
    c::CR.Convolution{Vector{Float64}},
    f::typeof(ones),
    rows::Int,
    days::Int,
)
    rows > 0 && days > 0 && !isempty(c.kernel) || return c'(f(rows, days))
    # Match the lag order even when a later branch tests the returned mass.
    sums = accumulate(+, c.kernel; init=0.0)
    out = Matrix{Float64}(undef, rows, days)
    for t in 1:days
        mass = sums[min(days - t + 1, length(sums))]
        for i in 1:rows
            out[i, t] = mass
        end
    end
    return out
end

end

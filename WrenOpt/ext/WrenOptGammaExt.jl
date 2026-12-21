module WrenOptGammaExt

import ComposableRecurrences as CR
using Distributions: Gamma, params
using EpiAwareADTools: cdf_ad_safe
using WrenOpt: WrenOpt, WD

# A Gamma CDF is expensive to differentiate. Adjacent uniform windows also
# share the partial first moment M(t) = shape * scale * P(shape+1, t/scale).
# The incomplete gamma recurrence gives both from one AD-aware CDF at t.
function WrenOpt.unit_masses(f::typeof(CR.delay_masses), d::Gamma{Float64}, n::Int)
    n > 1 || return f(d, n)
    a, scale = params(d)
    normalizer = WD.loggamma(a + 1)
    out = Vector{Float64}(undef, n)
    prev_cdf = prev_moment = prev_window = 0.0
    for i in eachindex(out)
        t = Float64(i)
        x = t / scale
        p = cdf_ad_safe(d, t)
        moment = a * scale * (p - exp(a * log(x) - x - normalizer))
        window = clamp(t*p - (t-1)*prev_cdf - (moment - prev_moment), 0.0, 1.0)
        out[i] = max(window - prev_window, 0.0)
        prev_cdf, prev_moment, prev_window = p, moment, window
    end
    return out
end

end

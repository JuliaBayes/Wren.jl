module WrenOptGammaExt

using Distributions: Gamma, params
using EpiAwareADTools: cdf_ad_safe
using WrenOpt: WrenOpt, WD

# A Gamma CDF is expensive to differentiate. Adjacent uniform windows also
# share the partial first moment M(t) = shape * scale * P(shape+1, t/scale).
# The incomplete gamma recurrence gives both from one AD-aware CDF at t.
function WrenOpt.delay_moments(d::Gamma{Float64})
    a, scale = params(d)
    normalizer = WD.loggamma(a + 1)
    return function (t)
        x = t / scale
        p = cdf_ad_safe(d, t)
        moment = a * scale * (p - exp(a * log(x) - x - normalizer))
        return p, moment
    end
end

end

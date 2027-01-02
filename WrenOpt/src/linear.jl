# A Gaussian random walk has a dense marginal covariance. Its innovations
# give the same determinant and quadratic form in a single forward pass.
function walk_update(scope, prior, steps, y, r)
    x = prior.site.lhs
    q = nothing
    if steps !== x
        isexpr(steps, :call, 3) &&
        first(steps.args) === :.* &&
        binding(scope, :*) === (*) || return nothing
        _, a, b = steps.args
        a === x || b === x || return nothing
        q = a === x ? b : a
    end
    return path_update(scope, prior, q, y, r, nothing)
end

function path_update(scope, prior, multiplier, y, r, feedback)
    prior.D === WD.Normal &&
    prior.shape == size(y) &&
    y isa Vector{Float64} &&
    (r isa Real || sampled_scale(scope, r)) || return nothing
    peak = maximum(abs, y; init=0.0)
    isfinite(peak) || return nothing
    args = prior.rhs.args
    length(args) <= 3 || return nothing
    length(args) > 1 && fixed(scope, args[2]) != 0 && return nothing
    scale = length(args) == 3 ? last(args) : 1.0
    multiplier === nothing || fixed(scope, scale) == 1 || return nothing
    q = multiplier === nothing ? scale : multiplier
    sampled_scale(scope, q) || positive_scale(fixed(scope, q)) || return nothing
    # A prefix sum can reach n times the peak before scaling.
    safe = 4sqrt(floatmin(Float64)) <= peak <= sqrt(floatmax(Float64))/(4*length(y))
    if feedback !== nothing
        score = safe ? ar_evidence : ar_filter
        return (;
            law=:($ARSteps($(QuoteNode(y)), $q, $r, $scale, $feedback)),
            evidence=:($score($(QuoteNode(y)), $q, $r, $feedback)),
        )
    end
    evidence = safe ? walk_evidence : walk_filter
    return (;
        law=:($SmoothedSteps($(QuoteNode(y)), $q, $r, $scale)),
        evidence=:($evidence($(QuoteNode(y)), $q, $r)),
    )
end

# Work at the precision of the readings. For Float32 scales, 1-q/h
# can round to one even when the small difference matters over the path.
walk_scale(q, r) = 1.0*max(q, r)

# The smallest positive Float64 is 2^-1074. Three bands suffice to
# keep the scaled denominator within 2^±360 and its square in range
# during reverse-mode differentiation.
walk_factor(s) = ifelse(s < 0x1p-360, 0x1p720, ifelse(s > 0x1p360, 0x1p-720, 1.0))

# q and r are in units of their maximum. With this choice of h,
# u = (r/h)^2 and v = q/h sum to one. Compute the smaller directly.
function walk_coefficients(q, r)
    h = q/2 + sqrt((q/2)^2 + r^2)
    u, v = (r/h)^2, q/h
    return q > r ? (h, u, 1-u) : (h, 1-v, v)
end

# Let S shift the series down one row. After first differences and
# division by scale*h, the covariance is R*R' - u*v*e₁*e₁' with
# R = I-u*S. The triangular solve has constant coefficients. One
# rank-one correction accounts for the known starting value.
function walk_evidence(y, q, r)
    # Near q = 0 the derivative cancels against the initial correction.
    scale = walk_scale(q, r)
    if WD.within_compile() || q <= sqrt(eps(Float64))*r || walk_factor(scale) != 1
        return walk_filter(y, q, r)
    end
    h, u, v = walk_coefficients(q/scale, r/scale)
    return path_evidence(y, scale, h, u, v, 1.0)
end

function path_evidence(y, scale, h, u, v, ψ)
    n=length(y)
    front = back = ss = zero(h)
    for i in eachindex(y)
        x = y[i]
        d = muladd(-v, back, x)
        ss = muladd(d, d, ss)
        back = muladd(u, back, x)
        front = muladd(u, front, y[n+1-i])
    end
    p = u^n
    a = u*ψ
    t = a*p^2
    ss += u*v/((1+a)*(1+t)) * abs2(front+ψ*p*back)
    logdet = 2n*(log(scale)+log(h)) + log1p((t-a)/(1+a))
    return -(n*WD.log2π + logdet + ((ss/h^2)/scale)/scale)/2
end

# Keep physical scales if division would erase a small innovation.
# An unstable recurrence can amplify it into a large state.
function ar_unit(q, r)
    s=walk_scale(q, r)
    return ifelse(min(q, r)<floatmin(Float64)*s, one(s), s)
end

function ar_filter(y, q, r, a, steps=nothing, widths=nothing, states=nothing)
    unit=ar_unit(q, r)
    factor=walk_factor(unit)
    norm(x) = (x*factor)/(unit*factor)
    q, r=norm(q), norm(r)
    m=w=total=zero(q+r+a)
    for i in eachindex(y)
        p=hypot(q, a*w)
        h=hypot(p, r)
        x=norm(series_entry(y, i))
        δ=x-a*m
        z=(p/h)*(δ/h)
        if steps===nothing
            total+=2log(h)+abs2(δ/h)
        else
            widths[i]=w
            steps[i]=z
        end
        w=min(p, r)*(max(p, r)/h)
        m=ifelse(p>r, x-δ*(r/h)^2, a*m+p*z)
        states===nothing || (states[i]=m)
    end
    return -(total+length(y)*(WD.log2π+2log(unit)))/2
end

# The first row has variance q²+r². Its missing lag leaves the same
# rank-one correction as for a walk, with a different end weight ψ.
function ar_coeff(q, r, a)
    h=(sqrt(q^2+((1+a)*r)^2)+sqrt(q^2+((1-a)*r)^2))/2
    gap=((1-a)*(1+a))/2
    # w=(r/h)² solves (1-w)(1-a²w)=(q/h)². Form both
    # k₀=1-a²w and k=1-w without subtracting nearly equal numbers.
    w=(r/h)^2
    k0=gap+sqrt(gap^2+(a*(q/h))^2)
    k=(q/h)^2/k0
    u, v=k>0.5 ? (a*w, a-a*w) : (a-a*k, a*k)
    return h, u, v, v/k0
end
function ar_evidence(y, q, r, a)
    scale=walk_scale(q, r)
    a=1.0*a
    if WD.within_compile() || q<=cbrt(eps(Float64))*r || walk_factor(scale)!=1 || abs(a)>1
        return ar_filter(y, q, r, a)
    end
    h, u, v, ψ=ar_coeff(q/scale, r/scale, a)
    return path_evidence(y, scale, h, u, v, ψ)
end

struct ARSteps{Q,R,S,A}
    y::Vector{Float64}
    q::Q
    r::R
    scale::S
    a::A
end

# For each observation, orthogonally rotate the old standardized state
# and the innovation into the new standardized state and an independent
# residual. Replay the rotations in reverse to get the conditional path.
function Base.rand(rng::WrenCore.AbstractRNG, d::ARSteps)
    (; y, q, r, a, scale)=d
    iszero(q) && return scale .* randn(rng, length(y))
    steps, widths=similar(y), similar(y)
    # For unstable feedback an ulp in the first innovation grows like
    # a^n on replay. Keep the smoothed states to anchor the replay.
    # This also preserves centered noise if r/q would underflow.
    states=abs(1.0*a)>1 || r<floatmin(Float64)*q ? similar(y) : nothing
    ar_filter(y, q, r, a, steps, widths, states)
    unit=ar_unit(q, r)
    q, r=q/unit, r/unit
    t=randn(rng)
    for i in reverse(eachindex(y))
        c=a*widths[i]
        p=hypot(q, c)
        h=hypot(p, r)
        if states!==nothing
            w=min(p, r)*(max(p, r)/h)
            states[i]=unit*muladd(w, t, states[i])
        end
        z=steps[i]+(r/h)*t
        e=i==1 ? 0.0 : randn(rng)
        steps[i]=scale*muladd(q/p, z, -(c/p)*e)
        t=muladd(c/p, z, (q/p)*e)
    end
    if states!==nothing
        loading=d.q/scale
        prev=0.0
        for i in eachindex(steps)
            pred=a*prev
            recovered=(states[i]-pred)/loading
            # Keep the rotation when subtracting two large states would
            # lose more than half the precision of the innovation.
            if abs(recovered-steps[i])<=sqrt(eps(Float64))*max(scale, abs(steps[i]))
                steps[i]=recovered
            end
            prev=pred+loading*steps[i]
        end
    end
    return steps
end


# Normalize both variances before squaring. The posterior variance after a
# measurement is r² times the Kalman gain, so the carry is dimensionless.
function walk_filter(y, q, r)
    scale = walk_scale(q, r)
    factor = walk_factor(scale)
    normalize(x) = (x*factor)/(scale*factor)
    a, b = abs2(normalize(q)), abs2(normalize(r))
    m, gain, total = zero(a), zero(a), zero(a)
    for i in eachindex(y)
        pred = a + b*gain
        v = pred + b
        gain = pred/v
        x = normalize(series_entry(y, i))
        δ = x - m
        m = ifelse(pred > b, x - (b/v)*δ, m + gain*δ)
        total += log(v) + abs2(δ)/v
    end
    return -(total + length(y)*(WD.log2π + 2log(scale)))/2
end

# This conditional sampler is private to reconstruct. Save filtered means
# and widths only when drawing a path, never during the marginal score.
struct SmoothedSteps{Q,R,S}
    y::Vector{Float64}
    q::Q
    r::R
    scale::S
end
function Base.rand(rng::WrenCore.AbstractRNG, d::SmoothedSteps)
    (; y, q, r, scale) = d
    iszero(q) && return scale .* randn(rng, length(y))
    unit = walk_scale(q, r)
    q, r = q/unit, r/unit
    h, u, v = walk_coefficients(q, r)
    steps, fractions = similar(y), similar(y)
    m, w = 0.0, 0.0
    # After i observations, let s = 1 + u + … + u^(2i-1).
    # The Kalman gain is q²*w, with w = s/(h²*(1+u^(2i+1))).
    # Update the sum by its increment so u near one loses no steps.
    s, den = 0.0, 1+u
    for i in eachindex(y)
        carry = u*den
        inc = (1+u)*muladd(-v, s, 1.0)
        s += inc
        fractions[i] = inc/s
        den = muladd(-u*v, s, 1+u)
        w = s/(h^2*den)
        x = y[i]/unit
        δ = x - m
        steps[i] = q*w*δ
        m = carry < den/2 ? x - (carry/den)*δ : m + q*steps[i]
    end
    # Draw the residuals in reverse time. λ is the ratio of successive
    # sums s[i-1]/s[i]. Store its complement to resolve small steps.
    t = r*sqrt(w)*randn(rng)
    for i in reverse(eachindex(y))
        z = steps[i] + t
        λ = 1 - fractions[i]
        e = i == 1 ? 0.0 : (r/h)*sqrt(λ)*randn(rng)
        step = muladd(muladd(u, fractions[i], v), z, -e)
        steps[i] = scale*step
        t = u*λ > 0.5 ? z - step : muladd(u*λ, z, e)
    end
    return steps
end

# For flat coefficients, integrating out p columns leaves n-p powers of σ
# in the denominator. A flat prior on σ then gives σ² ~ IG((n-p-1)/2, RSS/2).
# Keep σ itself as the Wren site, including the Jacobian of the square.
struct ResidualScale <: WD.PositiveUnivariateDist
    shape::Float64
    scale::Float64
end

function Base.rand(rng::WrenCore.AbstractRNG, d::ResidualScale)
    return sqrt(rand(rng, WD.InverseGamma(d.shape, d.scale)))
end

function WrenCore.logdensityof(d::ResidualScale, σ::Number)
    return WD.select(
        σ > 0,
        () -> logdensityof(WD.InverseGamma(d.shape, d.scale), σ^2) + log(σ) + WD.logtwo,
        () -> oftype(float(σ), -Inf),
    )
end

function linear_fit(X, y)
    n, p = size(X)
    n == length(y) && n > p > 0 && all(isfinite, X) && all(isfinite, y) || return nothing
    A = Matrix{Float64}(undef, n, p + 1)
    # Reverse the coefficient order so the inverse triangular factor, restored
    # to parameter order, is a lower triangular scale for MvNormalScale.
    A[:, 1:p] .= view(X, :, p:-1:1)
    A[:, end] .= y
    R = qr!(A).R
    all(isfinite, R) && rank(R[:, 1:p]; rtol=n*eps()) == p || return nothing
    U = UpperTriangular(R[1:p, 1:p])
    μ = reverse(U \ R[1:p, end])
    L = reverse(Matrix(inv(U)); dims=(1, 2))
    L .*= transpose(sign.(diag(L)))
    all(isfinite, L) && all(isfinite, μ) || return nothing
    return (; μ, L, df=n-p, residual=abs(R[end, end]), logdet=sum(log, diag(L)))
end

function linear_evidence(σ, s)
    return s.logdet - s.df * (log(σ) + WD.log2π / 2) - abs2(s.residual / σ) / 2
end

function linear_conditional(σ, s)
    return WD.MvNormalScale(s.μ, σ .* s.L)
end

function residual_scale(s, y)
    # If y lies in the column space, the apparent residual can be QR roundoff.
    s.df > 1 && s.residual > length(y) * eps() * sqrt(sum(x -> abs2(Float64(x)), y)) ||
        return nothing
    scale = abs2(s.residual) / 2
    isfinite(scale) && scale > 0 || return nothing
    return ResidualScale((s.df - 1) / 2, scale)
end

# An iid Normal prior stays independent under the right singular vectors.
# Rotate once. Only the singular values and projected data enter the score.
function normal_design(X, y, d, σ)
    n, p = size(X)
    n == length(y) && n >= p > 0 && all(isfinite, X) && all(isfinite, y) || return nothing
    U, scales, V = svd(X)
    data = U' * y
    residual = n == p ? 0.0 : sqrt(sum(abs2, y - U * data))
    weights = vec(sum(V; dims=1))
    s = (; scales, weights, data, residual, df=n-p)
    if d isa WD.Normal && σ isa Real
        law = design_conditional(d, σ, s, V)
        return (; law=QuoteNode(law), evidence=design_evidence(d, σ, s))
    end
    prior = d isa Expr ? d : QuoteNode(d)
    return (;
        law=:($design_conditional($prior, $σ, $(QuoteNode(s)), $(QuoteNode(V)))),
        evidence=:($design_evidence($prior, $σ, $(QuoteNode(s)))),
    )
end

function design_evidence(d, σ, s)
    value = -s.df * (log(σ) + WD.log2π / 2) - abs2(s.residual / σ) / 2
    term(y, w, a) = logdensityof(WD.Normal(d.μ * w * a, hypot(d.σ * a, σ)), y)
    if WD.within_compile()
        return value + sum(term.(s.data, s.weights, s.scales))
    end
    for i in eachindex(s.data)
        value += term(s.data[i], s.weights[i], s.scales[i])
    end
    return value
end

function design_conditional(d, σ, s, V)
    laws = map(eachindex(s.data)) do i
        prior = WD.Normal(d.μ * s.weights[i], d.σ)
        normal_step(prior, s.data[i], σ, s.scales[i], 0.0)
    end
    # Retrangularize the rotated scale without forming the covariance.
    R = qr!(getproperty.(laws, :σ) .* transpose(V)).R
    L = permutedims(R) .* transpose(sign.(diag(R)))
    return WD.MvNormalScale(V * getproperty.(laws, :μ), L)
end

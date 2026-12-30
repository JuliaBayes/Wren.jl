# At a fixed moving-average coefficient the innovations form a regression
# in the intercept and autoregressive coefficient. Bound a short interval
# of coefficients with one regression and correct against the exact path.
struct ARMADrawPlan{O,S,P} <: JointProposal
    order::O
    sites::S
    plan::P
end

function arma_draw_plan(model)
    terms=normal_series(model)
    terms===nothing && return nothing
    (; scope, stmts, prefix, loop, path)=terms
    length(prefix)==4 || return nothing
    (; args, newstep, init, t, data, name, T)=path
    names=Tuple(s.lhs for s in prefix)
    allunique(names) && all(
        x->x!==t &&
           x!==loop.idx &&
           scope.writes[x]==1 &&
           !haskey(scope.args, x) &&
           !haskey(scope.conditioned, x),
        names,
    ) || return nothing
    T === Float64 ||
        binding(scope, T)===Float64 ||
        (calls(scope, T, typeof, 1) && last(T.args) in names) ||
        return nothing
    # y[t] = μ + ϕ*y[t-1] + θ*(y[t-1] - prediction[t-1]) + error[t].
    calls(scope, newstep, +, 3) || return nothing
    _, μ, ar, ma=newstep.args
    calls(scope, ar, *, 2) && calls(scope, ma, *, 2) || return nothing
    σ=args[3]
    ϕ, θ=ar.args[2], ma.args[2]
    allunique((μ, ϕ, θ, σ)) && all(x->x in names, (μ, ϕ, θ, σ)) || return nothing
    lag=last(ar.args)
    isexpr(lag, :ref, 2) &&
    first(lag.args)===data &&
    lag_index(scope, last(lag.args), t, 1) || return nothing
    innovation=last(ma.args)
    calls(scope, innovation, -, 2) &&
    innovation.args[2]==lag &&
    last(innovation.args)===name || return nothing
    start=syntax(last(stmts[init].args))
    product=start!==μ
    if product
        calls(scope, start, +, 2) && start.args[2]===μ || return nothing
        term=last(start.args)
        calls(scope, term, *, 2) && term.args[2]===ϕ && last(term.args)===μ ||
            return nothing
    end
    laws=map((μ, ϕ, θ, σ)) do x
        prior=site_call(scope, prefix[findfirst(==(x), names)]; inference=true)
        prior!==nothing &&
        prior.shape==() &&
        prior.D in (WD.Normal, WD.HalfCauchy, WD.HalfNormal) || return nothing
        return prior_law(scope, prior)
    end
    level, ar_law, ma_law, noise=laws
    all(d -> d isa WD.Normal && WD.rngtype(d)===Float64, (level, ar_law, ma_law)) ||
        return nothing
    noise isa Union{WD.HalfNormal,WD.HalfCauchy} &&
    iszero(noise.μ) &&
    positive_scale(noise.σ) &&
    WD.rngtype(noise)===Float64 || return nothing
    y=loop.y
    6<=length(y)<=1024 || return nothing
    # The batched source sums squares before dividing by σ². Leave room
    # to replay those scores even if a scalar likelihood would be finite.
    if last(stmts) isa Batch
        sqrt(floatmin(Float64)/eps()) < maximum(abs, y) < sqrt(floatmax(Float64)*eps()) ||
            return nothing
    end
    p=arma_plan(y, product, level, ar_law, ma_law, noise)
    p===nothing && return nothing
    return ARMADrawPlan(Val(names), Val((μ, ϕ, θ, σ)), p)
end

function propose(rng, m::ARMADrawPlan)
    for _ in 1:10000
        draw=arma_attempt(rng, m.plan)
        draw===nothing || return ordered_draw(m.order, named_draw(m.sites, draw...))
    end
    error("ARMA proposal failed to accept a draw")
end

function arma_residual(y, r, mu, phi, product)
    e = y[1] - (mu + product*phi*mu)
    s = e^2
    for i in 2:length(y)
        e = y[i] - (mu + phi*y[i-1] + r*e)
        s += e^2
    end
    return s
end

# Project out q_i=(-r)^(i-1). The remainder is the GLS quadratic of rows
# 2:n. Its missing term is D*(A-B*phi-(C+phi)*mu)^2. Only compute the
# full cross products for the bin midpoints, not for individual proposals.
function arma_factors(y, r, ::Val{full}) where {full}
    q = D = 1.0
    z = x = b = qz = qx = qb = 0.0
    zz = zx = zb = xx = xb = bb = 0.0
    for i in 2:length(y)
        q *= -r
        z = y[i] - r*z
        x = 1 - r*x
        b = y[i-1] - r*b
        D += q*q
        qz += q*z
        qx += q*x
        qb += q*b
        if full
            zz += z*z
            zx += z*x
            zb += z*b
            xx += x*x
            xb += x*b
            bb += b*b
        end
    end
    first = (; D, A=y[1]+qz/D, B=qb/D, C=1+qx/D)
    full || return first
    return (;
        first...,
        u=xx-qx^2/D,
        w=xb-qx*qb/D,
        v=bb-qb^2/D,
        d=zx-qz*qx/D,
        e=zb-qz*qb/D,
        t=zz-qz^2/D,
    )
end

# D F^2 >= 2 lambda F - lambda^2/D. Because F is bilinear the result
# remains a Gaussian regression. One Newton step tightens this global
# inequality. Use the original projection if the step loses definiteness.
function arma_tangent(f, lambda)
    (; u, v, w, d, e, t, D, A, B, C) = f
    w -= lambda
    d += lambda*C
    e += lambda*B
    g = v - w^2/u
    phi = (e-w*d/u)/g
    mu = (d-w*phi)/u
    S = t+2lambda*A-lambda^2/D-mu*d-phi*e
    return (; u, g, k=w/u, mu, phi, S, lambda)
end
function arma_cell(p, j)
    (; y, N, n, product) = p
    h = (n-3)/2
    m = (j+0.5)/N
    f = arma_factors(y, m, Val(true))
    (; A, B, C, D) = f
    if product
        fit = arma_tangent(f, 0.0)
        b = C+fit.phi
        λ = (A-B*fit.phi-b*fit.mu)/(1/D+b^2/fit.u+(B+fit.mu-fit.k*b)^2/fit.g)
        candidate = arma_tangent(f, λ)
        if candidate.g>0 && candidate.S>0 && isfinite(candidate.S)
            fit = candidate
        end
    else
        # The initial prediction μ makes the full residual quadratic.
        fit = arma_tangent(
            (;
                f...,
                u=f.u+D*C^2,
                w=f.w+D*B*C,
                v=f.v+D*B^2,
                d=f.d+D*A*C,
                e=f.e+D*A*B,
                t=f.t+D*A^2,
            ),
            0.0,
        )
    end
    # A small residual from subtracting nearly equal cross products
    # need not give a lower quadratic in machine arithmetic.
    fit.u>0 && fit.g>1e-6*f.v && fit.S>1e-5*f.t || return nothing
    # L_r=I+r*shift. Norm(L_m^-1 L_r) <= 1+|r-m|*min(n,1/(1-|m|)).
    c = (1-1e-7)*inv(1+min(n, inv(1-abs(m)))/(2N))^2
    u, g, S = c*fit.u, c*fit.g, c*fit.S
    law=p.ma
    peak=clamp(law.μ, j/N, (j+1)/N)
    inside=arma_normal(law, peak)
    a, b=minmax(abs(j/N), abs((j+1)/N))
    outside=arma_outside(law, sign(m), a, b)
    # For -1 <= r <= 0, C>=1. For 0 <= r <= 1, C>=1/2 by the geometric sum.
    gap = product*fit.phi + (j<0 ? 1.0 : 0.5)
    delta = product ? max(0.5, 0.75gap) : gap
    Z = S+g*max(0.0, gap-delta)^2
    far = (1-1/n)*max(0.0, log(sqrt(u)/delta))
    # Integrating only mu leaves one more half power in the inverse gamma.
    near = log(2n*delta)+log(g/(π*Z))/2-h*log(Z/S)+WD.loggamma(h+0.5)-WD.loggamma(h)
    base = -log(u*g)/2-h*log(S)
    logs = (base+inside, base+outside+far, base+outside+far+near)
    all(isfinite, logs) || return nothing
    cell=(; j, u, g, S, fit.k, fit.mu, fit.phi, Z, delta, inside, outside, far, logs)
    return (;
        cell,
        floor=arma_floor(cell, f, p, c, fit.lambda),
        sensitive=arma_sensitive(p, cell, f, m),
    )
end

arma_normal(d, x) = -((x-d.μ)/d.σ)^2/2

# Maximize the prior times |dθ/dr| on the reflected interval.
# The critical point solves θ(θ−mean)=2*sd².
function arma_outside(d, dir, a, b)
    v=dir*d.μ/2
    s=sqrt(2)*d.σ
    r=hypot(v, s)
    root=v<0 ? s*(s/(r-v)) : v+r
    peak=dir*clamp(root, inv(b), inv(a))
    return arma_normal(d, peak)+2log(abs(peak))
end

# Reflection can amplify one rounding error in the original recurrence
# by more than 1/sqrt(eps()). Bound the posterior mass in that region
# before drawing anything. Keep sampling the entire real line.
function arma_sensitive(p, c, f, m)
    (; n, N, ma, product) = p
    a, b=minmax(abs(c.j/N), abs((c.j+1)/N))
    b=min(b, exp(log(eps())/(2n)))
    a>=b && return -Inf
    # On a cell, each weight in A,B,C is bounded in derivative by
    # i*|r|^(i-1). Sum this geometric derivative bound over all lags.
    z=max(abs(c.j), abs(c.j+1))/N
    H=inv(2N*(1-z)^2)
    R=sqrt(2*c.S/c.g)
    slope=f.C+product*c.phi
    F0=f.A-f.B*c.phi-slope*c.mu
    F1=c.k*slope-f.B-product*c.mu
    low=max(
        0.0,
        abs(F0)-R*abs(F1)-product*abs(c.k)*R^2 - H*(1+abs(c.phi)+R+abs(c.mu)+abs(c.k)*R),
    )
    slope_max=abs(slope)+product*R+H
    d=b^(2n)
    cost=isfinite(H) ? c.u*low^2/(slope_max^2+c.u*d/(1-d)) : 0.0
    # For |φ-φ0| ≤ R the extra square costs at least cost.
    # Otherwise half the φ quadratic contributes at least S.
    gain=min(0.0, (log(2.0)-(n-3)*log1p(min(c.S, cost)/c.S))/2)
    outside=arma_outside(ma, sign(m), a, b)
    far=c.logs[2]+gain
    value=product ? far+WD.log1pexp(c.logs[3]-far) : far
    return value+outside-c.outside
end
function arma_floor(c, f, p, c0, lambda)
    (; n, N)=p
    m = (c.j+0.5)/N
    rmax = max(abs(c.j), abs(c.j+1))/N
    # q=c0*T_m, with Q_m = T_m + D(F-lambda/D)^2.
    # L_r^-1 L_m = I+(m-r)L_r^-1*shift, so Q_r <= M*Q_m.
    M = (1+min(n, inv(1-rmax))/(2N))^2
    h = (n-3)/2
    ev = c.S/(2*(h-1))
    ei = 2h/c.S
    # (mu,phi)|v has covariance v*[a b; b d]. The tangent changes only
    # the off-diagonal entry of the unscaled precision, w -> w-lambda.
    d = inv(c.g)
    b = -c.k*d
    a = inv(c.u)+c.k^2*d
    x = f.C+c.phi
    y = f.B+c.mu
    err = f.A-f.B*c.phi-x*c.mu-lambda/f.D
    # E[(F-lambda/D)^2/v]. The cubic centered moments vanish and
    # E[X^2 Y^2|v] = v^2*(a*d+2b^2). Complete the square for roundoff.
    linear = x^2/c.u+(y-c.k*x)^2/c.g
    quartic = (err-b*ev)^2/ev+err^2*(ei-inv(ev))+ev*(a*d+b^2)
    extra = p.product ? M*f.D*(linear+quartic) : 0.0
    cost = ((M/c0-1)*(c.S*ei+2)+extra)/2
    # Jensen on both Gaussian priors and the scale kernel.
    prior =
        arma_normal(p.level, c.mu) + arma_normal(p.ar, c.phi) -
        ev*(a/p.level.σ/p.level.σ + d/p.ar.σ/p.ar.σ)/2 + noise_kernel(p.noise, sqrt(ev))
    theta = arma_normal(p.ma, m) - inv(24N^2)/p.ma.σ/p.ma.σ - c.inside
    return prior+theta-cost
end

# In the reflected region |θ|>1, r=1/θ and τ=σ|θ|.
# θ² Q(θ) = Q(r) + (θ^(2n)-1)*D*F². Absorb the added square in
# μ|φ,τ using log scales. F can lose its dependence on μ near φ=-C.
# Propose |φ+C| proportional to U^n there to cover the integrable pole.
function arma_reflect(c, n, a, tau, f, b, center, phi, product, logq)
    q = isnothing(logq) ? 0.0 : logq
    lb = log(isnothing(logq) ? abs(b) : c.delta)
    lu = log(c.u)/2
    # d^2 = (exp(2n*a)-1)*D, z = log(|b|*d/sqrt(u)).
    # Keep q/n separate until its cancellation with a has taken place.
    h = (log(f.D)+log(-expm1(-2n*a)))/2
    j = a+q/n
    z = n*j+h+lb-lu
    w = -log1p(exp(-2abs(z)))/2
    ldet = (z>0 ? lu-lb-h-j : (n-1)*j)+w-c.far
    # den = hypot(sqrt(u)/d,b). F/den = (A+B*C)/den - (B+center)*b/den.
    # Neither b nor 1/d needs to be representable as a nonzero Float64.
    lden = max(lu-n*a-h, lb+q)-w
    eta = copysign(exp(min(0.0, z)+w), b)
    K = product ? muladd(f.B, f.C, f.A) : muladd(-f.B, phi, f.A)
    scaled = iszero(K) ? 0.0 : copysign(exp(log(abs(K))-lden), K)
    xi = muladd(-eta, (product ? f.B : 0.0)+center, scaled)
    logratio = ldet-(sqrt(c.u)*xi/tau)^2/2
    logratio == -Inf && return (-Inf, center, 0.0)
    mean = muladd(eta, xi, center)
    sd = exp(log(tau)-lu+w-max(0.0, z))
    return logratio, mean, sd
end

function arma_plan(y, product, level, ar, ma, noise)
    n=length(y)
    N=max(72, 2n)
    # Work in response units so that the unstandardized sum of squares
    # need not fit in a Float64. Only the intercept and noise change units.
    unit=maximum(abs, y)
    sqrt(floatmin(Float64)) <= unit <= sqrt(floatmax(Float64)) || return nothing
    level=WD.Normal(level.μ/unit, level.σ/unit)
    ar=WD.Normal(Float64(ar.μ), Float64(ar.σ))
    ma=WD.Normal(Float64(ma.μ), Float64(ma.σ))
    noise=noise isa WD.HalfCauchy ? WD.HalfCauchy(0.0, noise.σ/unit) :
          WD.HalfNormal(0.0, noise.σ/unit)
    isfinite(level.μ) && positive_scale(level.σ) && positive_scale(noise.σ) ||
        return nothing
    p=(; y=y ./ unit, n, N, product, level, ar, ma, noise, unit)
    slabs=[arma_cell(p, j) for j in (-N):(N-1)]
    any(isnothing, slabs) && return nothing
    cells=[s.cell for s in slabs]
    table=proposal_table!([c.logs[i] for c in cells for i in 1:(product ? 3 : 2)])
    table===nothing && return nothing
    floor=sum(s->exp(s.cell.logs[1]+s.floor-table.logmass), slabs)*exp(-1e-8)
    floor>=0.01 || return nothing
    high=sum(s->exp(s.sensitive-table.logmass), slabs)/floor
    high<1e-12 || return nothing
    return (; p..., cells, table, floor, high)
end

function arma_attempt(rng, p)
    (; y, n, N, product, cells, table)=p
    k=choose_region(rng, table.cdf)
    bin, b=divrem(k-1, product ? 3 : 2)
    c=cells[bin+1]
    near=b==2
    r=(c.j+rand(rng))/N
    v=(near ? c.Z : c.S)/(2proposal_gamma(rng, (n-3+near)/2))
    tau=sqrt(v)
    threshold=log_uniform(rng)+table.correction[k]+1e-8
    if b==0
        theta=r
        sigma=tau
        ratio=arma_normal(p.ma, theta)-c.inside
        phi=c.phi+sqrt(v/c.g)*randn(rng)
        center=c.mu-c.k*(phi-c.phi)
        mu=center+sqrt(v/c.u)*randn(rng)
    else
        theta=inv(r)
        isfinite(theta) || return nothing
        a=-log(abs(r))
        sigma=tau*abs(r)
        ratio=arma_normal(p.ma, theta)+2a-c.outside
        f=arma_factors(y, r, Val(false))
        if near
            logq=n*log1p(-rand(rng))
            slope=(rand(rng, Bool) ? c.delta : -c.delta)*exp(logq)
            phi=slope-f.C
            ratio-=(c.S+c.g*(phi-c.phi)^2-c.Z)/(2v)
        else
            phi=c.phi+sqrt(v/c.g)*randn(rng)
            slope=product ? phi+f.C : f.C
            abs(slope)>=c.delta || return nothing
            logq=nothing
        end
        center=c.mu-c.k*(phi-c.phi)
        extra, m, sd=arma_reflect(c, n, a, tau, f, slope, center, phi, product, logq)
        ratio+=extra
        ratio>=threshold || return nothing
        mu=m+sd*randn(rng)
    end
    ratio+=arma_normal(p.level, mu)+arma_normal(p.ar, phi)+noise_kernel(p.noise, sigma)
    ratio>=threshold || return nothing
    q=c.S+c.g*(phi-c.phi)^2+c.u*(mu-center)^2
    ratio-=(arma_residual(y, r, mu, phi, product)-q)/(2v)
    ratio<=1e-8 || error("invalid ARMA bound")
    ratio>=threshold || return nothing
    return p.unit*mu, phi, theta, p.unit*sigma
end

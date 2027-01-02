# Integrate the Gaussian row effects only for constructing a proposal.
# The rejection test uses the joint density of every returned parameter.
struct PoissonDrawPlan{O,S,P} <: JointProposal
    order::O
    sites::S
    plan::P
end

function poisson_draw_plan(graph, i, obs, j, η, deferred)
    (; priors, scope, stmts) = graph
    n = length(obs.y)
    n <= 1024 && obs.idx !== nothing || return nothing
    _, μ, e = η.args
    if !(haskey(priors, e) && priors[e].shape == (n,))
        μ, e = e, μ
    end
    haskey(priors, e) && e !== obs.idx || return nothing
    effects = priors[e]
    effects.shape == (n,) && effects.i < j || return nothing
    # A Flat vector with one later Normal factor is equivalent to an
    # ordinary Normal prior. No other density on a latent site can remain.
    (effects.D === WD.Normal && deferred == 0 || effects.D === WD.Flat && deferred == 1) ||
        return nothing
    σ = effect_scale(scope, stmts, effects, i, n)
    haskey(priors, σ) && σ !== obs.idx || return nothing
    source = deferred == 0 ? effects.i : findnext(is_statement, stmts, i+1)
    priors[σ].i < source && uses_of(graph, σ, priors[σ].i) == [source] || return nothing
    uses_of(graph, e, effects.i) == (deferred == 0 ? [j] : [j, source]) || return nothing
    scale = group_scale_prior(scope, priors[σ])
    scale === nothing && return nothing
    coeff = glm_coefficients(graph, μ, j, obs, (e, σ))
    coeff === nothing && return nothing
    plan = poisson_envelope(Float64.(obs.y), coeff, scale)
    plan === nothing && return nothing
    names = Val((coeff.names..., e, σ))
    return PoissonDrawPlan(source_order(priors), names, plan)
end

poisson_D(x) = glm_bound(1.0, x)  # expm1(x)-x near zero
poisson_loss(y, x, logy) = iszero(y) ? exp(x) : y*poisson_D(x-logy)

# Solve t+s²(exp(t)-y)=u. With q=t+log(s²), q+exp(q)=c. Both starting
# values are upper bounds. Newton descends to the unique root, avoiding
# exp(u) even when u is very large. Recover small-scale t without
# subtracting two large logs in the left tail.
function poisson_mode(u, y, s, h)
    s==0 && return u
    v=s*s
    w=u+v*y
    c=w+h
    q=c<1 ? c : log(c)
    for _ in 1:12
        λ=exp(q)
        step=(λ+(q-c))/(1+λ)
        q-=step
        abs(step)<=4eps(Float64)*max(1.0, abs(q)) && break
    end
    return c<1 ? w-exp(q) : q-h
end

# Use the better-conditioned form of the same shift. The direct
# difference of rates loses precision for large s and large counts.
poisson_shift(u, t, λ, y, s) = s^2*λ>1 ? (t-u)/s : s*(y-λ)

# Put λ=exp(t), ε=s(z+s(y-λ)). The joint row in z is exactly
# exp(-F_s(u)) φ(z) exp(-λ D(sz)), D(x)=exp(x)-1-x.
# F_s is the minimum over t of loss(y,t)+(t-u)²/(2s²), hence decreases
# with s. As a function of u it has score λ-y and curvature λ/(1+s²λ).
# The log curvature derivative is (1+s²λ)^(-2), bounded by one.
function poisson_profile(p, β, s)
    u=p.X*β
    t=poisson_mode.(u, p.y, s, 2log(s))
    λ=exp.(t)
    g=λ .- p.y
    F = sum(poisson_loss.(p.y, t, p.logy)) + sum(abs2, poisson_shift.(u, t, λ, p.y, s))/2
    return (;
        F=F+poisson_penalty(p, β),
        λ,
        t,
        w=λ ./ (1 .+ s^2 .* λ),
        g=p.X'*g + p.precision .* (β .- p.μ),
    )
end

function poisson_penalty(p, β)
    return sum(i -> p.precision[i]*abs2(β[i]-p.μ[i]), eachindex(β))/2
end

# For λ≥L and s≥a, use half Gaussians for z≥0 and -4≤z<0 since D(x)/x²
# increases. Extend the latter to the full half-line and reject overflow.
# Below -4, use the tangent to log φ at -4. The plain φ also bounds the
# row, so take the cheaper of these two choices at setup and at draw time.
function poisson_pieces(a2, k, L)
    pos=inv(sqrt(1+L*a2))
    neg=inv(sqrt(1+L*k))
    mass=(pos+neg)/2+exp(-8)/(4sqrt(2π))
    return min(1.0, mass), pos, neg
end

# Displace the two halves away from the mode by at most 2gap.
# Moving outward only decreases the density. A flat interval between
# the halves covers the mode itself, where the residual is at most one.
function poisson_z(rng, mass, pos, neg, gap)
    extra = 2gap/sqrt(2π)
    v = (mass+extra)*rand(rng)
    v < extra && return v*sqrt(2π)-gap, 0.0
    z = randn(rng)
    if mass==1
        return z+copysign(gap, z), z^2/2
    end
    v = 2*(v-extra)
    v < pos && return gap+pos*abs(z), z^2/2
    if v < pos+neg
        x=neg*abs(z)
        return -gap-x, x>4 ? -Inf : z^2/2
    end
    e=-log1p(-rand(rng))
    return -gap-4-e/4, 8+e
end

# The mode t satisfies t+s²(exp(t)-y)=u. At fixed s expand about the
# known solution bin.t[i] for u-h. With r=s²exp(t) its fourth derivative
# is r*(-6r²+8r-1)/(1+r)^7, bounded by r/(1+r)^4 < 1/8 in magnitude.
# Thus the cubic misses (t-u)/s by at most h^4/(192s). Use it only
# inside the interval paid for above. The score uses the actual draw.
function poisson_translation(u, y, s, logv, bin, i, gap)
    λ = bin.λ[i]
    g = λ-y
    h = (u - bin.t[i]) - s^2*g
    if h^4 <= 128s*gap
        d=inv(1+s^2*λ)
        q=h*d
        return -s*(g+λ*q*(1+q*d*(0.5+(3d-2)*q/6)))
    end
    t=poisson_mode(u, y, s, logv)
    return poisson_shift(u, t, exp(t), y, s)
end

# Whiten at a convenient center for the upper scale endpoint. As in
# glm_envelope, integrate curvature bounds exp(±Mr) twice along rays.
# A nonzero residual gradient only costs δr. The lower mass uses F_a
# with its own gradient and a bound on the change of center curvature.
function poisson_interval(p, start, a, b)
    (; X, d, radii, lo, hi)=p
    β=start
    local right, B, δ
    for iter in 1:4
        right=poisson_profile(p, β, b)
        H=cholesky(Symmetric(X'*(right.w .* X) + Diagonal(p.precision)); check=false)
        issuccess(H) || return nothing
        B=inv(H.U)
        δ=norm(B'*right.g)
        if δ<1e-8 || iter==4
            break
        end
        β=β-B*(B'*right.g)
    end
    small_design(β, p.bound) && small_design(B, p.bound) || return nothing
    left=poisson_profile(p, β, a)
    # The acceptance ratio subtracts the individual losses from their
    # profile bound. Decline if this could use the rounding allowance.
    p.n*eps()*max(left.F, right.F) <= 64eps()^(2/3) || return nothing
    A=X*B
    tol=1e-8
    norm(A'*(right.w .* A) + B'*Diagonal(p.precision)*B - I)<tol/2 || return nothing
    W=norm.(eachrow(A))
    M=maximum(W)
    κ=max(1.0, maximum(left.w ./ right.w))
    positive_scale(κ) && positive_scale(M) || return nothing
    δa=norm(B'*left.g)
    box=minimum(min.(β .- lo, hi .- β) ./ norm.(eachrow(B)))
    # t is monotone in s at fixed u and 1-Lipschitz in u. Across a shell
    # of outer radius h the change in each t is at most W[i]*h.
    λlo=min.(left.λ, right.λ)
    λhi=max.(left.λ, right.λ)
    # Each interval has width proportional to its row's proposal mass.
    # This makes the relative cost independent of the shell and scale.
    padding = p.n*log1p(2p.gap/sqrt(2π))
    J=log(b-a)+sum(log, diag(B))+log(2.0)+d/2*log(π)-WD.loggamma(d/2)
    c = poisson_D(-4a)/8
    upper=Float64[]
    lower=Float64[]
    bounds=Float64[]
    for k in 2:length(radii)
        l, h=radii[k-1], radii[k]
        cap=right.F+(1-tol)*glm_bound(-M, l)-δ*h
        base=J+log((h^d-l^d)/d)
        u=base-cap+padding
        v=base-left.F-(1+tol)*κ*glm_bound(M, h)-δa*h-abs2(b/p.width)/2
        for i in eachindex(W)
            step=exp(W[i]*h)
            u+=log(first(poisson_pieces(a^2, c, λlo[i]/step)))
            # Jensen under N(0,1/w) bounds the integrated row below.
            U=λhi[i]*step
            if isfinite(U)
                w=1+U*b^2
                v-=log(w)/2+U*poisson_D(b^2/(2w))
            else
                v = -Inf
            end
        end
        push!(upper, u)
        push!(lower, h<=box ? v : -Inf)
        push!(bounds, cap)
    end
    # Beyond R tangent both the profile bound and (d-1)log r at R.
    # This leaves an exponential in r-R and an ordinary Normal per row.
    R=last(radii)
    rate=-(1-tol)*expm1(-M*R)/M-δ-(d-1)/R
    positive_scale(rate) || return nothing
    cap=right.F+(1-tol)*glm_bound(-M, R)-δ*R
    push!(bounds, cap)
    push!(upper, J-cap+padding+(d-1)*log(R)-log(rate))
    table=proposal_table!(upper)
    table===nothing && return nothing
    return (; a, b, k=c, β, B, W, λlo, bounds, rate, table, lower, λ=right.λ, t=right.t)
end

# For s>T propose η_i=log Gamma(y_i,1) on the positive rows. Completing
# squares in ||η-Xβ||² gives β|η,s Gaussian and leaves s^(-ν) times
# exp(-SSE/(2s²)). Drop the exponential, the box and s≤limit. On zero
# rows keep the original Gaussian and use the likelihood bound one.
function poisson_tail(p)
    pos=findall(>(0), p.y)
    ν=length(pos)-p.d
    ν>1 || return nothing
    factor = qr!(p.X[pos, :])
    R = factor.R
    d = svdvals(R)
    last(d) > sqrt(eps())*first(d) || return nothing
    # The log-Gamma normalization is log Γ(y) - y(log(y)-1).
    # At the Poisson mode we can compute it without cancellation.
    logmass = sum(i -> -logdensityof(WD.PoissonLog(p.logy[i]), p.y[i])-p.logy[i], pos)
    logmass -= sum(log∘abs, diag(R)) + ν/2*WD.log2π + (ν-1)*log(p.T) + log(ν-1)
    return (;
        pos,
        zeros=findall(iszero, p.y),
        ν,
        Q=Matrix(factor.Q),
        R=UpperTriangular(R),
        logmass,
    )
end

function poisson_envelope(y, coeff, scale)
    (; limit, width) = scale
    X = coeff.X
    n, d = size(X)
    d <= n || return nothing
    fit = glm_center(X, y, nothing, coeff.μ, coeff.precision)
    fit === nothing && return nothing
    # A positive row's standard error on the log scale is about 1/√y.
    # Split at twice the geometric mean of those widths. Both envelopes
    # cover their entire interval for any positive split.
    positive = filter(>(0), y)
    isempty(positive) && return nothing
    T = min(limit, 2exp(-mean(log, positive)/2))
    scales = (T/expm1(2.0)) .* expm1.(range(0.0, 2.0; length=clamp(n, 16, 64)+1))
    scales[end]=T
    all(i -> scales[i] > scales[i-1], 2:length(scales)) || return nothing
    radii = 0.0:0.2:12.0
    p = (; coeff..., y, logy=log.(y), n, d, T, width, limit, radii, gap=0.005/n)
    tail = T < limit ? poisson_tail(p) : nothing
    T < limit && tail === nothing && return nothing
    bins = [poisson_interval(p, fit.β, scales[j-1], scales[j]) for j in 2:length(scales)]
    any(isnothing, bins) && return nothing
    logs = [bin.table.logmass for bin in bins]
    tail === nothing || push!(logs, tail.logmass)
    table = proposal_table!(logs)
    table === nothing && return nothing
    floor = sum(bin -> sum(x -> exp(x-table.logmass), bin.lower), bins)
    floor*exp(-64eps(Float64)^(2/3)) >= 0.01 || return nothing
    return (; p..., bins, tail, table)
end

poisson_inside(p, β) = all(j -> p.lo[j] <= β[j] <= p.hi[j], eachindex(β))

function poisson_tail_draw(rng, p, ε)
    (; pos, zeros, ν, Q, R) = p.tail
    s = p.T*exp(-log1p(-rand(rng))/(ν-1))
    s <= p.limit || return nothing
    η = [log(proposal_gamma(rng, p.y[i])) for i in pos]
    h = Q'*η
    β = R \ (h + s*randn(rng, p.d))
    poisson_inside(p, β) || return nothing
    u = p.X*β
    ε[pos] = η .- u[pos]
    # The projected residual keeps this ratio nonpositive even for
    # nearly collinear columns or an almost perfectly fitted response.
    ratio = -sum(abs2, η - Q*h)/(2s^2)
    for i in zeros
        ε[i] = s*randn(rng)
        ratio -= exp(u[i]+ε[i])
    end
    return β, s, ratio
end

function poisson_shell_draw(rng, p, bin, ε)
    (; a, b, B, W, λlo, rate, table)=bin
    k=choose_region(rng, table.cdf)
    s=b-(b-a)*rand(rng)
    l=p.radii[k]
    tail=k==length(p.radii)
    ratio=bin.bounds[k]-table.correction[k]
    if tail
        v=-log1p(-rand(rng))/rate
        r=l+v
        ratio+=rate*v+(p.d-1)*log1p(v/l)
    else
        h=p.radii[k+1]
        r=(l^p.d+rand(rng)*(h^p.d-l^p.d))^(1/p.d)
    end
    direction=randn(rng, p.d)
    β=bin.β+B*(direction .* (r/norm(direction)))
    poisson_inside(p, β) || return nothing
    u=p.X*β
    logv = 2log(s)
    for i in eachindex(u)
        L=tail ? 0.0 : λlo[i]/exp(W[i]*h)
        mass, pos, neg=poisson_pieces(a^2, bin.k, L)
        gap=mass*p.gap
        z, cost=poisson_z(rng, mass, pos, neg, gap)
        isfinite(cost) || return nothing
        w=z+poisson_translation(u[i], p.y[i], s, logv, bin, i, gap)
        ε[i]=s*w
        ratio+=cost-w^2/2-poisson_loss(p.y[i], u[i]+ε[i], p.logy[i])
    end
    return β, s, ratio
end

function propose(rng, model::PoissonDrawPlan)
    p = model.plan
    ε = Vector{Float64}(undef, p.n)
    for _ in 1:10000
        j = choose_region(rng, p.table.cdf)
        draw =
            j <= length(p.bins) ? poisson_shell_draw(rng, p, p.bins[j], ε) :
            poisson_tail_draw(rng, p, ε)
        draw === nothing && continue
        β, s, ratio = draw
        ratio -= poisson_penalty(p, β) + abs2(s/p.width)/2 + p.table.correction[j]
        accept_ratio(rng, ratio) || continue
        v = named_draw(model.sites, map(x -> β[x], p.sites)..., ε, s)
        return ordered_draw(model.order, v)
    end
    error("Poisson proposal failed to accept a draw")
end

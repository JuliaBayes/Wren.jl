# A saturated design has one independent logit coordinate per distinct
# row. Transform only for the proposal. Accept in the original joint law.
struct BinomialDrawPlan{O,S,P} <: JointProposal
    order::O
    sites::S
    plan::P
end

function binomial_scale(graph, effects, i, n)
    (; scope, stmts, priors) = graph
    scale = effect_scale(scope, stmts, effects, i, n)
    source = effects.i
    if scale isa Symbol && !haskey(priors, scale)
        source = previous_statement(stmts, source)
        source !== nothing &&
        get(scope.writes, scale, 0) == 1 &&
        !haskey(scope.args, scale) &&
        uses_of(graph, scale, source) == [effects.i] || return nothing
        scale = assigned_expression(stmts[source], scale)
    end
    raw = scale isa Symbol
    site = raw ? scale : precision_input(scope, scale)
    p = get(priors, site, nothing)
    p !== nothing &&
    p.i < source &&
    p.shape == () &&
    uses_of(graph, site, p.i) == [source] || return nothing
    if raw
        p.D in (WD.HalfCauchy, WD.HalfNormal, WD.Exponential, WD.Uniform) || return nothing
    else
        p.D === WD.Gamma || return nothing
    end
    law = fixed_scale_law(scope, p)
    law===nothing && return nothing
    return (; site, law)
end

# Scale parameters often appear as a ratio, e.g. a Gamma rate written
# as its reciprocal. Resolve only constant scalar arguments.
function fixed_scale_law(scope, p)
    args = map(p.rhs.args[2:end]) do x
        if calls(scope, x, /, 2)
            a, b = fixed(scope, x.args[2]), fixed(scope, x.args[3])
            positive_scale(a) && positive_scale(b) || return nothing
            return a/b
        end
        return fixed(scope, x)
    end
    all(x -> x isa Union{Int,Float64} && isfinite(x), args) || return nothing
    law = p.D(Float64.(args)...)
    if law isa WD.Gamma
        positive_scale(law.α) && positive_scale(law.θ) || return nothing
    elseif law isa WD.Uniform
        iszero(law.a) && positive_scale(law.b) || return nothing
    elseif law isa WD.Exponential
        positive_scale(law.θ) || return nothing
    else
        iszero(law.μ) && positive_scale(law.σ) || return nothing
    end
    return law
end

function binomial_draw_plan(graph, i, obs, j, η, trials)
    (; scope, stmts, priors) = graph
    n = length(obs.y)
    n <= 1024 && obs.idx !== nothing || return nothing
    _, μ, e = η.args
    reader = j
    centered = e isa Symbol && !haskey(priors, e)
    if centered
        reader = previous_statement(stmts, j)
        reader !== nothing &&
        get(scope.writes, e, 0) == 1 &&
        !haskey(scope.args, e) &&
        uses_of(graph, e, reader)==[j] || return nothing
        e = centered_input(scope, assigned_expression(stmts[reader], e))
    elseif !haskey(priors, e) || priors[e].shape != (n,)
        μ, e = e, μ
    end
    effects = get(priors, e, nothing)
    effects !== nothing &&
    e !== obs.idx &&
    effects.D === WD.Normal &&
    effects.shape == (n,) &&
    effects.i < reader &&
    uses_of(graph, e, effects.i) == [reader] || return nothing
    scale = binomial_scale(graph, effects, i, n)
    scale !== nothing && scale.site !== obs.idx || return nothing
    coeff = glm_coefficients(graph, μ, j, obs, (e, scale.site))
    coeff !== nothing && all(isinf, coeff.lo) || return nothing
    plan = binomial_envelope(Float64.(obs.y), trials, coeff, scale.law, centered)
    plan === nothing && return nothing
    names = Val((coeff.names..., scale.site, e))
    return BinomialDrawPlan(source_order(priors), names, plan)
end

# Both outcomes share the same softplus. Mask zero counts at infinite logits.
function logit_logf(k, n, x)
    m=ifelse(x>=0, n-k, k)
    a=-abs(x)
    return m*ifelse(iszero(m), 0.0, a)-n*WD.log1pexp(a)
end
function logit_peak(k, n)
    term(x) = iszero(x) ? 0.0 : x*log(x/n)
    return term(k)+term(n-k)
end

# The Gamma prior is on precision. Include the Jacobian of 1/s².
noise_kernel(law::WD.HalfCauchy, s) = -log1p((s/law.σ)^2)
noise_kernel(law::WD.HalfNormal, s) = -(s/law.σ)^2/2
noise_kernel(law::WD.Exponential, s) = -s/law.θ
noise_kernel(law::WD.Uniform, s) = s<=law.b ? 0.0 : -Inf
noise_kernel(law::WD.Gamma, s) = s==0 ? -Inf : -(2*law.α+1)*log(s)-inv(law.θ*s^2)
logit_mode(law) = 0.0
logit_mode(law::WD.Gamma) = sqrt(2/(law.θ*(2*law.α+1)))

# Bound the kernel times s^power by its supremum on the positive line.
logit_bound(law::WD.Gamma) = (2*law.α+1, 0.0)
logit_bound(law::WD.HalfCauchy) = (2.0, 2log(law.σ))
logit_bound(law::WD.HalfNormal) = (2.0, 2log(law.σ)+log(2.0)-1)
logit_bound(law::WD.Exponential) = (2.0, 2log(law.θ)+2log(2.0)-2)
logit_bound(law::WD.Uniform) = (2.0, 2log(law.b))

# Let Δ(h) be the convex remainder of minus log likelihood at t.
# Its curvature is even about t+h=0, decreasing in |t+h|. At distance
# x the outward direction (away from zero) gives the smaller Δ, and
# Δ_out(x)/x² decreases. For x≤b use ρ x²/2, ρ=2Δ_out(b)/b².
# For x=b+v the outward tangent has slope l. Thus the excess of
# exp(-Δ) over exp(-ρ x²/2) is at most
# exp(-Δ_out(b)-l*v)*((ρ*b-l)*v+ρ*v²/2). Maximize each term to get c.
function logit_pair(t, n, s)
    p=WD.logistic(-abs(t))
    h=n*p*(1-p)
    h>0 || return 0.0, 0.0
    b=2.8/sqrt(h)
    Δ=n*(log1p(p*expm1(-b))+p*b)
    l=n*(p-WD.logistic(-abs(t)-b))
    ρ=2Δ/b^2
    c=exp(-Δ)*(max(0.0, ρ*b/l-1)*exp(-1)+2ρ*exp(-2)/l^2)
    return c+inv(sqrt(1+ρ*s^2))<1 ? (ρ, c) : (0.0, 0.0)
end

# Any tangent works. A few Newton steps near the conditional mode
# tighten it without making validity depend on the residual.
function logit_anchor(x, s, k, n)
    t=x
    for _ in 1:5
        p=WD.logistic(t)
        step=(t-x+s^2*(n*p-k))/(1+s^2*n*p*(1-p))
        t-=clamp(step, -2.0, 2.0)
        abs(step)<1e-8 && break
    end
    return t
end

# After the shift z=z0-s*g, the constant part of the tangent contributes
# g²s²/2. The Gaussian term integrates to at most 1/sqrt(1+ρ*s²).
# The resulting bound is log-convex in s² and log-affine in a. Maximize
# over the two scale endpoints and integrate the exponential in a.
function logit_cell(p, ids, u, x, side, l, r)
    s=side==0 ? (l+r)/2 : r
    va, vs=p.da^2/12, (r-l)^2/12
    left=right=grad=z2=0.0
    lower=-u*x
    rows=Vector{NTuple{4,Float64}}(undef, length(ids))
    for (j, i) in pairs(ids)
        k, n=p.y[i], p.N[i]
        t=logit_anchor(x, s, k, n)
        g=n*WD.logistic(t)-k
        f=logit_logf(k, n, t)-p.peak[i]
        ρ, c=side==0 ? logit_pair(t, n, s) : (0.0, 0.0)
        K=f+g*(t-x)
        left+=K+(g*l)^2/2+log(c+inv(sqrt(1+ρ*l^2)))
        right+=K+(g*r)^2/2+log(c+inv(sqrt(1+ρ*r^2)))
        grad+=g
        # Jensen over uniform a,s and z~N(m,v). The logit curvature
        # never exceeds n/4. The auxiliary Gaussian entropy is included.
        m=(t-x)/s
        v=inv(1+n*(s^2+vs)/4)
        lower+=f-m^2/2+log(v)/2-n*(va+vs*m^2)/8
        z2+=v+m^2
        rows[j]=(t, g, ρ, c)
    end
    slope=grad+u
    λ=abs(slope)
    integral=if side==0
        λ==0 ? log(p.da) : λ*p.da/2+log(-expm1(-λ*p.da)/λ)
    else
        # In a logit tail the plain tangent is integrable iff it points
        # down that tail. Reject the design if the prior tilt reverses it.
        side*slope>0 ? -log(λ) : Inf
    end
    cap=max(left, right)
    mass=cap-u*x+integral
    lower=side==0 ? lower+log(p.da) : -Inf
    return (; x, side, rows, grad, slope, cap, mass, lower, z2)
end

function logit_group(p, j, l, r)
    ids=p.groups[j]
    cells=[logit_cell(p, ids, p.tilt[j], p.origin[j]+x, side, l, r) for (x, side) in p.grid]
    table=proposal_table!([c.mass for c in cells])
    table===nothing && return nothing
    top=maximum(c->c.lower, cells)
    w=[exp(c.lower-top) for c in cells]
    lower=top+log(sum(w))
    w ./= sum(w)
    m=sum(i->w[i]*cells[i].x, eachindex(w))
    v=sum(i->w[i]*(cells[i].x-m)^2, eachindex(w))+p.da^2/12
    z2=sum(i->w[i]*cells[i].z2, eachindex(w))
    return (; ids, cells, table, lower, m, v, z2)
end

function logit_bin(p, l, r)
    groups=[logit_group(p, j, l, r) for j in eachindex(p.groups)]
    any(isnothing, groups) && return nothing
    cap=noise_kernel(p.law, clamp(logit_mode(p.law), l, r))
    base=p.constant+log(r-l)
    mass=base+cap+sum(g->g.table.logmass, groups)
    # Under the lower masses the groups are independent. Bound the
    # coefficient correction by Jensen, and the centering shift by RMS.
    m=p.B*[g.m for g in groups]
    loss=sum(abs2, (m .- p.anchor) ./ p.sd)
    loss+=sum(j->groups[j].v*sum(abs2, p.B[:, j] ./ p.sd), eachindex(groups))
    if p.centered
        z2=sum(g->g.z2, groups)/length(p.y)
        loss=(sqrt(loss)+r*sqrt(z2)*norm(vec(sum(p.B; dims=2)) ./ p.sd))^2
    end
    lower=base+min(noise_kernel(p.law, l), noise_kernel(p.law, r))
    lower+=sum(g->g.lower, groups)-loss/2
    return (; l, r, cap, groups, mass, lower)
end

# Beyond T use only the interior rows. Their logits have logit-Beta
# kernels. Completing squares gives a_g | η,s ~ N(mean(η),s²/m_g)
# and s^(-(m_g-1)) per group after dropping the residual exponential.
# Keep boundary effects under their prior. Bound the scale prior by
# a power and the coefficient kernel by one.
function logit_tail(p)
    power, base=logit_bound(p.law)
    inside=[filter(i->0<p.y[i]<p.N[i], ids) for ids in p.groups]
    any(isempty, inside) && return nothing
    rate=power-1
    mass=base
    for ids in inside
        m=length(ids)
        rate+=m-1
        mass-=log(m)/2+(m-1)*log(2π)/2
        for i in ids
            k, n=p.y[i], p.N[i]
            mass+=WD.loggamma(k)+WD.loggamma(n-k)-WD.loggamma(n)-p.peak[i]
        end
    end
    # A very small Gamma shape with just one interior row per
    # group can round the precision to zero on the scale tail.
    rate >= 1 || return nothing
    mass-=rate*log(p.T)+log(rate)
    return (; inside, power, base, rate, mass)
end

function binomial_envelope(y, N, coeff, law, centered)
    (; X, μ, precision, bound, sites) = coeff
    d=size(X, 2)
    cells=saturated_design(X, bound)
    cells===nothing && return nothing
    B, ids=cells
    sd=inv.(sqrt.(precision))
    groups=[Int[] for _ in 1:d]
    for i in eachindex(ids)
        push!(groups[ids[i]], i)
    end
    origin=[log((sum(y[g])+0.5)/(sum(N[g])-sum(y[g])+0.5)) for g in groups]
    # Tangent to the Normal log prior: constant - tilt'a. For centered
    # effects make it orthogonal to the common mean shift first.
    w=(B*origin .- μ) ./ sd
    if centered
        v=vec(sum(B; dims=2)) ./ sd
        iszero(norm(v)) || (w .-= (dot(w, v)/dot(v, v)) .* v)
    end
    anchor=map((x, s, z) -> isinf(s) ? x : x+s*z, μ, sd, w)
    tilt=B'*(w ./ sd)
    constant=dot(w, w)/2+dot(w, μ ./ sd)

    # Use short finite intervals near the observed logits. Beyond
    # the outer cells integrate the two exponential tails to infinity.
    da=0.2
    grid=[(x, 0) for x in -1.9:da:1.9]
    push!(grid, (-2.0, -1), (2.0, 1))
    bounded=law isa WD.Uniform && law.b<=1.1
    scales=range(0.0, bounded ? law.b : 1.1; length=23)
    first(scales)<scales[2] || return nothing
    p=(;
        y,
        N,
        peak=logit_peak.(y, N),
        B,
        groups,
        origin,
        law,
        centered,
        μ,
        sd,
        tilt,
        anchor,
        constant,
        T=last(scales),
        da,
        grid,
        sites,
    )
    tail=bounded ? nothing : logit_tail(p)
    !bounded && tail===nothing && return nothing
    bins=[logit_bin(p, scales[j-1], scales[j]) for j in 2:length(scales)]
    any(isnothing, bins) && return nothing
    masses=[b.mass for b in bins]
    bounded || push!(masses, tail.mass)
    table=proposal_table!(masses)
    table===nothing && return nothing
    floor=sum(b->exp(b.lower-table.logmass), bins)*exp(-64eps(Float64)^(2/3))
    floor>=0.01 || return nothing
    return (; p..., bins, tail, table)
end

# The proposal mixes two Gaussians. Stay on the log scale if the
# density ratio exp(q) risks overflow or the sum becomes subnormal.
function logit_mixture(c, q)
    iszero(c) && return q
    v=c+exp(q)
    floatmin(Float64)<=v<Inf && return log(v)
    return log(c)+WD.log1pexp(q-log(c))
end

function logit_group_draw!(rng, p, group, s, z)
    k=choose_region(rng, group.table.cdf)
    cell=group.cells[k]
    (; slope, side, rows)=cell
    λ=abs(slope)
    u=rand(rng)
    d=if side != 0
        -side*log1p(-u)/λ
    elseif λ==0
        (u-0.5)*p.da
    else
        -sign(slope)*(p.da/2+log1p(u*expm1(-λ*p.da))/λ)
    end
    a=cell.x+d
    ratio=cell.grad*d-cell.cap-group.table.correction[k]
    for (j, i) in pairs(group.ids)
        t, g, ρ, c=rows[j]
        z0=randn(rng)
        if ρ>0
            # Completing squares in exp(-ρ*(m+s*z0)^2/2) leaves a
            # constant ≤1. Replacing it by one gives the Gaussian below.
            w=1+ρ*s^2
            m=a-t-s^2*g
            shift=-ρ*s*m/w
            h=inv(sqrt(w))
            rand(rng)*(c+h)<h && (z0=shift+h*z0)
            q=(z0^2-w*(z0-shift)^2)/2
            ratio+=log(c+h)-logit_mixture(c, q)
        end
        z[i]=z0-s*g
        ratio+=logit_logf(p.y[i], p.N[i], a+s*z[i])-p.peak[i]+(z0^2-z[i]^2)/2
    end
    return a, ratio
end

function logit_tail_draw!(rng, p, a, z)
    (; rate, power, base, inside)=p.tail
    s=p.T*exp(-log1p(-rand(rng))/rate)
    ratio=noise_kernel(p.law, s)-base+power*log(s)
    for (j, ids) in pairs(inside)
        for i in ids
            z[i]=log(proposal_gamma(rng, p.y[i]))-log(proposal_gamma(rng, p.N[i]-p.y[i]))
        end
        m=mean(view(z, ids))
        a[j]=m+s*randn(rng)/sqrt(length(ids))
        for i in p.groups[j]
            if 0<p.y[i]<p.N[i]
                ratio-=((z[i]-m)/s)^2/2
                z[i]=(z[i]-a[j])/s
            else
                z[i]=randn(rng)
                ratio+=logit_logf(p.y[i], p.N[i], a[j]+s*z[i])
            end
        end
    end
    return s, ratio
end

function propose(rng, model::BinomialDrawPlan)
    p = model.plan
    a, z=similar(p.origin), similar(p.y)
    for _ in 1:10000
        k=choose_region(rng, p.table.cdf)
        logu=log_uniform(rng)
        tail=k>length(p.bins)
        if tail
            s, ratio=logit_tail_draw!(rng, p, a, z)
        else
            b=p.bins[k]
            s=b.r-(b.r-b.l)*rand(rng)
            ratio=noise_kernel(p.law, s)-b.cap
            # Each complete group lies below its envelope. The remaining
            # groups and the Gaussian prior can only lower this ratio.
            cutoff=logu+p.table.correction[k]
            for (j, g) in pairs(b.groups)
                ratio<=cutoff && break
                a[j], r=logit_group_draw!(rng, p, g, s, z)
                ratio+=r
            end
            ratio<=cutoff && continue
        end
        p.centered && (a .+= s*mean(z))
        β=p.B*a
        center=tail ? p.μ : p.anchor
        ratio-=sum(j->((β[j]-center[j])/p.sd[j])^2, eachindex(β))/2
        accept_logratio(logu, ratio-p.table.correction[k]) || continue
        scale=p.law isa WD.Gamma ? inv(s^2) : s
        v=named_draw(model.sites, map(j -> β[j], p.sites)..., scale, s .* z)
        return ordered_draw(model.order, v)
    end
    error("mixed logit proposal failed to accept a draw")
end

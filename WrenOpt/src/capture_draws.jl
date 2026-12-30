# A panel of Binomial counts shares a population probability and a scale.
# Each individual has its own standard Normal shift on the logit scale.
# A further set of zeros may include members of an inactive population.
struct CaptureDrawPlan{O,S,P} <: JointProposal
    order::O
    sites::S
    plan::P
end

function unit_probability(scope, p)
    p.shape == () && p.D in (WD.Uniform, WD.Beta) || return false
    law = prior_law(scope, p)
    return law isa WD.Beta && law.α==law.β==1
end

# The known members each contribute log(w). An unclassified zero
# contributes log((1-w) + w*(1-p)^n). Check the functions by identity
# before treating the extra term as a sum over unknown memberships.
function zero_members(scope, term, seen, w, n, η)
    f = parentmodule(WD.log1pexp).logaddexp
    for other in keys(scope.args)
        unseen = fixed(scope, other)
        unseen isa Vector{Int} || continue
        member = :($(log)($w) .- $n .* $(WD.log1pexp).($η[$other]))
        absent = :($(log1p)($(-)($w)))
        single = :($f.($member, $absent))
        prefix = :($(*)($(length)($seen), $(log)($w)))
        expected = :($(+)($prefix, $(sum)($single)))
        same_kernel(scope, term, expected) && return unseen
    end
    return nothing
end

function capture_draw_plan(graph, i, obs)
    (; scope, stmts, priors) = graph
    (; idx, args, y) = obs
    idx!==nothing && length(args)==2 && length(priors) in (3, 4) || return nothing
    binding(scope, :+) === (+) && binding(scope, :*) === (*) || return nothing
    n, x = args
    trials = fixed(scope, n)
    n !== idx && trials isa Int && 1<=trials<=16 || return nothing
    all(k->valid_count(k) && k<=trials, y) || return nothing
    η = indexed(x, idx)
    j=previous_statement(stmts, i)
    j !== nothing &&
    η isa Symbol &&
    η!==idx &&
    get(scope.writes, η, 0)==1 &&
    !haskey(scope.args, η) || return nothing
    expr = assigned_expression(stmts[j], η)
    mixed = length(priors)==4
    if mixed
        isexpr(expr, :ref, 2) || return nothing
        η, seen = expr.args
        η isa Symbol && get(scope.writes, η, 0)==1 && !haskey(scope.args, η) ||
            return nothing
        j=previous_statement(stmts, j)
        j===nothing && return nothing
        expr=assigned_expression(stmts[j], η)
    end
    isexpr(expr, :call, 3) && first(expr.args)===:.+ || return nothing
    _, a, e = expr.args
    calls(scope, a, parentmodule(WD.log1pexp).logit, 1) || return nothing
    isexpr(e, :call, 3) && first(e.args)===:.* || return nothing
    p=last(a.args)
    _, s, z=e.args
    names=(p, s, z)
    allunique(names) && all(t->haskey(priors, t) && priors[t].i<j, names) || return nothing
    priors[s].shape==() || ((s, z)=(z, s))
    unit_probability(scope, priors[p]) || return nothing
    scale = priors[s]
    scale.D===WD.Uniform && scale.shape==() && length(scale.rhs.args) in (1, 3) ||
        return nothing
    limits=map(x->fixed(scope, x), scale.rhs.args[2:end])
    all(x->x isa Union{Float64,Int}, limits) || return nothing
    law=WD.Uniform(limits...)
    # A subnormal cell area can erase a positive part of the support.
    iszero(law.a) && sqrt(floatmin(Float64))<=law.b<=5 || return nothing
    effect=priors[z]
    effect.shape isa Tuple{Int} && effect.D===WD.Normal || return nothing
    normal=prior_law(scope, effect)
    normal isa WD.Normal && iszero(normal.μ) && normal.σ==1 || return nothing
    M=only(effect.shape)
    1<=M<=1024 || return nothing
    factors = findall(t->t isa AddLogLikelihood, stmts)
    if mixed
        binding(scope, :-) === (-) || return nothing
        length(factors)==1 && only(factors)>j || return nothing
        w=only(setdiff(keys(priors), names))
        unit_probability(scope, priors[w]) && priors[w].i < only(factors) || return nothing
        detected=fixed(scope, seen)
        detected isa Vector{Int} && length(detected)==length(y) || return nothing
        term=syntax(stmts[only(factors)].expr)
        unseen=zero_members(scope, term, seen, w, n, η)
        unseen===nothing && return nothing
        length(detected)+length(unseen)==M && sort([detected; unseen])==1:M ||
            return nothing
        sites=Val((w, p, s, z))
    else
        isempty(factors) && length(y)==M || return nothing
        detected, unseen=collect(1:M), Int[]
        sites=Val((p, s, z))
    end
    plan=capture_plan(y, detected, unseen, trials, M, Float64(law.b))
    plan===nothing && return nothing
    return CaptureDrawPlan(source_order(priors), sites, plan)
end

capture_logit(x) = log(x)-log1p(-x)
# As in proposal_table!, every bin gets at least one ticket. Keep
# the square root of the correction even when its square underflows.
function capture_table!(w, cdf)
    scale=2.0^25/maximum(w)
    total=0
    for i in eachindex(w)
        v=w[i]*scale
        t=max(1, ceil(Int64, v^2))
        total+=t
        cdf[i]=total
        w[i]=v/sqrt(t)
    end
    return (; cdf, w)
end

# Cells can have probabilities far below the spacing of a unit Float64.
# Enter the bottom dyadic interval again with an independent uniform.
function log_uniform(rng)
    shift=0.0
    u=rand(rng)
    while u<0x1p-16
        u=rand(rng)
        shift-=16log(2.0)
    end
    return shift+log(u)
end

function capture_index(rng, table)
    for _ in 1:10000
        j=choose_region(rng, table.cdf)
        w=table.w[j]
        (w<0x1p-8 ? log_uniform(rng)<2log(w) : rand(rng)<w^2) && return j
    end
    error("capture proposal failed to select a cell")
end

# Successive probabilities have ratio (1+D/r)*exp(q). Propose a
# uniform count against the mode, keeping every possible count.
function capture_active(rng, p, q)
    p.U==0 && return 0
    mode=q>=0 ? p.U : floor(Int, min(p.U, p.D/expm1(-q)))
    for _ in 1:64(p.U+1)
        r=rand(rng, 0:p.U)
        z=p.coeff[r+1]-p.coeff[mode+1]+(r-mode)*q
        accept_ratio(rng, z) && return r
    end
    error("capture proposal failed to select a count")
end

# r of the U zeros are active. Integrating omega gives
# binomial(U,r)*Beta(D+r+1,U-r+1) = Beta(D+1,U+1)*binomial(D+r,r).
# The mixture is a polynomial in the integrated failure probability.
# The coefficients sum to binomial(M+1,U), finite for M≤1024. Reverse
# their order when the bound on that probability is greater than one.
function capture_mass(p, q)
    z=q[1]
    u=exp(-abs(z))
    v=0.0
    for i in (z>0 ? eachindex(p.poly) : reverse(eachindex(p.poly)))
        v=muladd(v, u, p.poly[i])
    end
    return p.beta+log(v)+p.U*max(0.0, z)+dot(p.count, q)
end

# For given z, log weight is quadratic in the count k. Start at
# k=0. Each step multiplies the ratio of the square roots by
# exp((h*s)^2/24). With 16 trials and |z|≤7 the roots exceed exp(-455)
# even when the weights themselves would round to zero.
function capture_row(base, u, x0, z, a, s, h)
    x=a+s*z
    b=-u*s-z
    w=exp((base-u*(x-x0)+(h*b)^2/24)/2)
    ratio=exp((x+h^2*s*(2b+s)/24)/2)
    return w, ratio
end

# Tangents to log f_k at x0 and to the Gaussian log density at z0.
# The resulting log envelope is affine in z, and affine in (a,s) for
# fixed z. Use the same quadratic bound here and at the corners.
# Only the selected bin needs the exact integral in capture_effect.
function capture_bins!(weights, p, am, sm, a, s)
    (; h, zgrid, trials, ks)=p
    n=length(zgrid)
    tail=-p.bound^2/2-log(p.bound)-log(2π)/2
    for j in eachindex(ks)
        weights[n+1, j]=weights[n+2, j]=exp((tail+p.peak[j])/2)
    end
    step=exp((h*s)^2/24)
    for (i, z) in pairs(zgrid)
        x0=am+sm*z
        u=trials*WD.logistic(x0)
        base=log(h)-log(2π)/2-z^2/2-trials*WD.log1pexp(x0)
        w, ratio=capture_row(base, u, x0, z, a, s, h)
        k=0
        for j in eachindex(ks)
            while k<ks[j]
                w*=ratio
                ratio*=step
                k+=1
            end
            weights[i, j]=w
        end
    end
    return weights
end

# At fixed z the tangent is log-affine in (a,s), hence the positive
# integral and its products are log-convex. Each corner has a Gaussian
# width correction sinh(t/2)/(t/2) <= exp(t^2/24).
function capture_cell(p, pl, pr, b, t)
    l, r=capture_logit(pl), capture_logit(pr)
    am, sm=(l+r)/2, (b+t)/2
    (; h, zgrid, trials, ks)=p
    tail=2exp(-p.bound^2/2)/(p.bound*sqrt(2π))
    Q=Matrix{Float64}(undef, length(ks), 5)
    for j in eachindex(ks)
        Q[j, 1]=Q[j, 2]=Q[j, 3]=Q[j, 4]=tail*exp(p.peak[j])
        Q[j, 5]=0
    end
    db=exp((h*b)^2/24)
    dt=exp((h*t)^2/24)
    step=(db, db, dt, dt, 1.0)
    stride=exp((r-l)/2)
    for z in zgrid
        x=am+sm*z
        u=trials*WD.logistic(x)
        base=log(h)-log(2π)/2-z^2/2-trials*WD.log1pexp(x)
        variance=((r-l)^2 + (t-b)^2*z^2 + h^2*(sm^2+(t-b)^2/12))/12
        gap=h^2/24+trials/8*variance
        L, dL=capture_row(base, u, x, z, l, b, h)
        U, dU=capture_row(base, u, x, z, l, t, h)
        shift=exp(-u*(r-l)/2)
        w=(L, L*shift, U, U*shift, exp((base-gap)/2))
        ratio=(dL, dL*stride, dU, dU*stride, exp(x/2))
        k=0
        for j in eachindex(ks)
            while k<ks[j]
                w=w .* ratio
                ratio=ratio .* step
                k+=1
            end
            for i in 1:5
                Q[j, i]+=w[i]^2
            end
        end
    end
    Q .= log.(Q)
    masses=map(x->capture_mass(p, x), eachcol(Q))
    upper=maximum(view(masses, 1:4))
    floor=masses[5]+log((r-l)*min(pl*(1-pl), pr*(1-pr))*(t-b)/p.limit)
    return (; pl, pr, b, t, am, sm, upper, floor, side=0, q=masses, span=r-l)
end

# f_k = exp(t*x) f_{k-t} for integer t. In the two logit tails,
# use |t|=1 whenever the shifted success count remains in [0,T].
# Integrate the exponential by shifting the standard Normal by t*s.
function capture_shift(k, n, side)
    return 0<=k+side<=n ? -side : 0
end
function capture_tail(p, side)
    pl, pr=side<0 ? (0.0, WD.logistic(-20.0)) : (WD.logistic(20.0), 1.0)
    edge=side<0 ? -capture_logit(pr) : capture_logit(pl)
    q=map(p.ks) do k
        t=capture_shift(k, p.trials, side)
        logit_peak(k-t, p.trials)+abs(t)*(p.limit^2/2-edge)
    end
    upper=capture_mass(p, q)
    return (;
        pl,
        pr,
        b=0.0,
        t=p.limit,
        am=edge,
        sm=0.0,
        upper,
        floor=-Inf,
        side,
        q,
        span=0.0,
    )
end

function capture_plan(captures, detected, undetected, trials, M, limit)
    D, U=length(detected), length(undetected)
    ks=sort!(unique([0; Int.(captures)]))
    ids=[Int.(detected[findall(==(k), captures)]) for k in ks]
    coeff=[0.0; cumsum([log1p(D/r) for r in 1:U])]
    beta=-log(M+1)-last(coeff)
    p=(;
        D,
        U,
        ks,
        ids,
        count=length.(ids),
        trials,
        M,
        undetected,
        limit,
        coeff,
        poly=exp.(coeff),
        beta,
        peak=logit_peak.(ks, trials),
    )
    # A shorter grid is cheaper. Try the wider grid if the two tail
    # bounds are too loose, especially for rare successes.
    plan=capture_grid(p, 4.5)
    return plan===nothing ? capture_grid(p, 7.0) : plan
end

function capture_grid(base, bound)
    step, h, split=0.1, 0.125, 4
    nz=round(Int, bound/h)
    zgrid=((1:2nz) .- nz .- 0.5) .* h
    p=(; base..., bound, h, zgrid)
    limit=p.limit
    outer=[6.5:0.5:10; 11; 13; 16; 20]
    # Keep the coarse bound in regions of negligible mass.
    ha=ceil(Int, 6/(split*step))
    hs=ceil(Int, limit/(split*step))
    a=WD.logistic.([-reverse(outer); range(-6, 6; length=2ha+1); outer])
    s=range(0.0, Float64(limit); length=hs+1)
    coarse=[
        capture_cell(p, a[j], a[j+1], s[i], s[i+1]) for i in 1:hs for j in 1:(length(a)-1)
    ]
    peak=maximum(c->c.upper+log((c.pr-c.pl)*(c.t-c.b)/p.limit), coarse)
    peak=min(peak, maximum(c->c.floor, coarse)+8)
    cells=empty(coarse)
    for c in coarse
        if c.upper+log((c.pr-c.pl)*(c.t-c.b)/p.limit)<peak-8
            push!(cells, c)
        else
            v=WD.logistic.(range(capture_logit(c.pl), capture_logit(c.pr); length=split+1))
            v[1], v[end]=c.pl, c.pr
            w=range(c.b, c.t; length=split+1)
            for i = 1:split, j = 1:split
                push!(cells, capture_cell(p, v[j], v[j+1], w[i], w[i+1]))
            end
        end
    end
    push!(cells, capture_tail(p, -1), capture_tail(p, 1))
    table=proposal_table!([c.upper+log((c.pr-c.pl)*(c.t-c.b)/p.limit) for c in cells])
    table===nothing && return nothing
    floor=sum(c->exp(c.floor-table.logmass), cells)*exp(-64eps(Float64)^(2/3))
    floor>=0.01 || return nothing
    return (; p..., cells, table, floor)
end

function capture_effect(rng, p, c, a, s, k, table)
    if c.side!=0
        w=capture_shift(k, p.trials, c.side)*s
        z=randn(rng)+w
        return z, logit_logf(k, p.trials, a+s*z)-table-w*z+w*w/2
    end
    i=capture_index(rng, table)
    if i>length(p.zgrid)
        distance=-log_uniform(rng)/p.bound
        z=(i==length(p.zgrid)+1 ? -1 : 1)*(p.bound+distance)
        return z, logit_logf(k, p.trials, a+s*z)-logit_peak(k, p.trials)-distance^2/2
    end
    z0=p.zgrid[i]
    x0=c.am+c.sm*z0
    b=k-p.trials*WD.logistic(x0)
    slope=b*s-z0
    λ=abs(slope)
    # Invert the truncated exponential from its denser endpoint.
    t=λ*p.h
    w=-expm1(-t)
    dist=λ==0 ? p.h*rand(rng) : -log1p(-rand(rng)*w)/λ
    z=z0+(slope>0 ? p.h/2-dist : dist-p.h/2)
    x=a+s*z
    q=WD.logistic(-abs(x0))
    δ=x0>0 ? x0-x : x-x0
    extra=t==0 ? 0.0 : t/2+log(w/t)-t^2/24
    ratio=p.trials*(q*δ-log1p(q*expm1(δ)))-(z-z0)^2/2+extra
    return z, ratio
end

# The mixture of zero counts and all Gaussian effects use the same
# conditional law for interior cells and both unbounded logit tails.
function capture_buffer(p)
    weights=Matrix{Float64}(undef, length(p.zgrid)+2, length(p.ks))
    return (;
        weights,
        cdf=Vector{Int64}(undef, size(weights, 1)),
        scratch=Vector{Float64}(undef, length(p.ks)),
    )
end

function independent_draws(rng, model::Model, plan::CaptureDrawPlan, n)
    buffer=capture_buffer(plan.plan)
    return [propose(rng, plan, buffer) for _ in 1:n]
end

function propose(
    rng,
    model::CaptureDrawPlan{O,Val{names}},
    buffer=capture_buffer(model.plan),
) where {O,names}
    (; weights, cdf, scratch)=buffer
    p=model.plan
    mixed=length(names)==4
    z=Vector{Float64}(undef, p.M)
    for _ in 1:10000
        index=choose_region(rng, p.table.cdf)
        c=p.cells[index]
        mean_p=c.pl+(c.pr-c.pl)*rand(rng)
        0<mean_p<1 || continue
        a=capture_logit(mean_p)
        s=c.t-(c.t-c.b)*rand(rng)
        threshold=log_uniform(rng)+p.table.correction[index]+64eps(Float64)^(2/3)
        if c.side==0
            # Interpolate the four corner log masses before building bins.
            u=(a-c.am)/c.span+0.5
            v=(s-c.b)/(c.t-c.b)
            lo=(1-u)*c.q[1]+u*c.q[2]
            hi=(1-u)*c.q[3]+u*c.q[4]
            (1-v)*lo+v*hi-c.upper >= threshold || continue
            capture_bins!(weights, p, c.am, c.sm, a, s)
            q=map!(x->log(sum(abs2, x)), scratch, eachcol(weights))
        else
            q=c.q
        end
        ratio=capture_mass(p, q)-c.upper
        ratio>=threshold || continue
        active=capture_active(rng, p, q[1])
        for (j, k) in pairs(p.ks)
            j==1 && active==0 && isempty(p.ids[j]) && continue
            table=c.side==0 ? capture_table!(view(weights, :, j), cdf) : q[j]
            for i in p.ids[j]
                z[i], step=capture_effect(rng, p, c, a, s, k, table)
                ratio+=step
                ratio>=threshold || break
            end
            ratio>=threshold || break
            if j==1
                for k in 1:active
                    z[p.undetected[k]], step=capture_effect(rng, p, c, a, s, 0, table)
                    ratio+=step
                    ratio>=threshold || break
                end
                ratio>=threshold || break
            end
        end
        ratio<=64eps(Float64)^(2/3) || error("invalid capture bound")
        ratio>=threshold || continue
        if mixed
            # The unseen rows are exchangeable. Only accepted proposals
            # need inactive effects and a uniform subset of active labels.
            for i in (active+1):p.U
                z[p.undetected[i]]=randn(rng)
            end
            for i in active:-1:1
                l, r=p.undetected[i], p.undetected[rand(rng, i:p.U)]
                z[l], z[r]=z[r], z[l]
            end
            g=proposal_gamma(rng, p.D+active+1)
            ω=g/(g+proposal_gamma(rng, p.U-active+1))
            draw=named_draw(model.sites, ω, mean_p, s, z)
        else
            draw=named_draw(model.sites, mean_p, s, z)
        end
        return ordered_draw(model.order, draw)
    end
    error("capture proposal failed to accept a draw")
end

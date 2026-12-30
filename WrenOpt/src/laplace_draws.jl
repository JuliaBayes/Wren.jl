# Integrate the Gaussian coefficients first. Of the remaining Laplace
# slopes, draw strongly measured ones from a Gaussian regression. Tilt
# the others towards the data while keeping both exponential tails.
struct LaplaceDrawPlan{O,S,P} <: JointProposal
    order::O
    sites::S
    plan::P
end

function laplace_draw_plan(graph, i, obs)
    (; scope, priors, stmts) = graph
    blocks = NamedTuple[]
    regression_block!(graph, i, obs, (), copy(stmts), blocks, Set{Symbol}()) ||
        return nothing
    block = only(blocks)
    length(block.keep)==1 || return nothing
    β, σ = only(block.keep), block.σ
    haskey(priors, σ) && length(block.take)+2==length(priors) || return nothing
    slopes, noise = priors[β], priors[σ]
    slopes.D===WD.Laplace &&
    slopes.shape isa Tuple{Int} &&
    noise.D===WD.HalfNormal &&
    noise.shape==() || return nothing
    d, law = prior_law(scope, slopes), prior_law(scope, noise)
    d isa WD.Laplace && law isa WD.HalfNormal && d.μ==law.μ==0 || return nothing
    all(x -> sqrt(floatmin(Float64)) <= x <= sqrt(floatmax(Float64)), (d.b, law.σ)) ||
        return nothing
    p=laplace_proposal(block.score, only(slopes.shape), Float64(d.b), Float64(law.σ))
    p===nothing && return nothing
    # Check before cancellation of opposite terms in the predictor.
    # Either the Laplace slope or an integrated Gaussian coefficient can
    # hide the other term at the fitted noise scale.
    bound = block.bound/min(1.0, sqrt(p.x))
    all(x -> small_design(x, bound), (d.b, block.μ, block.τ)) || return nothing
    return LaplaceDrawPlan(
        source_order(priors),
        Val((β, σ, block.take...)),
        (; p..., block),
    )
end

# Completing the square at y-σ²d moves X'd into the Laplace exponents.
# Minimize the log proposal mass, with a small barrier for the slopes
# that will use a Gaussian proposal. Any feasible d gives a valid bound.
function laplace_tilt(X, y, x, A, d)
    w = ones(size(X, 2))
    w[A] .= 0.001
    function loss(d)
        l = X'*d
        maximum(abs, l)<1 || return Inf
        return x*dot(d, d)/2-dot(y, d)-dot(w, log1p.(-l .^ 2))
    end
    for _ in 1:40
        l=X'*d
        h=1 .- l .^ 2
        g=x*d-y+X*(2w .* l ./ h)
        norm(g)<1e-10 && break
        H=x*I+X*Diagonal(2w .* (1 .+ l .^ 2) ./ h .^ 2)*X'
        all(isfinite, H) || break
        f=cholesky(Symmetric(H); check=false)
        issuccess(f) || break
        step=f \ g
        base, t=loss(d), 1.0
        descent=dot(g, step)
        descent<=1e-12*max(1.0, abs(base)) && break
        while t>eps() && !(loss(d-t*step) <= base-1e-4*t*descent)
            t/=2
        end
        t>eps() || break
        d -= t*step
    end
    return d
end

function laplace_proposal(s, q, width, noise)
    (; d, B, tail, n)=s
    # Limit the dense pivot search. Exact fits can have an improper
    # posterior at zero noise, even if QR leaves a small roundoff error.
    0<q<=64 && size(tail)==(q+1, q+1) && n>length(d)+q+1 || return nothing
    minimum(d)>n*eps()*maximum(d) || return nothing
    residual=abs(tail[end, end])
    residual>n*eps()*hypot(norm(view(B, :, q+1)), norm(view(tail, :, q+1))) ||
        return nothing
    X=width .* tail[1:q, 1:q]
    y=tail[1:q, end]
    x=residual^2/(n-length(d)-q-1)
    floatmin(Float64)<=x<floatmax(Float64) && all(isfinite, X) || return nothing

    # Compare the Gaussian width along the residual column with the
    # mass of a tilted Laplace. Choose a pivot only if it saves mass.
    active, rest = Int[], collect(1:q)
    tilt=zero(y)
    while !isempty(rest)
        tilt=laplace_tilt(X, y, x, active, tilt)
        l=X'*tilt
        Z=isempty(active) ? X[:, rest] : qr!(X[:, active]).Q'*X[:, rest]
        cost, i=findmin([
            sqrt(2π*x)*(1-l[j]^2)/(2norm(view(Z, (length(active)+1):q, i))) for
            (i, j) in pairs(rest)
        ])
        cost<1 || break
        push!(active, popat!(rest, i))
    end
    k=(n-length(d)-length(active)-1)/2
    for _ in 1:3
        x=residual^2/(2k-x*dot(tilt, tilt))
        floatmin(Float64)<=x<floatmax(Float64) || return nothing
        tilt=laplace_tilt(X, y, x, active, tilt)
    end
    l=X'*tilt
    maximum(abs, l)<1 || return nothing
    a, b, D=residual^2/(2x), x*dot(tilt, tilt)/2, dot(tilt, y)
    iszero(b) && !iszero(D) && return nothing
    c=max(D, 2b)
    r=iszero(b) ? 1.0 : c/(2b)
    shape, rate=k-c, a+b-c
    shape>2 && positive_scale(rate) && isfinite(r) || return nothing
    order=[active; rest]
    F=qr!(X[:, order])
    Q=F.Q
    M=F.R[:, invperm(order)]
    R=UpperTriangular(M[1:length(active), active])
    all(t->abs(t)>q*eps()*norm(X), diag(R)) || return nothing
    p=(; width, noise, active, rest, l, R, y=Q'*y, tilt=Q'*tilt, x, b, D, r, c, shape, rate)
    floor=laplace_floor(p, s, M)*exp(-2*64eps(Float64)^(2/3))
    0.002<=floor<=1 || return nothing
    return (; p..., floor, rows=permutedims(@view M[:, rest]))
end

# Jensen gives a lower bound on the integrated target for any Gaussian
# distribution on the slopes and independent inverse Gamma on σ². Newton
# updates improve that bound. They never substitute for the exact draw.
function laplace_floor(p, s, M)
    (; active, rest, y, x, D, b, c, shape, rate, width, R, noise, l)=p
    η=(s.n-length(s.d)-1)/2
    q=length(l)
    G=M'M/x
    t=zeros(q)
    sd=ones(q)
    F=Matrix{Float64}(I, q, q)
    # First and second derivatives of E|z| for a Normal with mean t.
    for _ in 1:8
        w=sqrt(2/π) .* exp.(-0.5 .* abs2.(t ./ sd)) ./ sd
        h=1 .- WD.erfc.(t ./ (sqrt(2) .* sd))
        C=Symmetric(G+Diagonal(w))
        all(isfinite, C) || return 0.0
        L=cholesky(C; check=false)
        issuccess(L) || return 0.0
        t .-= L \ (M'*(M*t-y)/x+h)
        F=inv(L.U)
        sd .= vec(sqrt.(sum(abs2, F; dims=2)))
    end
    # F*F' is the covariance. Integrate the residual quadratic and
    # retain a lower bound on the projected Gaussian likelihood.
    scale=(s.tail[end, end]^2+sum(abs2, y-M*t)+sum(abs2, M*F))/(2x)
    e=x*scale/(η-1)
    w=sqrt(2/π) .* exp.(-0.5 .* abs2.(t ./ sd))
    h=1 .- WD.erfc.(t ./ (sqrt(2) .* sd))
    entropy=sum(log, diag(F))+q*(1+log(2π))/2
    penalty=dot(h, t)+dot(w, sd)+e/(2noise^2)
    P=width .* s.B[:, 1:q] ./ s.d
    penalty+=(sum(log1p, e ./ s.d .^ 2)+sum(abs2, P*t-s.B[:, end] ./ s.d)+sum(abs2, P*F))/2
    offset=D-2b+c+sum(z->log(abs(z)), diag(R); init=0.0)-length(rest)*log(2) -
           length(active)/2*log(2π*x)+sum(j->log1p(-l[j]^2), rest; init=0.0)
    return exp(
        offset+WD.loggamma(η)-η*log(scale)-WD.loggamma(shape)+shape*log(rate)+entropy-penalty,
    )
end

# After pivoting, row i needs only the inactive slopes already drawn.
# Store each such row contiguously and visit it once, in draw order.
@inline function laplace_remainder(y, tilt, shift, rows, rest, z, i, start)
    result=y[i]-shift*tilt[i]
    for k in length(rest):-1:start
        @inbounds result-=z[rest[k]]*rows[k, i]
    end
    return result
end

# v=x/σ² and m=min(1,rv). Above 1/r the positive correction is
# b*(v-1)^2/v <= 2rb*(v-1-log(v)). Below 1/r the uncorrected exponent
# is affine and the full correction increases up to the boundary.
function propose(rng, model::LaplaceDrawPlan)
    p=model.plan
    (; active, rest, l, rows, R, y, tilt, x, b, D, r, c, shape, rate, block)=p
    z=similar(l)
    u=similar(y, length(active))
    for _ in 1:50000
        v=proposal_gamma(rng, shape)/rate
        positive_scale(v) || continue
        σ=sqrt(x/v)
        m=min(1.0, r*v)
        shift=x*min(r, 1/v)
        ratio=(1-m)*D+b*(m*min(r, 1/v)+v-2)-c*(v-1-log(v))-(σ/p.noise)^2/2
        # With pivoted columns the last slope finishes the last
        # residual. Charge each row immediately. Every term still
        # to come can only lower the acceptance probability.
        threshold=log_uniform(rng)+64eps(Float64)^(2/3)
        ratio<=threshold && continue
        for h in reverse(eachindex(rest))
            j=rest[h]
            row=length(active)+h
            t=m*l[j]
            z[j]=-log_uniform(rng)/(2rand(rng)<1+t ? 1-t : -1-t)
            e=laplace_remainder(y, tilt, shift, rows, rest, z, row, h)
            m<1 && (ratio+=log((1-l[j]^2)/(1-t^2)))
            ratio-=(e/σ)^2/2
            ratio<=threshold && break
        end
        ratio<=threshold && continue
        for i in eachindex(u)
            u[i]=laplace_remainder(y, tilt, shift, rows, rest, z, i, 1)+σ*randn(rng)
        end
        isempty(active) || ldiv!(R, u)
        for (i, j) in pairs(active)
            z[j]=u[i]
            ratio-=abs(z[j])-m*l[j]*z[j]
        end
        ratio<=threshold && continue
        ratio<=64eps(Float64)^(2/3) ||
            throw(ArgumentError("proposal does not bound the posterior"))
        # The remaining correction is nonpositive. Evaluate it only
        # after the cheaper test succeeds.
        δ=p.width .* z
        projected=block.score.B*augmented_slopes(δ)
        penalty=0.0
        for (h, t) in zip(block.score.d, projected)
            penalty+=(log1p((σ/h)^2)+(t/hypot(h, σ))^2)/2
        end
        accept_ratio(rng, -penalty) || continue
        gaussian=conditional_coefficients(block, rng, σ, projected)
        return ordered_draw(model.order, named_draw(model.sites, δ, σ, gaussian...))
    end
    error("Laplace regression proposal failed to accept a draw")
end

# For Laplace observations the absolute error is piecewise linear in the
# location. Integrating a conjugate scale changes the decay from exponential
# to a power. A Normal or Laplace location prior adds a rejection factor.
struct LocationDrawPlan{O,S,P} <: JointProposal
    order::O
    sites::S
    plan::P
end

function location_draw_plan(graph, i, obs)
    (; scope, priors) = graph
    (; args, y, idx) = obs
    length(args) in (1, 2) && length(priors) in (1, 2) || return nothing
    y isa Array{<:Union{Float64,Float32,Base.BitInteger}} && all(isfinite, y) ||
        return nothing
    for (name, p) in priors
        name!==idx && p.shape==() && p.i<i && uses_of(graph, name, p.i)==[i] ||
            return nothing
    end
    m=first(args)
    haskey(priors, m) || return nothing
    location=priors[m]
    location.D in
    (WD.Normal, WD.Laplace, WD.Flat, WD.PositiveFlat, WD.Uniform, WD.TruncatedFlat) ||
        return nothing
    loc=map(x->fixed(scope, x), location.rhs.args[2:end])
    all(x->x isa Union{Int,Float64} && isfinite(x) && x==Float64(x), loc) || return nothing
    d=location.D(loc...)
    lo, hi=-Inf, Inf
    if d isa WD.Uniform
        positive_scale(d.b-d.a) || return nothing
        lo, hi=d.a, d.b
    elseif d isa WD.TruncatedFlat
        lo, hi=d.lower, d.upper
    elseif d isa WD.PositiveFlat
        lo=0.0
    elseif d isa WD.Normal
        positive_scale(d.σ) || return nothing
    elseif d isa WD.Laplace
        positive_scale(d.b) || return nothing
    end
    lo<hi || return nothing
    scale=length(args)==1 ? 1.0 : last(args)
    if length(priors)==1
        b=fixed(scope, scale)
        b isa Union{Float64,Float32,Base.BitInteger} && positive_scale(b) || return nothing
        sites, precision, ν = (m,), nothing, Inf
    else
        name=only(x for x in keys(priors) if x!==m)
        priors[name].D in (WD.InverseGamma, WD.Gamma, WD.Exponential) || return nothing
        law=prior_law(scope, priors[name])
        law isa Union{WD.InverseGamma,WD.Gamma} && WD.noisetype(law)===Float64 ||
            return nothing
        precision=law isa WD.Gamma
        error_parameter(scope, WD.Laplace, scale, precision)===name || return nothing
        b=precision ? inv(Float64(law.θ)) : Float64(law.θ)
        ν=Float64(law.α)+(length(y)-1)
        sites=(m, name)
        positive_scale(ν) || return nothing
    end
    p=location_intervals(y, d, Float64(lo), Float64(hi), ν, Float64(b))
    p===nothing && return nothing
    return LocationDrawPlan(source_order(priors), Val(sites), (; p..., precision))
end

struct LocationPiece
    start::Float64
    stop::Float64
    mass::Float64
    peak::Float64
end

location_weight(d, x) = 0.0
location_weight(d::WD.Normal, x) = -abs2((x-d.μ)/d.σ)/2
location_weight(d::WD.Laplace, x) = -abs((x-d.μ)/d.b)
location_penalty(ν, z) = isinf(ν) ? z : (ν+1)*log1p(z/ν)

# Cost above the constrained median. A reading changes its slope by two.
# Accumulate the gaps outwards to keep small differences at a large offset.
function location_cost(s, x)
    (; data, cost, pivot, unit)=s
    n=length(data)
    if x>=pivot
        i=searchsortedlast(data, x; lt=<)
        slope=2i-n
        slope==0 && return 0.0
        i>0 && data[i]>=pivot && return cost[i]+slope*((x-data[i])/unit)
    else
        i=searchsortedfirst(data, x; lt=<)
        slope=2(i-1)-n
        slope==0 && return 0.0
        i<=n && data[i]<=pivot && return cost[i]+slope*((x-data[i])/unit)
    end
    return slope*((x-pivot)/unit)
end

function location_edge!(s, side, stop)
    (; data, cost, pivot, unit)=s
    n=length(data)
    i=side<0 ? searchsortedfirst(data, pivot; lt=<)-1 :
      searchsortedlast(data, pivot; lt=<)+1
    edge=stop
    start=pivot
    total=0.0
    # The final step reaches the support boundary without another reading.
    for j in i:side:(side<0 ? 0 : n+1)
        endpoint=1<=j<=n ? data[j] : stop
        slope=side<0 ? n-2j : 2(j-1)-n
        change=slope==0 ? 0.0 : slope*(abs(endpoint-start)/unit)
        if total<1<=total+change
            point=start+side*unit*((1-total)/slope)
            edge=side<0 ? max(prevfloat(point), stop) : min(nextfloat(point), stop)
        end
        total+=change
        1<=j<=n && (cost[j]=total)
        start=endpoint
    end
    return edge
end

function location_quantile(p, ν, pivot, u)
    p.mass==0 && return p.start+(p.stop-p.start)*u
    t=-log1p(-u*p.mass)
    z=isinf(ν) ? t : (ν+1)*expm1(t/ν)
    return p.start+(p.start-pivot)*z
end

# At distance w the scaled absolute error has grown by one. Convexity
# bounds it below by distance/w beyond that point. On each side use a
# uniform center and a truncated exponential or power tail.
function location_intervals(y, d, lo, hi, ν, b)
    data=sort!(Float64.(vec(y)))
    pivot=clamp(data[cld(length(data), 2)], lo, hi)
    # A finite ν gives the relative density (1+cost/ν)^(-ν-1).
    rate=isinf(ν) ? b : b+sum(z->abs(z-pivot), data)
    unit=isinf(ν) ? b : rate/ν
    positive_scale(unit) || return nothing
    cost=zeros(length(data))
    s=(; data, cost, pivot, unit)
    pieces=LocationPiece[]
    upper, lower=Float64[], Float64[]
    # Each tail's mass relative to its central width is 1/e or
    # (1+1/ν)^(-ν), multiplied by the fraction before the support ends.
    for (side, stop) in ((-1, lo), (1, hi))
        pivot==stop && continue
        edge=location_edge!(s, side, stop)
        w=abs(edge-pivot)
        isfinite(w) && small_design(pivot, inv(w)) || return nothing
        for (start, endpoint) in ((pivot, edge), (edge, stop))
            start==endpoint && continue
            peak=d isa Union{WD.Normal,WD.Laplace} ?
                 location_weight(d, clamp(d.μ, minmax(start, endpoint)...)) : 0.0
            if start==pivot
                mass=0.0
                weight=log(w)
                floor=min(location_weight(d, pivot), location_weight(d, edge))
                bound=weight+floor-location_penalty(ν, location_cost(s, edge))
            else
                span=abs(endpoint-start)/w
                isfinite(endpoint) && !isfinite(span) && return nothing
                mass=-expm1(isinf(ν) ? -span : -ν*log1p(span/(ν+1)))
                weight=log(w)+log(mass)-(isinf(ν) ? 1.0 : ν*log1p(inv(ν)))
                bound=-Inf
            end
            p=LocationPiece(start, endpoint, mass, peak)
            limit=location_quantile(p, ν, pivot, prevfloat(1.0))
            isfinite(limit) && isfinite(weight+peak) || return nothing
            D=location_cost(s, clamp(limit, minmax(start, endpoint)...))
            isfinite(D) && (isinf(ν) || isfinite(rate+unit*D)) || return nothing
            push!(pieces, p)
            push!(upper, weight+peak)
            push!(lower, bound)
        end
    end
    table=proposal_regions(upper, lower)
    table===nothing && return nothing
    return (; d, s, pieces, ν, table, rate)
end

function propose(rng, model::LocationDrawPlan)
    (; d, s, pieces, ν, table, precision, rate)=model.plan
    for _ in 1:10000
        i=choose_region(rng, table.cdf)
        p=pieces[i]
        m=clamp(location_quantile(p, ν, s.pivot, rand(rng)), minmax(p.start, p.stop)...)
        D=location_cost(s, m)
        bound=p.mass==0 ? 0.0 : abs(m-s.pivot)/abs(p.start-s.pivot)
        ratio=location_weight(d, m)-p.peak+location_penalty(ν, bound)-location_penalty(ν, D)
        accept_ratio(rng, ratio-table.correction[i]) || continue
        precision===nothing && return named_draw(model.sites, m)
        c=rate+s.unit*D
        z=proposal_gamma(rng, ν+1)
        value=precision ? z/c : c/z
        positive_scale(value) && (!precision || isfinite(inv(value))) ||
            throw(ArgumentError("unrepresentable Laplace scale"))
        return ordered_draw(model.order, named_draw(model.sites, m, value))
    end
    error("Laplace location proposal failed to accept a draw")
end

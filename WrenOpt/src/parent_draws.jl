# Both the intercept and the slope vary across groups. Sample their two
# scale ratios jointly and reuse the accepted fit to draw the effects.
struct ParentDrawPlan{O,S,P} <: JointProposal
    order::O
    sites::S
    plan::P
end

function parent_draw_plan(graph, block, eliminated)
    length(eliminated)==4 || return nothing
    (; data, scales)=block.fit
    all(x->x isa WrenCore.VarName, scales) || return nothing
    sites=map(WrenCore.VarNames.getsym, scales)
    allunique(sites) && isdisjoint(sites, eliminated) || return nothing
    widths=map(sites) do name
        p=get(graph.priors, name, nothing)
        p!==nothing && p.D===WD.HalfNormal && length(uses_of(graph, name, p.i))==1 ||
            return nothing
        scale=group_scale_prior(graph.scope, p)
        return scale===nothing ? nothing : scale.width
    end
    all(positive_scale, widths) || return nothing
    _, obs=only(graph.data)
    (; total, residual, groups)=data
    unit=sqrt(residual)
    unit>total*eps()*norm(obs.y) && isfinite(inv(residual)) || return nothing
    # Work in residual units. A change of measurement units must not
    # underflow the determinant of the two-column Gram matrix.
    scaled=map(groups) do (key, (count, terms))
        key=>(count, terms ./ residual)
    end
    classes=(; total, groups=scaled, unit)
    plan=parent_grid(classes, widths ./ unit)
    plan===nothing && return nothing
    return ParentDrawPlan(source_order(graph.priors), Val(sites), (; plan..., block))
end

# At ratios t and u, set r=t² and s=u². Fit the two standardized
# population coefficients under a flat reference measure. In addition
# to the residual R, keep the summaries of their mean m and covariance
# multiplier C needed for the Normal prior correction.
function parent_reference(classes, r, s)
    return parent_reference(parent_gram(classes.groups, 1.0, r, s, 0.0)...)
end
function parent_reference(gram, cost)
    aa, ab, bb, ay, by, yy=gram
    # The pivots can be finite even when their product overflows.
    w=bb-ab*(ab/aa)
    aa>0 && w>0 || return nothing
    shift=by-(ab/aa)*ay
    trace=inv(aa)+(1+(ab/aa)^2)/w
    slope=shift/w
    location2=((ay-ab*slope)/aa)^2+slope^2
    gain=ay*(ay/aa)+shift*slope
    loss=yy-gain
    loss >= -sqrt(eps()) || return nothing
    logD=-(cost+log(aa)+log(w))/2
    return (; logD, R=1+loss, logR=log1p(loss), trace, location2, gain, aa, w)
end


# In the orthogonal complement of the two design columns, the covariance
# Q is affine in r,s. Both logD = const - logdet(Q)/2 and logR =
# log(y'Q⁻¹y) - const are convex. Reflect a point through the cell center.
# Convexity bounds the sum of logD at the point and a*logR at its
# reflection by a corner value. At the center it bounds the other side.
function parent_cell!(grid, t, u, width, lo, l, r, hi)
    (; classes, a, widths, cells, upper, lower)=grid
    x, y=t+width, u+width
    mid=parent_reference(classes, (t^2+x^2)/2, (u^2+y^2)/2)
    mid===nothing && return false
    p=max(lo.logD+a*hi.logR, hi.logD+a*lo.logR, l.logD+a*r.logR, r.logD+a*l.logR)
    d=p-2a*mid.logR
    f=mid.logD-a*mid.logR
    grid.peak[]=max(grid.peak[], f)
    # Subdivide only where the bound is loose and the mass may matter.
    # This changes the proposal cost. Every cell stays in the envelope.
    if width>1/64 && d>grid.peak[]-12 && d-f>0.8
        half=width/2
        i, j=t+half, u+half
        c, b, m, n, g=map(
            ((v, w),)->parent_reference(classes, v^2, w^2),
            ((i, j), (t, j), (x, j), (i, u), (i, y)),
        )
        any(isnothing, (c, b, m, n, g)) && return false
        return parent_cell!(grid, t, u, half, lo, b, n, c) &&
               parent_cell!(grid, t, j, half, b, l, c, g) &&
               parent_cell!(grid, i, u, half, n, c, r, m) &&
               parent_cell!(grid, i, j, half, c, g, m, hi)
    end
    length(cells)<4096 || return false
    # Jensen's inequality as in group_floor. The upper corner bounds
    # the coefficient covariance and the lower one bounds E[v].
    v=lo.R/(2*(a-1))
    mean=sqrt(lo.location2)+sqrt(max(lo.R-hi.R, 0.0)*hi.trace)
    W=inv(widths[1])^2+(x/widths[2])^2+(y/widths[3])^2
    push!(cells, (t, x, u, y, d))
    push!(upper, d+2log(width))
    push!(lower, 2mid.logD-p+2log(width)-(mean^2+v*(hi.trace+W))/2)
    return true
end

function parent_grid(classes, widths)
    (; total, groups)=classes
    # The Jacobian of (σ,τa,τb) = sqrt(v)*(1,t,u) is sqrt(v)/2.
    a=(total-5)/2
    a>1 && all(positive_scale, widths) || return nothing
    T=8.0
    L=T^2
    # Each determinant is 1+nr+xs+drs with d ≤ nx. Its derivative
    # in either log ratio is smallest at the start of the tail with the
    # other ratio infinite. Allow for the two fitted directions.
    k=h=-2.0
    for ((n, x, d), (count, _)) in groups
        k+=count*(x==0 ? n*L/(1+n*L) : d*L/(x+d*L))
        h+=count*(d*L/(n+d*L))
    end
    min(k, h)>1 || return nothing
    corners=map(
        ((r, s),)->parent_reference(classes, r, s),
        ((0.0, 0.0), (0.0, L), (L, 0.0), (L, L)),
    )
    any(isnothing, corners) && return nothing
    # The augmented Gram decreases over the whole square and the inverse
    # parent Gram increases. Check their worst conditioning before sampling.
    gram, _=parent_gram(groups, 1.0, 0.0, 0.0, 0.0)
    last(corners).trace*maximum(abs, gram)<inv(sqrt(eps())) && last(gram)*eps()<1e-10 ||
        return nothing
    cells=NTuple{5,Float64}[]
    upper, lower=Float64[], Float64[]
    grid=(; classes, a, widths, cells, upper, lower, peak=Ref(-Inf))
    parent_cell!(grid, 0.0, 0.0, T, corners...) || return nothing
    # Outside the finite square R is at least the within-group residual.
    # One Pareto tail covers each strip and their product covers the corner.
    for (box, c, mass) in (
        ((T, Inf, 0.0, T), corners[3], k-1),
        ((0.0, T, T, Inf), corners[2], h-1),
        ((T, Inf, T, Inf), corners[4], (k-1)*(h-1)),
    )
        push!(cells, (box..., c.logD))
        push!(upper, c.logD+log(L/mass))
    end
    regions=proposal_regions(upper, lower)
    regions===nothing && return nothing
    # For G=R/(2v) the noise prior contributes at most exp(-c/G).
    # If δ(a+δ)=c, then -c/G ≤ -2δ + δG/(a+δ). Tilt the Gamma
    # proposal by this linear term. Its normalization is common to
    # all cells, including the strips, whose reference has R=1.
    c=(1-sqrt(eps()))/(4widths[1]^2)
    δ=2c/(a+hypot(a, 2sqrt(c)))
    return (; classes, a, widths, k, h, cells, δ, regions...)
end

function draw_ratio(rng, x, y, k)
    u=rand(rng)
    isfinite(y) && return x+(y-x)*u, 0.0
    z=-log1p(-u)/(k-1)
    return x*exp(z), k*z
end

function propose(rng, p::ParentDrawPlan)
    (; classes, a, widths, k, h, cells, δ, cdf, correction, block)=p.plan
    for _ in 1:10000
        i=choose_region(rng, cdf)
        t0, t1, u0, u1, d=cells[i]
        t, x=draw_ratio(rng, t0, t1, k)
        u, y=draw_ratio(rng, u0, u1, h)
        min(t, u)>0 || continue
        inside=isfinite(t1) && isfinite(u1)
        g=proposal_gamma(rng, a)
        G=g*(1+δ/a)
        if inside
            gram, cost=parent_gram(classes.groups, 1.0, t^2, u^2, 0.0)
            ref=parent_reference(gram, cost)
            v=ref.R/(2G)
            # Integrate the parent prior under N(m,vC).
            c=(v/ref.aa)/ref.w
            det=1+v*(ref.trace+c)
            loss=log(det)+(ref.location2+c*ref.gain)/det
            ratio=ref.logD-a*ref.logR-loss/2
        else
            # The flat reference can become singular far out on a strip.
            # Its envelope uses only the within-group residual. Propose
            # from that bound and score the proper parents by rotations.
            v=inv(2G)
            (; total, unit)=classes
            (; rows, da, db)=block.fit
            σ=unit*sqrt(v)
            # At an unrepresentable scale the half-Normal has zero density.
            isfinite(t*σ) && isfinite(u*σ) || continue
            fit=parent_factor(rows, σ, da, t*σ, db, u*σ)
            ratio=fit.score+total*(WD.log2π/2+log(σ))-log(v)+inv(2v)
        end
        σ=sqrt(v)
        penalty=(σ/widths[1])^2+(σ*t/widths[2])^2+(σ*u/widths[3])^2
        ratio+=x+y-d-correction[i]-penalty/2+δ*(2-g/a)
        if accept_ratio(rng, ratio)
            if inside
                # The standardized parents have precision (Gram+v*I)/v.
                aa, ab, bb, ay, by, _=gram
                A=aa+v
                B=bb+v-ab*(ab/A)
                zb=(by-ab*(ay/A))/B+sqrt(v/B)*randn(rng)
                za=(ay-ab*zb)/A+sqrt(v/A)*randn(rng)
            else
                za, zb=parent_pair(rng, fit)
            end
            σ*=classes.unit
            scales=named_draw(p.sites, σ, t*σ, u*σ)
            effects=parent_effects(rng, block, σ, t*σ, u*σ, za, zb)
            return ordered_draw(p.order, merge(scales, effects))
        end
    end
    error("group scale proposal failed to accept a draw")
end

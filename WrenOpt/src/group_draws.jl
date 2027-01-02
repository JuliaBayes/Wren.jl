# After integrating the group intercepts, write v = σ² and t = τ/σ.
# The Jacobian from (v,t) to (σ,τ) is constant. In units of σ the
# covariance is Q = I + t²ZZ', with Z the group indicator matrix.
struct GroupDrawPlan{O,S,P} <: JointProposal
    order::O
    sites::S
    plan::P
end

function group_scale_prior(scope, prior)
    args = prior.rhs.args
    prior.shape == () && prior.D in (WD.HalfNormal, WD.Uniform) || return nothing
    length(args) in (1, 3) || return nothing
    if length(args) == 3
        fixed(scope, args[2]) == 0 || return nothing
        width = fixed(scope, args[3])
        positive_scale(width) || return nothing
    else
        width = 1.0
    end
    prior.D === WD.Uniform && return (; width=Inf, limit=Float64(width))
    return (; width=Float64(width), limit=Inf)
end

function group_draw_plan(graph)
    (; scope, priors, stmts) = graph
    i, obs = only(graph.data)
    blocks = Union{SharedRegression,GroupedLines}[]
    eliminated = Set{Symbol}()
    retained = copy(stmts)
    # The half-Normal proposal uses the two-column Gram even when
    # identical group designs permit a pooled marginal score.
    pool = length(priors)!=7 || count(p->p.D===WD.HalfNormal, values(priors))!=3
    line_block!(graph, i, obs, (), retained, Sample[], blocks, eliminated; pool)
    if !isempty(blocks) && only(blocks) isa GroupedLines
        return length(priors)==7 ? parent_draw_plan(graph, only(blocks), eliminated) :
               nothing
    end
    if length(priors)==7
        term = retained[i]
        term isa AddLogLikelihood || return nothing
        return contrast_draw_plan(graph, term, eliminated)
    end
    length(blocks) == 1 || return nothing
    block = only(blocks)
    (; σ, τ, s, data) = block.fit
    haskey(priors, τ) || return county_draw_plan(graph, block.fit)
    # The shared block proves every coefficient use. The two independent
    # scales must account for the rest of the model.
    σ !== τ &&
    haskey(priors, σ) &&
    haskey(priors, τ) &&
    length(eliminated) + 2 == length(priors) || return nothing
    uses_of(graph, σ, priors[σ].i) == [i] && length(uses_of(graph, τ, priors[τ].i)) == 1 ||
        return nothing
    noise = group_scale_prior(scope, priors[σ])
    effect = group_scale_prior(scope, priors[τ])
    (noise === nothing || effect === nothing) && return nothing
    # The within-group residual cannot be fitted by any intercept.
    residual = abs2(data.R[end, end])
    plan = group_envelope(s, residual, noise, effect)
    plan === nothing && return nothing
    order = source_order(priors)
    return GroupDrawPlan(order, Val((σ, τ)), (; plan..., block))
end

# Give the standardized coefficients a flat reference measure. Factoring
# [X y]'Q⁻¹[X y] gives the weighted least squares estimate m, residual
# sum of squares R, and covariance multiplier C = (X'Q⁻¹X)⁻¹.
function group_reference(classes, t)
    G = zero(first(classes).gram)
    logdet = 0.0
    for c in classes
        x = c.n*t^2
        G += c.gram * inv(1+x)
        logdet += c.count*log1p(x)
    end
    factor = cholesky(Symmetric(G); check=false)
    issuccess(factor) || return nothing
    U = factor.U
    V = U \ one(G)
    R = abs2(U[end, end])
    # For U=[A h;0 u], the last column of inv(U) is [-m;1]/u.
    # Its other columns give tr(C) without a second solve.
    trace = sq = 0.0
    logD = -logdet/2
    for j in 1:(size(U, 1)-1)
        logD -= log(U[j, j])
        sq += abs2(V[j, end])
        for i in 1:j
            trace += abs2(V[i, j])
        end
    end
    (trace + sq + inv(R))*maximum(abs, G) < inv(sqrt(eps())) || return nothing
    return (; logD, R, location=sqrt(sq)*U[end, end], trace)
end

# Under the flat reference, β | t,v ~ Normal(m,vC). On an interval
# [l,h], C ≤ C(h) and the loss of using m(l) is at most R(l)-R(h).
# Jensen bounds the average Normal prior correction from below. For
# bounded scales subtract an upper bound on the excluded probability.
function group_floor(left, right, h, a, noise, effect)
    v = left.R / (2*(a-1))
    m = left.location + sqrt(max(left.R-right.R, 0.0)*right.trace)
    σ = sqrt(v)
    penalty = m^2 + v*right.trace + (σ/noise.width)^2 + (h*σ/effect.width)^2
    excluded = max(σ/noise.limit, h*σ/effect.limit)^2
    return max(0.0, exp(-penalty/2)-excluded)
end

# A floating CDF can round the entire Pareto tail away. Give each
# region at least one integer ticket. Raise its envelope by the same
# ratio and include the extra mass in the acceptance check.
function proposal_table!(upper)
    top = maximum(upper)
    isfinite(top) || return nothing
    # Even a uniform table must fit in the integer ticket total.
    unit = min(2.0^50, floor(2.0^62 / length(upper)))
    cdf=similar(upper, Int64)
    total=0
    for i in eachindex(upper)
        weight=upper[i]-top
        tickets=max(1, ceil(Int64, unit*exp(weight)))
        total+=tickets
        cdf[i]=total
        upper[i]=log(tickets/unit)-weight
    end
    return (; cdf, correction=upper, logmass=top+log(total/unit))
end

function proposal_regions(upper, lower)
    table=proposal_table!(copy(upper))
    table===nothing && return nothing
    sum(x->exp(x-table.logmass), lower)>0.01 || return nothing
    return (; table.cdf, table.correction)
end

choose_region(rng, cdf) = searchsortedfirst(cdf, rand(rng, 1:last(cdf)))

# G=R/(2v) has a unit-rate Gamma reference. A scale prior
# contributes at most -q²/(4G), bounded above by -2δ+δG/(a+δ)
# when δ(a+δ)=q²/4. Use this tangent to tilt the Gamma proposal.
noise_tilt(a, q) = (q/2)*(q/(a+hypot(a, q)))
function tilted_gamma(rng, a, δ)
    g=proposal_gamma(rng, a)
    return g*(1+δ/a), δ*(2-g/a)
end

# On the complement of the fixed effects let x=t² and Q=I+xA.
# The eigenvalues of A are in [0,M], where M is the largest group
# weight. Thus log D=-logdet(Q)/2+const and log R=log(y'inv(Q)y)
# are convex in x and concave in z=x/(1+M*x). R itself is concave in z.
# The interval fractions in x and z differ by at most
# (sqrt(ρ)-1)/(sqrt(ρ)+1). Interpolating both terms therefore tightens
# each endpoint bound by at least 2*min(ΔlogD,a*ΔlogR)/(1+sqrt(ρ)).
const GROUP_RATIO_LIMIT = 2.0
function group_envelope(s, residual, noise, effect, bins=256)
    p = size(s.A, 2)
    a = (s.total-p-2)/2
    a > 1 && positive_scale(residual) && isfinite(2/residual) || return nothing
    T = GROUP_RATIO_LIMIT
    # On the tail, -d log(D)/d log(t) is bounded below by the slope
    # from Q alone less at most one per fitted coefficient.
    k = sum(n -> 1-inv(1+(T*n)^2), s.n) - p
    k > 1 || return nothing
    M=maximum(c->c.n, s.classes)
    logD, R, upper = zeros(bins+1), zeros(bins+2), zeros(bins+1)
    lower = zeros(bins)
    left = group_reference(s.classes, 0.0)
    left === nothing && return nothing
    R[1]=left.R
    for j in 1:bins
        l=T*(j-1)/bins
        h = T*j/bins
        right = group_reference(s.classes, h)
        right === nothing && return nothing
        ρ=(1+M*h^2)/(1+M*l^2)
        A, B=minmax(left.logD-right.logD, a*log(left.R/right.R))
        # The derivative of the z fraction with respect to the x
        # fraction lies in [1/ρ,ρ]. A dominant term fixes the endpoint.
        Δ=B>=ρ*A ? A : 2A/(1+sqrt(ρ))
        logD[j], R[j+1]=left.logD-Δ, right.R
        upper[j] = logD[j] - a*log(right.R)
        floor = group_floor(left, right, h, a, noise, effect)
        lower[j] = right.logD - a*log(left.R) + log(floor) + Δ
        left = right
    end
    logD[end], R[end] = left.logD, residual
    upper[end] = left.logD - a*log(residual) + log(bins/(k-1))
    # The lower endpoint bounds the scale ratio. The right residual
    # bounds the variance numerator from below, including on the tail.
    δ=similar(logD)
    for j in eachindex(logD)
        t=T*(j-1)/bins
        q=sqrt(R[j+1])*hypot(inv(noise.width), t/effect.width)
        δ[j]=noise_tilt(a, q)
        upper[j]+=a*log1p(δ[j]/a)-2δ[j]
    end
    regions = proposal_regions(upper, lower)
    if regions===nothing
        return bins<1024 ? group_envelope(s, residual, noise, effect, 1024) : nothing
    end
    logD .+= regions.correction
    # Cancel the common residual normalizer before comparing log densities.
    compressed = merge(s, (; total=length(s.n), df=0))
    return (; s=compressed, M, δ, a, noise, effect, k, logD, R, cdf=regions.cdf)
end

# The coefficient pivots also give the determinant penalty. The
# final row is the response. Leave its unit ridge out of the residual.
function group_proposal_fit(s, σ, τ)
    G, value=shared_system(s.classes, σ, τ)
    R=shared_root(G)
    if R!==nothing
        ss=G[end, end]
        for j in 1:(size(G, 1)-1)
            value+=2log(R[j, j])
            ss-=abs2(R[j, end])
        end
        ss>sqrt(eps())*maximum(abs, G) && return -(s.total*WD.log2π+value+ss)/2, R
    end
    return shared_evidence(s, σ, τ), nothing
end

function propose(rng, g::GroupDrawPlan)
    (; s, M, a, noise, effect, k, logD, R, cdf) = g.plan
    bins = length(cdf)-1
    T = GROUP_RATIO_LIMIT
    for _ in 1:10000
        j = choose_region(rng, cdf)
        d = logD[j]
        ref=R[j+1]
        if j > bins
            u = -log1p(-rand(rng))/(k-1)
            t = T*exp(u)
            d -= k*u
        else
            l, h=T*(j-1)/bins, T*j/bins
            t=l+(h-l)*rand(rng)
            # Interpolate R from below in z. Its inverse Gamma
            # normalizer changes with t, so correct the log weight too.
            w=((h-t)*(h+t))/((h-l)*(h+l))*((1+M*l^2)/(1+M*t^2))
            ref+=w*(R[j]-ref)
            d+=a*log1p((ref-R[j+1])/R[j+1])
        end
        G, tilt=tilted_gamma(rng, a, g.plan.δ[j])
        v = (ref/2) / G
        σ = sqrt(v)
        τ = t*σ
        positive_scale(σ) && positive_scale(τ) && σ <= noise.limit && τ <= effect.limit ||
            continue
        upper = d - s.total*WD.log2π/2 - (s.total-size(s.A, 2))*log(v)/2 - G
        score, root=group_proposal_fit(s, σ, τ)
        ratio=score-upper+tilt
        ratio -= ((σ/noise.width)^2 + (τ/effect.width)^2)/2
        accept_ratio(rng, ratio) || continue
        scales = named_draw(g.sites, σ, τ)
        root===nothing && (root=shared_factor(s, σ, τ))
        return ordered_draw(g.order, draw_shared(g.plan.block, rng, scales, σ, τ, root))
    end
    error("group scale proposal failed to accept a draw")
end

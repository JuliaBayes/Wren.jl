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
        G += c.gram / (1+x)
        logdet += c.count*log1p(x)
    end
    factor = cholesky(Symmetric(Matrix(G)); check=false)
    issuccess(factor) || return nothing
    U = factor.U
    A = UpperTriangular(U[1:(end-1), 1:(end-1)])
    m = A \ U[1:(end-1), end]
    trace = sum(abs2, inv(A))
    R = abs2(U[end, end])
    # Guard the condition of the augmented Gram matrix. Its inverse
    # has trace tr(C) + (1 + ‖m‖²)/R, including near a perfect fit.
    (trace + (1+sum(abs2, m))/R)*maximum(abs, G) < inv(sqrt(eps())) || return nothing
    logD = -logdet/2 - sum(log, diag(A))
    return (; logD, R, location=norm(m), trace)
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

# D = sqrt(det(C)/det(Q)) is the inverse square root determinant on
# the orthogonal complement of X, up to a constant. Both D and R
# decrease with t. Thus D(l) exp(-R(h)/(2v)) bounds the whole interval.
const GROUP_RATIO_LIMIT = 2.0
function group_envelope(s, residual, noise, effect)
    p = size(s.A, 2)
    a = (s.total-p-2)/2
    a > 1 && positive_scale(residual) && isfinite(2/residual) || return nothing
    T = GROUP_RATIO_LIMIT
    # On the tail, -d log(D)/d log(t) is bounded below by the slope
    # from Q alone less at most one per fitted coefficient.
    k = sum(n -> 1-inv(1+(T*n)^2), s.n) - p
    k > 1 || return nothing
    bins = 1024
    logD, R, upper = zeros(bins+1), zeros(bins+1), zeros(bins+1)
    lower = zeros(bins)
    left = group_reference(s.classes, 0.0)
    left === nothing && return nothing
    for j in 1:bins
        h = T*j/bins
        right = group_reference(s.classes, h)
        right === nothing && return nothing
        logD[j], R[j] = left.logD, right.R
        upper[j] = left.logD - a*log(right.R)
        floor = group_floor(left, right, h, a, noise, effect)
        lower[j] = right.logD - a*log(left.R) + log(floor)
        left = right
    end
    logD[end], R[end] = left.logD, residual
    upper[end] = left.logD - a*log(residual) + log(bins/(k-1))
    regions = proposal_regions(upper, lower)
    regions === nothing && return nothing
    logD .+= regions.correction
    # Cancel the common residual normalizer before comparing log densities.
    compressed = merge(s, (; total=length(s.n), df=0))
    return (; s=compressed, a, noise, effect, k, logD, R, cdf=regions.cdf)
end

function propose(rng, g::GroupDrawPlan)
    (; s, a, noise, effect, k, logD, R, cdf) = g.plan
    bins = length(cdf)-1
    T = GROUP_RATIO_LIMIT
    for _ in 1:10000
        j = choose_region(rng, cdf)
        d = logD[j]
        if j > bins
            u = -log1p(-rand(rng))/(k-1)
            t = T*exp(u)
            d -= k*u
        else
            t = T*(j-1+rand(rng))/bins
        end
        v = (R[j]/2) / proposal_gamma(rng, a)
        σ = sqrt(v)
        τ = t*σ
        positive_scale(σ) && positive_scale(τ) && σ <= noise.limit && τ <= effect.limit ||
            continue
        upper = d - s.total*WD.log2π/2 - (s.total-size(s.A, 2))*log(v)/2 - R[j]/(2v)
        ratio = shared_evidence(s, σ, τ) - upper
        ratio -= ((σ/noise.width)^2 + (τ/effect.width)^2)/2
        accept_ratio(rng, ratio) || continue
        scales = named_draw(g.sites, σ, τ)
        return ordered_draw(g.order, restore_block(g.plan.block, rng, scales))
    end
    error("group scale proposal failed to accept a draw")
end

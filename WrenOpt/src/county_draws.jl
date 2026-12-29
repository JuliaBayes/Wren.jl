# With a fixed group prior there is only one unknown scale. Work in
# standard Normal coordinates for both the slopes and the intercepts.
struct CountyDrawPlan{O,S,P} <: JointProposal
    order::O
    sites::S
    plan::P
end

function county_draw_plan(graph, fit)
    (; priors, scope) = graph
    (; σ, α, β, τ, m, raw, scalar, s) = fit
    i, obs = only(graph.data)
    length(priors) == 3 && all(x -> haskey(priors, x), (σ, α, β)) || return nothing
    m isa Real && isfinite(m) && positive_scale(τ) || return nothing
    priors[σ].D === WD.HalfNormal && uses_of(graph, σ, priors[σ].i) == [i] || return nothing
    noise = group_scale_prior(scope, priors[σ])
    noise === nothing && return nothing
    p = length(s.μ)
    n = length(fit.data.counts)
    a = (s.total-p-n-1)/2
    a > 1 || return nothing
    # The first p rows are the within-group QR, followed by its residual.
    # The remaining rows are group means weighted by sqrt(group size).
    R = UpperTriangular(s.A[1:p, 1:p])
    residual = abs(s.b[p+1])
    tol = s.total*eps()
    all(!iszero, diag(R)) && residual > tol*max(norm(s.b), norm(obs.y)) || return nothing
    scale = residual^2/2
    positive_scale(scale) && isfinite(inv(scale)) || return nothing
    rows = (p+2):length(s.b)
    X = s.A[rows, :]
    d = inv.(τ .* s.n[rows])
    b = R \ s.b[1:p]
    center = [b; d .* (s.b[rows] - X*b)]
    # The inverse design has block columns W and [0; Diagonal(d)].
    # Their outer products give the least squares covariance multiplier C.
    B = inv(R)
    W = [B; -d .* (X*B)]
    trace = sum(abs2, W) + sum(abs2, d)
    tol*sqrt(trace)*hypot(norm(s.A), τ*norm(s.n)) < 1 || return nothing
    groups = (p+1):(p+n)
    u = transpose(W)*center
    w = d .* center[groups]
    shift = W*u
    shift[groups] .+= d .* w
    precision = inv(noise.width)^2
    penalty = precision - (sum(abs2, u) + sum(abs2, w))
    penalty >= 0 || return nothing
    # log det(I+vC) ≤ v tr(C). Jensen then bounds the acceptance
    # probability from below using E[v] under the inverse gamma.
    -(precision+trace)*scale/(2*(a-1)) > log(0.01) || return nothing
    μ = [s.μ; fill(raw ? 0.0 : m, n)]
    width = [s.τ; fill(raw ? 1.0 : τ, n)]
    slopes = scalar ? 1 : (1:p)
    plan = (;
        W,
        d,
        shift,
        center,
        penalty,
        μ,
        width,
        slopes,
        groups,
        proposal=WD.InverseGamma(a, scale),
    )
    order = Val(Tuple(sort!(collect(keys(priors)); by=x -> priors[x].i)))
    return CountyDrawPlan(order, Val((σ, α, β)), plan)
end

function propose(rng, g::CountyDrawPlan)
    (; W, d, shift, center, penalty, μ, width, slopes, groups, proposal) = g.plan
    for _ in 1:10000
        v = proposal_variance(rng, proposal)
        positive_scale(v) || continue
        σ = sqrt(v)
        # Tilt the flat regression conditional by the linear term in the
        # Normal prior. The displacement has mean -v C center and covariance
        # vC. Only its squared length and the residual scale penalty remain.
        δ = W*randn(rng, size(W, 2))
        δ[groups] .+= d .* randn(rng, length(d))
        δ .= σ .* δ .- v .* shift
        accept_ratio(rng, -(sum(abs2, δ) + v*penalty)/2) || continue
        δ .= μ .+ width .* (center .+ δ)
        return ordered_draw(g.order, named_draw(g.sites, σ, δ[groups], δ[slopes]))
    end
    error("group regression proposal failed to accept a draw")
end

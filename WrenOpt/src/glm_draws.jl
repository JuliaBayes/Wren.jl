# A fixed-design logit or log-link count regression has a smooth convex
# negative log density inside the coefficient bounds. Use the curvature at
# one point to bound the entire density, including the tails.
struct GLMDrawPlan{O,S,P} <: JointProposal
    order::O
    sites::S
    plan::P
end

# Among the supported design terms only a matrix product or a weighted
# column gives a vector. A sum of indexed scalar coefficients stays scalar.
function vector_predictor(x)
    isexpr(x, :call, 3) || return false
    op, a, b = x.args
    return op in (:*, :.*) ||
           (op in (:.+, :.-) && (vector_predictor(a) || vector_predictor(b)))
end

function glm_predictor(graph, i, obs)
    (; scope, priors, stmts) = graph
    (; idx, args, y) = obs
    n = length(y)
    η = last(args)
    alias = idx === nothing ? nothing : indexed(η, idx)
    j = i
    if alias isa Symbol && !haskey(priors, alias)
        alias !== idx && get(scope.writes, alias, 0) == 1 && !haskey(scope.args, alias) ||
            return nothing
        j = previous_statement(stmts, i)
        j === nothing && return nothing
        η = syntax(assigned_expression(stmts[j], alias))
    elseif idx !== nothing
        η = row_predictor(scope, η, idx, n)
    else
        η isa Symbol || return nothing
    end
    η === nothing && return nothing
    return η, j
end

# Parse the fixed design and priors once for both ordinary regressions
# and regressions with separate random effects.
function glm_coefficients(graph, η, j, obs, exclude=())
    (; scope, priors) = graph
    idx = obs.idx
    n = length(obs.y)
    d=0
    for (name, p) in priors
        name in exclude && continue
        name !== idx && p.D in (WD.Normal, WD.Flat, WD.Uniform) || return nothing
        p.shape==() || (p.shape isa Tuple{Int} && 1<=only(p.shape)<=16) || return nothing
        d += isempty(p.shape) ? 1 : only(p.shape)
        d<=16 || return nothing
    end
    d>0 || return nothing
    design = design_blocks(scope, η, n)
    design === nothing && return nothing
    all(x -> haskey(priors, x), keys(design.blocks)) || return nothing
    names = sort!(collect(keys(design.blocks)); by=x -> priors[x].i)
    length(names) + length(exclude) == length(priors) || return nothing
    any(in(exclude), names) && return nothing
    X = hcat((design.blocks[x] for x in names)...)
    size(X, 2)==d || return nothing
    μ, precision = zeros(d), zeros(d)
    lo, hi = fill(-Inf, d), fill(Inf, d)
    sites = Union{Int,UnitRange{Int}}[]
    start = 1
    for name in names
        p = priors[name]
        p.i < j && uses_of(graph, name, p.i)==[j] || return nothing
        a = map(x->fixed(scope, x), p.rhs.args[2:end])
        all(x->x isa Union{Int,Float64} && isfinite(x), a) || return nothing
        law = p.D(a...)
        k = size(design.blocks[name], 2)
        cols = start:(start+k-1)
        if law isa WD.Normal
            positive_scale(law.σ) || return nothing
            μ[cols] .= law.μ
            precision[cols] .= abs2(inv(Float64(law.σ)))
            positive_scale(precision[start]) && small_design(law.μ/law.σ) || return nothing
        elseif law isa WD.Uniform
            law.a < law.b && positive_scale(law.b-law.a) || return nothing
            lo[cols] .= law.a
            hi[cols] .= law.b
        end
        push!(sites, p.shape==() ? start : cols)
        start += k
    end
    return (; X, μ, precision, lo, hi, sites=Tuple(sites), names=Tuple(names), design.bound)
end

# The distinct design rows are a change of coordinates when they
# form an invertible square matrix. Keep the original site order.
function saturated_design(X, bound)
    d=size(X, 2)
    cells=distinct_values(eachrow(X); limit=d)
    cells===nothing && return nothing
    rows, ids=cells
    length(rows)==d || return nothing
    U=stack(rows; dims=1)
    values=svdvals(U)
    last(values)>sqrt(eps())*first(values) || return nothing
    B=inv(U)
    norm(U*B-I)<1e-10 && small_design(B, bound) || return nothing
    return B, ids
end

struct CellDrawPlan{O,S} <: JointProposal
    order::O
    sites::S
    B::Matrix{Float64}
    counts::Vector{Float64}
    failures_or_exposure::Vector{Float64}
    logit::Bool
end

# With flat priors the constant Jacobian drops out. Each logit gives
# a Beta law in probability space. Each log rate gives a Gamma law.
function cell_draw_plan(coeff, y, trials)
    (; X, bound, precision, lo, sites, names)=coeff
    all(iszero, precision) && all(isinf, lo) || return nothing
    cells=saturated_design(X, bound)
    cells===nothing && return nothing
    B, ids=cells
    a, b=zeros(size(B, 1)), zeros(size(B, 1))
    for i in eachindex(ids)
        j=ids[i]
        a[j]+=y[i]
        b[j]+=trials===nothing ? 1.0 : trials[i]-y[i]
    end
    all(positive_scale, a) && all(positive_scale, b) || return nothing
    return CellDrawPlan(Val(names), sites, B, a, b, trials!==nothing)
end

function propose(rng, p::CellDrawPlan)
    η=map(p.counts, p.failures_or_exposure) do a, b
        log(proposal_gamma(rng, a))-log(p.logit ? proposal_gamma(rng, b) : b)
    end
    x=p.B*η
    return named_draw(p.order, map(s->x[s], p.sites)...)
end

function glm_draw_plan(graph, i, obs, deferred=0)
    scope = graph.scope
    (; D, y, args, idx) = obs
    length(args) == (D === WD.BinomialLogit ? 2 : 1) || return nothing
    y isa Union{Vector,BitVector} && all(valid_count, y) || return nothing
    n = length(y)
    n > 0 || return nothing
    trials = if D === WD.PoissonLog
        nothing
    else
        counts = D === WD.BernoulliLogit ? 1 : trial_counts(scope, first(args), idx, n)
        counts === nothing && return nothing
        t = counts isa Integer ? fill(Float64(counts), n) : Float64.(counts)
        all(y .<= t) && small_design(t) || return nothing
        t
    end
    small_design(y) || return nothing
    input = glm_predictor(graph, i, obs)
    input === nothing && return nothing
    η, j = input
    if D !== WD.BernoulliLogit && isexpr(η, :call, 3) && first(η.args) === :.+
        mixed =
            D === WD.PoissonLog ? poisson_draw_plan(graph, i, obs, j, η, deferred) :
            binomial_draw_plan(graph, i, obs, j, η, trials)
        mixed === nothing || return mixed
    end
    deferred == 0 && (i == j || vector_predictor(η)) || return nothing
    coeff = glm_coefficients(graph, η, j, obs)
    coeff === nothing && return nothing
    (; X, μ, precision, lo, hi, sites, names, bound) = coeff
    cells=cell_draw_plan(coeff, y, trials)
    cells===nothing || return cells
    plan = glm_envelope(X, Float64.(y), trials, μ, precision, lo, hi)
    plan === nothing && return nothing
    small_design(plan.β, bound) && small_design(plan.B, bound) || return nothing
    return GLMDrawPlan(Val(names), sites, plan)
end

# Identical predictors share one nonlinear term. Sum binomial trials
# or put the log of the Poisson exposure in the linear predictor.
function glm_cells(X, y, trials)
    # A single high-cardinality column can rule out grouping without hashing rows.
    for col in eachcol(X)
        too_many_values(identity, col, size(X, 1)÷2) && return (X, y, trials, nothing)
    end
    cells=distinct_values(eachrow(X))
    cells===nothing && return (X, y, trials, nothing)
    rows, ids=cells
    totals=zeros(length(rows))
    weights=zeros(length(rows))
    for i in eachindex(ids)
        j=ids[i]
        totals[j]+=y[i]
        weights[j]+=trials===nothing ? 1.0 : trials[i]
    end
    offset=trials===nothing ? log.(weights) : nothing
    return stack(rows; dims=1), totals, trials===nothing ? nothing : weights, offset
end

function glm_center(X, y, trials, μ, precision, offset=nothing)
    β=copy(μ)
    η, w, error=ntuple(_->Vector{Float64}(undef, length(y)), 3)
    p=trials===nothing ? nothing : similar(η)
    WX=similar(X)
    for _ in 1:32
        mul!(η, X, β)
        offset===nothing || (η.+=offset)
        all(isfinite, η) || return nothing
        if trials === nothing
            w .= exp.(η)
            error .= w .- y
        else
            @inbounds for i in eachindex(η, y, trials)
                p[i]=inv(1+exp(abs(η[i])))
                mass=trials[i]*p[i]
                w[i]=mass*(1-p[i])
                error[i]=ifelse(η[i]>0, (trials[i]-y[i])-mass, mass-y[i])
            end
        end
        all(isfinite, w) || return nothing
        WX .= w .* X
        H = transpose(X)*WX + Diagonal(precision)
        factor = cholesky(Symmetric(H); check=false)
        issuccess(factor) || return nothing
        gradient = transpose(X)*error + precision .* (β .- μ)
        g = factor.L \ gradient
        if norm(g) < 1e-6
            return (; β, η, w, g, probs=p, B=inv(factor.U))
        end
        step = factor.U \ g
        mul!(η, X, step)
        β .-= step .* min(1.0, 2/maximum(abs, η))
    end
    return nothing
end

# Along a unit ray in the whitened coordinates, each row's log curvature
# changes at a rate no greater than its transformed length M. Integrate
# exp(±Mr) twice to bound F(β) - F(center) - g'z at radius r.
function glm_bound(x, r)
    q = x*r
    abs(q)<1e-4 && return r^2*evalpoly(q, (0.5, 1/6, 1/24, 1/120))
    return (expm1(q)-q)/x^2
end

# Write v for the distinct products z[i]*z[j]. One Gram matrix gives
# the cubic term v'Tz and the fourth-order bound v'Qv for every proposal.
# Build it in blocks so temporary storage stays below 256 KiB.
function glm_terms(A, η, w, probs, trials)
    n, d=size(A)
    m=d*(d+1)÷2
    r=min(n, max(1, 32768÷(m+d)))
    P=Matrix{Float64}(undef, r, m+d)
    G=zeros(m+d, m+d)
    for from in 1:r:n
        b=min(n-from+1, r)
        for i in 1:b
            row=from+i-1
            q=trials===nothing ? sqrt(w[row]) : sqrt(trials[row]/8)
            h = if trials===nothing
                q
            elseif iszero(q)
                0.0
            else
                -w[row]*copysign(1-2probs[row], η[row])/q
            end
            idx=0
            for j in 1:d
                v=A[row, j]
                P[i, m+j]=h*v
                for l in 1:j
                    idx+=1
                    P[i, idx]=q*v*A[row, l]*(j==l ? 1 : 2)
                end
            end
        end
        rows=view(P, 1:b, :)
        mul!(G, transpose(rows), rows, 1.0, 1.0)
    end
    return G[1:m, (m+1):end], G[1:m, 1:m]
end

function glm_envelope(X, y, trials, μ, precision, lo, hi)
    X, y, trials, offset=glm_cells(X, y, trials)
    center = glm_center(X, y, trials, μ, precision, offset)
    center === nothing && return nothing
    (; β, η, w, g, B) = center
    A = X*B
    d = length(β)
    lengths = vec(sum(abs2, A; dims=2))
    M = sqrt(maximum(lengths))
    δ = norm(g)
    prior = transpose(B)*Diagonal(precision)*B
    H = transpose(A)*(w .* A) + prior
    tol = 1e-8
    norm(H-I) < tol/2 && positive_scale(M) || return nothing
    # Each row's log curvature has slope at most its length. For
    # logits the slope can grow by at most length²/2 per unit distance.
    # Integrate to t, then average the decay rates by curvature (Jensen).
    t=sqrt(d)
    probs=center.probs
    h=sqrt.(lengths)
    if probs!==nothing
        @. h*=min(1, 1-2probs+t*h/4)
    end
    P=transpose(A)*((w .* h) .* A)
    all(isfinite, P) || return nothing
    rate=min(M, first(svdvals(P))/(1-tol)+tol)
    positive_scale(rate) || return nothing
    # Convexity extends the tangent at t to the whole ray. The early
    # radial test needs a global curvature bound even beyond t.
    m=trials===nothing ? rate : M
    slope = -(1-tol)*expm1(-rate*t)/rate
    λ = slope-δ
    λ>0 || return nothing
    c = slope*t-(1-tol)*glm_bound(-rate, t)
    # Integrate a lower bound over shells inside the box. Decline a
    # proposal if we cannot guarantee at least one percent acceptance.
    distance = min.(β .- lo, hi .- β)
    radius = minimum(distance ./ norm.(eachrow(B)))
    radius>0 || return nothing
    h = min(radius, 2t+2)/64
    # On a sphere odd terms vanish. Bound the mean loss using
    # E[(a'u)^4]=3||a||^4/(d(d+2)) for uniform unit u, or the
    # Poisson bound E[exp(a'u)] <= exp(||a||^2/(2d)).
    fourth=trials===nothing ? nothing : dot(trials, abs2.(lengths))/(192*d*(d+2))
    mass = sum(1:64) do j
        r = j*h
        f=if fourth===nothing
            b=max(M^2*r^2/(2d), eps())
            (1+tol)*r^2/2*(expm1(b)/b)
        else
            (1+tol)*r^2/2+fourth*r^4
        end
        f=min((1+tol)*glm_bound(M, r)+δ*r, f)
        (r^d-(r-h)^d)*exp(-f-c)
    end
    mass*exp(d*log(λ)-WD.loggamma(d+1.0)) > 0.01 || return nothing
    T, Q=glm_terms(A, η, w, probs, trials)
    all(isfinite, T) && all(isfinite, Q) || return nothing
    return (;
        β,
        B,
        A=permutedims(A),
        η,
        w,
        trials,
        prior,
        g,
        M,
        m,
        δ,
        λ,
        c,
        lo,
        hi,
        probs,
        Q,
        T,
        tol,
    )
end

# Evaluate the change from the center row by row to retain small residuals.
function glm_difference(plan, z)
    (; A, η, w, trials, prior, g) = plan
    value = dot(g, z) + dot(z, prior, z)/2
    for i in eachindex(η)
        u = dot(view(A, :, i), z)
        if trials===nothing
            value += u>600 ? exp(η[i]+u)-w[i]*(1+u) : w[i]*(expm1(u)-u)
        else
            v = η[i]>0 ? -u : u
            p = plan.probs[i]
            l = v>600 ? WD.log1pexp(v-abs(η[i]))-WD.log1pexp(-abs(η[i])) : log1p(p*expm1(v))
            value += trials[i]*(l-p*v)
        end
    end
    return value
end

# Per trial the fourth derivative of the logit loss lies in [-1/8,1/24].
# Poisson curvature can grow by at most exp(M*r) along the segment.
function glm_accept(p, z, r, u, v)
    k=0
    for i in eachindex(z), j in 1:i
        k+=1
        v[k]=z[i]*z[j]
    end
    approx = dot(p.g, z)+r^2/2+dot(v, p.T, z)/6
    # The Poisson fourth derivative is nonnegative.
    p.trials===nothing && approx-u>p.tol*r^2/2 && return false
    multiplier=p.trials===nothing ? exp(p.M*r) : (u>approx ? 1/3 : 1.0)
    q=dot(v, p.Q, v)
    error=p.tol*r^2/2+multiplier*q/24
    q>=0 && error<abs(approx-u) && return u>approx
    return u>=glm_difference(p, z)
end

# Each call owns its workspace. Indexing x by a site's range copies
# that block so later proposals cannot change an earlier draw.
glm_scratch(p) = (; z=similar(p.β), v=Vector{Float64}(undef, size(p.Q, 1)), x=similar(p.β))

function independent_draws(rng, ::Model, m::GLMDrawPlan, n)
    scratch=glm_scratch(m.plan)
    return [propose(rng, m, scratch) for _ in 1:n]
end

function propose(rng, model::GLMDrawPlan, scratch=glm_scratch(model.plan))
    (; z, v, x)=scratch
    p = model.plan
    (; β, B, m, δ, λ, c, lo, hi) = p
    d = length(β)
    for _ in 1:10000
        r = proposal_gamma(rng, d)/λ
        # Use the same uniform for both bounds and the exact test.
        u = λ*r-c-log_uniform(rng)
        u >= (1-p.tol)*glm_bound(-m, r)-δ*r || continue
        for i in eachindex(z)
            z[i]=randn(rng)
        end
        z .*= r/norm(z)
        glm_accept(p, z, r, u, v) || continue
        mul!(x, B, z)
        x .+= β
        all(i->lo[i]<=x[i]<=hi[i], eachindex(x)) || continue
        return named_draw(model.order, map(s->x[s], model.sites)...)
    end
    error("regression proposal failed to accept a draw")
end

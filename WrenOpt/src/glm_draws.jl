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

function glm_center(X, y, trials, μ, precision)
    β = copy(μ)
    for _ in 1:32
        η = X*β
        all(isfinite, η) || return nothing
        if trials === nothing
            w = exp.(η)
            error = w .- y
        else
            p = @. inv(1 + exp(abs(η)))
            w = @. trials*p*(1-p)
            error = @. ifelse(η>0, (trials-y)-trials*p, trials*p-y)
        end
        all(isfinite, w) || return nothing
        H = transpose(X)*(w .* X) + Diagonal(precision)
        factor = cholesky(Symmetric(H); check=false)
        issuccess(factor) || return nothing
        gradient = transpose(X)*error + precision .* (β .- μ)
        g = factor.L \ gradient
        if norm(g) < 1e-6
            return (; β, η, w, g, B=inv(factor.U))
        end
        step = factor.U \ g
        β .-= step .* min(1.0, 2/maximum(abs, X*step))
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

function glm_envelope(X, y, trials, μ, precision, lo, hi)
    center = glm_center(X, y, trials, μ, precision)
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
    # Jensen's inequality tightens the lower bound. Along a unit
    # direction the curvature-weighted mean squared row projection is
    # at most ||K|| / (1-tol). A single long row need not set the rate.
    K = transpose(A)*((w .* lengths) .* A)
    m = min(M, sqrt(norm(K)/(1-tol)))
    positive_scale(m) || return nothing
    # A tangent to the lower bound is an exponential envelope. In d
    # dimensions its radius has a Gamma distribution.
    t = sqrt(d)
    slope = -(1-tol)*expm1(-m*t)/m
    λ = slope-δ
    λ>0 || return nothing
    c = slope*t-(1-tol)*glm_bound(-m, t)
    # Integrate a lower bound over shells inside the box. Decline a
    # proposal if we cannot guarantee at least one percent acceptance.
    distance = min.(β .- lo, hi .- β)
    radius = minimum(distance ./ norm.(eachrow(B)))
    radius>0 || return nothing
    h = min(radius, 2t+2)/64
    mass = sum(1:64) do j
        r = j*h
        (r^d-(r-h)^d)*exp(-(1+tol)*glm_bound(M, r)-δ*r-c)
    end
    mass*exp(d*log(λ)-WD.loggamma(d+1.0)) > 0.01 || return nothing
    third = trials===nothing ? w : @. -w*tanh(η/2)
    T = stack(eachcol(A)) do col
        transpose(A)*((third .* col) .* A)
    end
    # For logit links the absolute fourth derivative per trial never
    # exceeds 1/8, even far from the center.
    remainder = trials===nothing ? K : transpose(A)*((trials .* lengths ./ 8) .* A)
    probs = trials===nothing ? nothing : @. inv(1+exp(abs(η)))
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
        remainder,
        probs,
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

# The fourth derivative is bounded by the local curvature. Test the same
# uniform against both sides of the Taylor remainder before reading rows.
function glm_accept(p, z, r, u)
    third = sum(k -> z[k]*dot(z, view(p.T, :, :, k), z), eachindex(z))
    approx = dot(p.g, z) + r^2/2 + third/6
    multiplier = p.trials===nothing ? exp(p.M*r) : 1.0
    error = r^2*(p.tol/2 + multiplier*dot(z, p.remainder, z)/24)
    0 <= error < abs(approx-u) && return u>approx
    return u>=glm_difference(p, z)
end

function propose(rng, model::GLMDrawPlan)
    p = model.plan
    (; β, B, m, δ, λ, c, lo, hi) = p
    d = length(β)
    for _ in 1:10000
        r = proposal_gamma(rng, d)/λ
        # Use the same uniform for both bounds and the exact test.
        u = λ*r-c-log_uniform(rng)
        u >= (1-p.tol)*glm_bound(-m, r)-δ*r || continue
        z = randn(rng, d)
        z .*= r/norm(z)
        glm_accept(p, z, r, u) || continue
        x = β + B*z
        all(i->lo[i]<=x[i]<=hi[i], eachindex(x)) || continue
        return named_draw(model.order, map(s->x[s], model.sites)...)
    end
    error("regression proposal failed to accept a draw")
end

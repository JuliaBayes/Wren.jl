# For a squared exponential covariance, separate the total marginal
# variance t from the fraction due to the signal. Bound an interval of
# length scales with two eigensystems. An accepted draw still uses the
# full covariance and its original positive-definiteness check.
struct GPDrawPlan{O,S,P} <: JointProposal
    order::O
    sites::S
    plan::P
end

function gp_draw_plan(model)
    original=original_statements(model)
    any(x->x isa Matrix{<:Union{Int,Float64}}, values(model.args)) || return nothing
    count(is_statement, original) in (6, 7) || return nothing
    count(s->isexpr(s, :(=), 2), original)==2 || return nothing
    terms=covariance_statements(model, original)
    terms===nothing && return nothing
    (; scope, stmts, guard, prefix)=terms
    length(stmts)==6 || return nothing
    samples=stmts[1:3]
    all(
        s->s isa Sample && s.lhs isa Symbol && !haskey(scope.conditioned, s.lhs),
        samples,
    ) || return nothing
    names=Tuple(s.lhs for s in samples)
    covariance, factor=stmts[4], stmts[5]
    all(s->isexpr(s, :(=), 2) && first(s.args) isa Symbol, (covariance, factor)) ||
        return nothing
    K, expr=covariance.args
    L, F=factor.args
    if guard!==nothing
        prefix==5 && calls_on(scope, first(guard.args), issuccess, L) || return nothing
        calls(scope, F, cholesky, 2) &&
        syntax(F.args[2])==Expr(:parameters, Expr(:kw, :check, false)) || return nothing
    else
        calls(scope, F, cholesky, 1) || return nothing
    end
    calls_on(scope, last(F.args), Symmetric, K) || return nothing
    calls(scope, expr, +, 2) || return nothing
    _, kernel, term=expr.args
    calls(scope, term, *, 2) && binding(scope, last(term.args))===I || return nothing
    σ=term.args[2]
    squared=calls(scope, σ, ^, 2) && last(σ.args)===2
    squared && (σ=σ.args[2])
    args=kernel_args(scope, syntax(kernel))
    args===nothing && return nothing
    sites=(args.l, args.s, σ)
    issetequal(names, sites) || return nothing
    laws=map(sites, (WD.Gamma, WD.HalfNormal, WD.HalfNormal)) do x, D
        prior=site_call(scope, samples[findfirst(==(x), names)]; inference=true)
        prior!==nothing && prior.D===D && prior.shape==() || return nothing
        return fixed_scale_law(scope, prior)
    end
    any(isnothing, laws) && return nothing
    distances=fixed(scope, args.d)
    distances isa Matrix{<:Union{Int,Float64}} || return nothing
    obs=observation(scope, last(stmts))
    obs!==nothing &&
    obs.site isa Union{Observe,Sample} &&
    obs.D===WD.MvNormalScale &&
    obs.y isa Vector{Float64} &&
    length(obs.args)==2 || return nothing
    center, scale=obs.args
    isexpr(scale, :., 2) && first(scale.args)===L && last(scale.args)==QuoteNode(:L) ||
        return nothing
    if calls(scope, center, zeros, 1)
        dimensions(scope, last(center.args))==length(obs.y) || return nothing
        y=obs.y
    else
        μ=fixed(scope, center)
        μ isa Vector{Float64} && length(μ)==length(obs.y) || return nothing
        y=obs.y .- μ
    end
    p=gp_envelope(y, distances, laws..., squared)
    p===nothing && return nothing
    return GPDrawPlan(Val(names), Val(sites), p)
end

struct GPCell
    a::Float64
    b::Float64
    z0::Float64
    z1::Float64
    beta::Float64
    h::Float64
    offset::Float64
    peak::Float64
    logdet::Float64
end

gp_prior(p, r) = p.power*log(r) - p.rate*r
gp_det(p, r) = p.logC - p.spread/r^2 - 2*p.pairs*log(r)

function gp_spectrum(p, r)
    if iszero(r)
        return (; r, d=ones(p.n), v=abs2.(p.y))
    end
    E = eigen(Symmetric(exp.(-0.5 .* p.D ./ r^2)))
    return (; r, d=E.values, v=abs2.(E.vectors' * p.y))
end

gp_fraction(p, z) = p.squared ? sinpi(z/2)^2 : z^2

function gp_cell(p, left, right, z0, z1)
    a, b = left.r, right.r
    w, W = gp_fraction(p, z0), gp_fraction(p, z1)
    # In 1D, Fourier densities give (a/b) K_b <= K_rho <= (b/a) K_a.
    # For C = (1-w)I + w K_rho, logdet C falls with rho (Schur
    # product) and w (concavity and trace). Bound y'C^-1 y at each end.
    pad = 64 * p.n * eps(Float64)
    use_lower = a > 0 && 1-W > p.n * sqrt(eps(Float64))
    logD = logU = qlo = hi0 = hi1 = 0.0
    for i in 1:p.n
        L, U = right.d[i] - pad, left.d[i] + pad
        logD += log((1-W) + W*max(0.0, L))
        logU += log((1-w) + w*U)
        x = U*(b/a)
        qlo += left.v[i] / (x >= 1 ? (1-W) + W*x : (1-w) + w*x)
        if use_lower
            hi0 += right.v[i] / ((1-w) + w*L*(a/b))
            hi1 += right.v[i] / ((1-W) + W*L*(a/b))
        end
    end
    logD = max(logD, gp_det(p, b))
    beta = max(qlo, p.yy/p.n)/2

    # For variance σ, (α,σ)=(z√t, (1-z²)t) has Jacobian √t.
    # For variance σ², polar coordinates have constant Jacobian π/4.
    # In each case t^(-k-1) remains. Propose IG(k+d,β) and bound
    # t^d exp(-At-Bt²) by its maximum over all positive t.
    A, B = p.squared ? (w*p.A+(1-W)*p.B, 0.0) : (w*p.A, (1-W)^2*p.B)
    # Place the maximum near the typical variance β/(k+d-1/2).
    # Any d works. The lower limit keeps both inverse Gamma moments finite.
    q = p.k-0.5
    x = min(beta/q, sqrt(beta/A), cbrt(beta/(2B)))
    for _ in 1:3
        x -= (x*(q+x*(A+2B*x))-beta)/(q+x*(2A+6B*x))
    end
    d=clamp(x*(A+2B*x), max(0.01, 2.1-p.k), 32.0)
    h=p.k+d
    u = 2*d / (A + sqrt(A^2 + 8*B*d))
    offset = A*u + B*u^2 - d*log(u)
    peak = gp_prior(p, clamp(p.mode, a, b))
    mass = log((b-a)*(z1-z0)) + peak - logD/2 - offset - h*log(beta) + WD.loggamma(h)
    lower = -Inf
    if use_lower
        # Jensen under the proposal. E[1/t]=1/v and E[log t] >= log v.
        # The upper bound on the quadratic is convex in z^2.
        v = beta/h
        A1 = p.A*h/(h-1)
        B1 = p.B*h/(h-1)
        noise = p.squared ? (1-w)*B1*v : (1-w)^2*B1*v^2*h/(h-2)
        loss = (max(hi0, hi1)/2 - beta)/v + W*A1*v + noise
        lower =
            mass + min(gp_prior(p, a), gp_prior(p, b)) - peak - (logU-logD)/2 +
            offset +
            d*log(v) - loss
    end
    return GPCell(a, b, z0, z1, beta, h, offset, peak, logD), mass, lower
end

function gp_envelope(y, distances, length_law, signal, noise, squared)
    n, yy = length(y), dot(y, y)
    6<=n<=64 && 0<yy<Inf && size(distances)==(n, n) || return nothing
    shape, scale = length_law.α, length_law.θ
    shape>1 || return nothing
    # The spectral bound below requires squared distances on a line.
    D = Matrix{Float64}(distances)
    all(v -> 0 <= v < Inf, D) || return nothing
    x = sqrt.(D[:, argmax(D)[1]])
    all((x[i]-x[j])^2 == D[i, j] for i in 1:n, j in 1:n) || return nothing
    minimum(diff(sort(x))) > sqrt(eps(Float64))*maximum(x) || return nothing

    # Retain powers 0,...,n-1 in the Taylor features of exp(x_i*x_j/r^2).
    # Their squared Vandermonde determinant bounds det(K_r) even as r -> Inf.
    pairs = n*(n-1)/2
    logC = sum(2*log(abs(x[i]-x[j])) - log(j) for i in 2:n for j in 1:(i-1))
    spread = sum(abs2, x .- sum(x)/n)
    power, rate, h = shape-1, inv(scale), n-3.0+squared
    k=h/2
    A, B = 0.5/signal.σ^2, 0.5/noise.σ^2
    mode = power/rate
    R = max(5*(power + pairs), 16*shape) / rate
    lambda = rate - (power + pairs)/R
    all(positive_scale, (A, B, mode^2, R^2, lambda, spread)) || return nothing
    nr, nz=32, 64
    p = (; y, D, yy, n, pairs, logC, spread, power, rate, mode, k, A, B, lambda, squared)
    cells = Vector{GPCell}(undef, nr*nz+1)
    upper = Vector{Float64}(undef, length(cells))
    lower = similar(upper)
    left = gp_spectrum(p, 0.0)
    z = [1.0 - (1.0 - i/nz)^3 for i in 0:nz]
    # Uniform spacing of rho/(rho+mode) up to R.
    for i in 1:nr
        b = i == nr ? R : mode*i / (nr*(1+mode/R)-i)
        b > left.r && positive_scale(b^2) || return nothing
        right = gp_spectrum(p, b)
        for j in 1:nz
            l = (i-1)*nz+j
            cells[l], upper[l], lower[l] = gp_cell(p, left, right, z[j], z[j+1])
        end
        left = right
    end

    # Tail: q >= ||y||^2/n and log(r/R) <= (r-R)/R. Completing the square
    # in sigma gives A*alpha^2 + B*sigma^2 >= A*t - A^2/(4B).
    beta, peak, logD = yy/(2n), gp_prior(p, R), gp_det(p, R)
    offset = squared ? k-k*log(k/min(A, B)) : k-k*log(k/A)-A^2/(4B)
    cells[end] = GPCell(R, Inf, 0.0, 1.0, beta, h, offset, peak, logD)
    upper[end] = peak - logD/2 - h*log(beta) - offset - log(lambda)+WD.loggamma(h)
    lower[end] = -Inf
    all(isfinite, upper) || return nothing
    table = proposal_table!(upper)
    table===nothing && return nothing
    slack = 64eps(Float64)^(2/3)
    floor = sum(x -> exp(x-table.logmass), lower)*exp(-slack)
    0.01<=floor<=1 || return nothing
    return (; p..., cells, table, slack, floor)
end


function gp_prefilter(s, c, i, rho, alpha, sigma, t)
    # The remaining quadratic and determinant corrections are nonpositive.
    # In the tail, combine the gamma prior with the determinant correction.
    g = isinf(c.b) ? 0.0 : gp_prior(s, rho) - c.peak
    return g + c.offset + (c.h-s.k)*log(t) - s.A*alpha^2 - s.B*sigma^2 -
           s.table.correction[i]
end

function gp_score!(M, v, s, c, rho, alpha, sigma, t)
    # Calculate the actual covariance, including the failed-Cholesky branch.
    @inbounds for j in 1:s.n
        for i in 1:(j-1)
            M[i, j] = alpha^2 * exp(-0.5*s.D[i, j]/rho^2)
        end
        M[j, j] = alpha^2 + (s.squared ? sigma^2 : sigma)
    end
    F = cholesky!(Symmetric(M); check=false)
    issuccess(F) || return -Inf
    ldiv!(F.U', copyto!(v, s.y))
    ld = -s.n*log(t)
    @inbounds for i in 1:s.n
        ld += 2*log(M[i, i])
    end
    g = isinf(c.b) ? gp_prior(s, rho) - c.peak + s.lambda*(rho-c.a) : 0.0
    return g + (c.logdet-ld)/2 + c.beta/t - dot(v, v)/2
end

# Allocate the covariance and the triangular solve workspace once per
# call. Neither a rejected proposal nor a new draw needs a fresh matrix.
function independent_draws(rng, ::Model, m::GPDrawPlan, n)
    M, v = similar(m.plan.D), similar(m.plan.y)
    return [gp_draw!(rng, M, v, m) for _ in 1:n]
end

function gp_draw!(rng, M, v, m)
    s=m.plan
    for _ in 1:10000
        i = choose_region(rng, s.table.cdf)
        c = s.cells[i]
        rho = c.a+(isinf(c.b) ? -log1p(-rand(rng))/s.lambda : (c.b-c.a)*rand(rng))
        z = c.z0+(c.z1-c.z0)*rand(rng)
        t = c.beta/proposal_gamma(rng, c.h)
        if s.squared
            a, b=sincospi(z/2)
            alpha, sigma=a*sqrt(t), b*sqrt(t)
        else
            alpha, sigma=z*sqrt(t), (1-z^2)*t
        end
        all(positive_scale, (rho, alpha, sigma)) || continue
        pre = gp_prefilter(s, c, i, rho, alpha, sigma, t)
        logu = log_uniform(rng)
        # Near zero noise a rounded determinant can undershoot its bound.
        # Always check the full ratio in those cells.
        1-gp_fraction(s, c.z1)>s.n*sqrt(eps()) && logu>=pre && continue
        ratio = pre+gp_score!(M, v, s, c, rho, alpha, sigma, t)
        ratio<=s.slack || error("invalid Gaussian process bound")
        if logu<ratio-s.slack
            return ordered_draw(m.order, named_draw(m.sites, rho, alpha, sigma))
        end
    end
    error("Gaussian process proposal failed to accept a draw")
end

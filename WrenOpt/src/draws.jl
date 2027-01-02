"""
    posterior_draws(rng, model, n)

Return a vector of `n` independent parameter draws given the current observations.
Use the normalized conjugate posterior when available. Rejection sampling
also covers Laplace locations, some Gaussian regressions with Laplace slopes, generalized
linear models, two-component Dirichlet mixtures, capture histories,
ARMA models and Gaussian processes without a known normalizing constant.
Throw `ArgumentError` when neither method applies. Use `marginalize` to retain
the parameters that need a sampler.
"""
function posterior_draws(rng::WrenCore.AbstractRNG, model::Model, n::Integer)
    n >= 0 || throw(ArgumentError("expected a nonnegative draw count"))
    graph, plan = draw_setup(model)
    if plan === nothing
        # A conjugate scale can precede its coefficients in the posterior
        # even when the original model declares the coefficients first.
        post = posterior_model(model, graph)
        order = source_order(graph.priors)
        source=conditional_source(rng)
        return [ordered_draw(order, WrenCore.parameters(post, source)) for _ in 1:n]
    end
    return independent_draws(rng, model, plan, n)
end

function independent_draws(rng, model::Model, plan, n)
    return independent_draws(rng, marginalize(model).reconstruct, plan, n)
end

function independent_draws(rng, restore::Reconstruction, plan, n)
    return [direct_parameters(restore, rng, plan) for _ in 1:n]
end

# These proposals already supply every parameter in source order.
abstract type JointProposal end
function independent_draws(rng, model::Model, plan::JointProposal, n)
    return [propose(rng, plan) for _ in 1:n]
end

named_draw(::Val{names}, xs...) where {names} =
    WrenCore.VarNamedTuple(; NamedTuple{names}(xs)...)
source_order(priors) = Val(Tuple(sort!(collect(keys(priors)); by=x->priors[x].i)))

function direct_parameters(r, rng, plan)
    # The proposal supplies all retained parameters. Only the conditional
    # needs to run. Its sampling order can differ from the source order.
    values = restore(r.original, r.conditional, rng, propose(rng, plan))
    return ordered_draw(plan.order, values)
end

# A regression draw already contains every parameter. Replaying a full
# predictor just to order those sites can dominate the cost of simulation.
function direct_parameters(
    r::Reconstruction{M,R,<:RegressionConditional},
    rng,
    plan,
) where {M,R}
    values = regression_draw(r.original, r.conditional, rng, propose(rng, plan))
    return ordered_draw(plan.order, values)
end
function ordered_draw(::Val{names}, values) where {names}
    return WrenCore.VarNamedTuple(; NamedTuple{names}(NamedTuple(values))...)
end

# Rejection must cover the entire remaining target. An unrecognized reader,
# an additional factor or a live prior parameter invalidates the envelope.
function draw_setup(model)
    # A recurrent assignment needs the same proof as a series marginal.
    # The ordinary site analysis rejects writes through an index.
    series = arma_draw_plan(model)
    series === nothing || return nothing, series
    gp = gp_draw_plan(model)
    gp === nothing || return nothing, gp
    graph = inference_sites(model; specialize=true)
    return graph, draw_plan(graph)
end

draw_plan(model::Model) = last(draw_setup(model))
function draw_plan(graph)
    (; scope, priors, stmts, data) = graph
    length(data) == 1 || return nothing
    i, obs = only(data)
    (; idx, args, y) = obs
    deferred = count(s -> latent_observation(s, priors), stmts)
    if obs.D === WD.BinomialLogit && deferred == 0
        plan = capture_draw_plan(graph, i, obs)
        plan === nothing || return plan
    end
    any(s -> s isa AddLogLikelihood, stmts) && return nothing
    obs.D === WD.PoissonLog && return glm_draw_plan(graph, i, obs, deferred)
    deferred == 0 || return nothing
    obs.D === WD.Categorical && return mixture_draw_plan(graph)
    obs.D === WD.Laplace && return location_draw_plan(graph, i, obs)
    obs.D in (WD.BernoulliLogit, WD.BinomialLogit) && return glm_draw_plan(graph, i, obs)
    obs.D === WD.Normal && idx !== nothing && length(args) == 2 && all(isfinite, y) ||
        return nothing
    if any(p -> p.D === WD.Laplace, values(priors))
        return laplace_draw_plan(graph, i, obs)
    end
    if length(priors) in (3, 4, 5, 7) && any(p -> !isempty(p.shape), values(priors))
        groups = group_draw_plan(graph)
        groups === nothing || return groups
    end
    length(priors) in (2, 3) || return nothing
    alias = indexed(first(args), idx)
    alias isa Symbol || return nothing
    if !haskey(priors, last(args))
        return heterogeneity_plan(graph, obs, alias)
    end
    σ = last(args)
    uses_of(graph, σ, priors[σ].i) == [i] && priors[σ].shape == () || return nothing
    law = prior_law(scope, priors[σ])
    if law isa Union{WD.HalfCauchy,WD.HalfNormal,WD.HalfTDist}
        iszero(law.μ) && positive_scale(law.σ) || return nothing
        law isa WD.HalfTDist && !positive_scale(law.ν) && return nothing
    elseif !(law isa WD.PositiveFlat)
        return nothing
    end
    j = get(graph.definitions, alias, nothing)
    j !== nothing && j<i || return nothing
    design = regression_inputs(scope, syntax(last(stmts[j].args)), y, nothing)
    design === nothing && return nothing
    X, β, α = design
    scalar = isexpr(β, :tuple, 1)
    scalar && (β=only(β.args))
    length(priors) == (α===nothing ? 2 : 3) &&
    β !== α &&
    haskey(priors, β) &&
    (α===nothing || haskey(priors, α)) || return nothing
    for name in (β, α)
        name === nothing && continue
        p = priors[name]
        p.i<j && uses_of(graph, name, p.i)==[j] || return nothing
        p.shape == (name===β && !scalar ? (size(X, 2),) : ()) || return nothing
    end
    slopes = prior_law(scope, priors[β])
    intercept = α===nothing ? nothing : prior_law(scope, priors[α])
    flat = slopes isa WD.Flat
    flat && (α!==nothing || law isa WD.PositiveFlat) && return nothing
    flat || slopes isa WD.Normal || return nothing
    α===nothing || intercept isa Union{WD.Normal,WD.TDist} || return nothing
    intercept isa WD.TDist &&
        !(
            positive_scale(intercept.σ) &&
            positive_scale(intercept.ν) &&
            isfinite(intercept.μ)
        ) &&
        return nothing
    order=source_order(priors)
    return noise_plan(X, Float64.(y), σ, law, slopes, α, intercept, order)
end

# The QR residual gives an inverse gamma kernel for v = σ². Each Gaussian
# prior adds one projected factor with variance v + d². A Student intercept
# uses a flat reference measure, corrected by its prior on acceptance.
function noise_plan(X, y, σ, law, slopes, α, intercept, order)
    n, p=size(X)
    n==length(y) && p>0 && n>p+1 && all(isfinite, X) || return nothing
    flat = slopes isa WD.Flat
    G = flat ? Float64.(X) : Float64(slopes.σ) .* X
    r = flat ? y : y - X*fill(Float64(slopes.μ), p)
    original = G
    student = intercept isa WD.TDist
    if student
        mx, my = vec(mean(G; dims=1)), mean(r)
        G = G .- transpose(mx)
        r = r .- my
    elseif intercept isa WD.Normal
        G = hcat(fill(intercept.σ, n), G)
        r = r .- Float64(intercept.μ)
        p += 1
    end
    a = (n-p-1-student)/2
    a>0 && all(isfinite, r) && all(isfinite, G) || return nothing
    R = qr!(hcat(G, r)).R
    residual = abs(R[end, end])
    residual > n*eps()*max(norm(y), norm(r)) || return nothing
    U, d, V = svd(R[1:p, 1:p])
    last(d) > n*eps()*first(d) || return nothing
    # Measure standard deviations in residual units before squaring.
    # The reference variance is then one, even for very large responses.
    unit = residual/sqrt(2a)
    positive_scale(unit) || return nothing
    d ./= unit
    z = (U'*R[1:p, end]) ./ unit
    # Check the sizes of the terms before they cancel in the original
    # predictor. At the reference noise scale each singular coordinate
    # has absolute mean plus one standard deviation at most (|z|+1)/h.
    h = flat ? d : hypot.(d, 1.0)
    widths = abs.(V)*((abs.(z) .+ 1) ./ h)
    first_slope = intercept isa WD.Normal ? 2 : 1
    slopes_bound = view(widths, first_slope:p)
    flat || (slopes_bound .+= abs(slopes.μ/slopes.σ))
    for i in axes(original, 1)
        total = sum(j -> abs(original[i, j])*slopes_bound[j], axes(original, 2))
        small_design(total/unit) || return nothing
    end
    center = student ? (; intercept, my, weights=(V'*mx) ./ unit, dz=d .* z, n) : nothing
    sq, proj = flat ? (Float64[], Float64[]) : (d .^ 2, z .^ 2)
    all(positive_scale, sq) && all(isfinite, proj) || return nothing
    # In u = log(v), the log prior and log determinants lie below
    # their tangents. For f = -z²/(2(v+d²)), 0 ≤ f' ≤ z²/(8d²) and
    # exp(-u)f' decreases. Integrating bounds the tangent error by
    # z²/(8d²) * (expm1(-u)+u). Absorb this term into the inverse gamma.
    power = scale_power(law, unit)
    slope, curvature = -power, 0.0
    for j in eachindex(sq)
        w = sq[j]+1
        slope += (proj[j]/w-1)/(2w)
        curvature += (proj[j]/sq[j])/8
    end
    # Large signal in a weak direction can exhaust the residual shape.
    # Then simply bound each projected factor by its individual maximum.
    tangent = curvature < a && slope+curvature < a
    if !tangent
        slope, curvature = -power, 0.0
    end
    k, scale = a-slope-curvature, a-curvature
    all(positive_scale, (k, scale, inv(scale))) || return nothing
    sites = student ? Val((σ, α)) : Val((σ,))
    plan = (;
        sites,
        order,
        law,
        unit,
        sq,
        proj,
        center,
        slope,
        curvature,
        tangent,
        proposal=WD.InverseGamma(k, scale),
    )
    lo, hi = scale/WD.gammaquantile(k, 0.875), scale/WD.gammaquantile(k, 0.125)
    0 < lo < hi < Inf || return nothing
    # On the central 75% of proposal mass the correction has no interior
    # minimum. For the intercept include two conditional standard deviations.
    floor =
        log(0.75) + if tangent
            min(noise_ratio(plan, lo), noise_ratio(plan, hi))
        else
            min(scale_ratio(plan, lo), scale_ratio(plan, hi))+projection_floor(
                sq,
                proj,
                lo,
                hi,
            )
        end
    if student
        radius = abs(my-intercept.μ) + 2intercept_law(plan, hi).σ
        for j in eachindex(sq)
            radius += unit*abs(center.weights[j]*center.dz[j])/(lo+sq[j])
        end
        floor += log(0.75)+student_ratio(intercept, radius)
    end
    return floor > log(0.01) ? plan : nothing
end

scale_power(::WD.PositiveFlat, s) = 0.0
scale_power(d::WD.HalfNormal, s) = (s/d.σ)^2/2
scale_power(d::WD.HalfCauchy, s) = inv(1+(d.σ/s)^2)
scale_power(d::WD.HalfTDist, s) = (float(d.ν)+1)/2 / (1+d.ν*(d.σ/s)^2)
student_ratio(d, t) = -(float(d.ν)+1)/2 * log1p((t/d.σ)^2/d.ν)

function intercept_law(plan, v)
    (; n, my, weights, dz) = plan.center
    shift, variance = 0.0, v/n
    for j in eachindex(weights)
        shift += weights[j]*dz[j]/(v+plan.sq[j])
        variance += weights[j]^2*(v/(v+plan.sq[j]))
    end
    return WD.Normal(my-plan.unit*shift, plan.unit*sqrt(variance))
end

function projected_ratio(sq, proj, v)
    result = zero(v)
    for j in eachindex(sq)
        t = v+sq[j]
        h = max(sq[j], proj[j])
        result -= (log(t/h)+proj[j]/t-proj[j]/h)/2
    end
    return result
end

function scale_ratio(plan, v)
    (; unit, slope, law) = plan
    r =
        law isa WD.PositiveFlat ? 0.0 :
        logdensityof(law, unit*sqrt(v))-logdensityof(law, unit)
    return r-slope*log(v)
end

function noise_ratio(plan, v)
    (; curvature, sq, proj) = plan
    r=scale_ratio(plan, v)
    plan.tangent || return r+projected_ratio(sq, proj, v)
    u = log(v)
    r -= curvature*(expm1(-u)+u)
    for j in eachindex(sq)
        t = 1+sq[j]
        r -= (log((v+sq[j])/t) - (proj[j]/t)*((v-1)/(v+sq[j])))/2
    end
    return r
end

# Rejection probabilities can be far below unit Float64 spacing.
# Enter the bottom dyadic interval again with an independent uniform.
function log_uniform(rng, u=rand(rng))
    shift=0.0
    while u<0x1p-16
        u=rand(rng)
        shift-=16log(2.0)
    end
    return shift+log(u)
end

accept_ratio(rng, r) = accept_logratio(log_uniform(rng), r)

function accept_logratio(logu, r)
    slack = 64eps(Float64)^(2/3)
    r<=slack || throw(ArgumentError("proposal does not bound the posterior"))
    return logu<r-slack
end

# These draws only propose parameters. They never enter a differentiated
# evaluator, so we can sample the unit-rate Gamma by Marsaglia and Tsang
# instead of inverting its CDF. Here t is the log of the cubic transform.
function proposal_gamma(rng, a)
    a == 1 && return -log_uniform(rng)
    a == 0.5 && return abs2(randn(rng))/2
    a < 1 && return a > 0 ? exp(log_gamma_draw(rng, a)) : rand(rng, WD.Gamma(a, 1.0))
    d = a-1/3
    c = inv(3sqrt(d))
    for _ in 1:10000
        x = randn(rng)
        s = c*x
        s > -1 || continue
        # The log acceptance is -3d times the integral of t³/(1+t)
        # from 0 to s. Bound the denominator below and use exp(-b) ≥ 1-b.
        # Reuse the same uniform if this bound cannot decide.
        u = rand(rng)
        u>=0x1p-16 && (1-u)*(108d)*min(1.0, 1+s) >= x^4 && return d*(1+s)^3
        t = 3log1p(s)
        log_uniform(rng, u) <= x^2/2 + d*(t-expm1(t)) && return d*exp(t)
    end
    error("Gamma proposal failed to accept a draw")
end

# A unit-rate Gamma of shape a < 1 is Gamma(a+1) times U^(1/a).
# Scale the logarithms before dividing when normalizing tiny masses.
function log_gamma_draw(rng, a, scale=1.0)
    a>=1 && return scale*log(proposal_gamma(rng, a))
    return scale*log(proposal_gamma(rng, a+1))+(scale/a)*log_uniform(rng)
end

proposal_variance(rng, law::WD.InverseGamma) = law.θ / proposal_gamma(rng, law.α)

function propose(rng, plan)
    for _ in 1:10000
        v = proposal_variance(rng, plan.proposal)
        isfinite(v) && v>0 || continue
        ratio = noise_ratio(plan, v)
        if plan.center === nothing
            accept_ratio(rng, ratio) && return named_draw(plan.sites, plan.unit*sqrt(v))
        else
            x = rand(rng, intercept_law(plan, v))
            d = plan.center.intercept
            ratio += student_ratio(d, x-d.μ)
            accept_ratio(rng, ratio) && return named_draw(plan.sites, plan.unit*sqrt(v), x)
        end
    end
    error("noise proposal failed to accept a draw")
end

# Integrating the shared mean adds a rank-one covariance. The unknown
# between-group variance shifts every eigenvalue by the same amount.
struct Heterogeneity{O,P}
    order::O
    plan::P
end

function heterogeneity_plan(graph, obs, alias)
    (; scope, priors) = graph
    length(priors)==3 || return nothing
    y = obs.y
    err = data_argument(scope, last(obs.args), obs)
    err isa Vector && length(err)==length(y) && all(positive_scale, err) || return nothing
    effects = [p for p in values(priors) if p.shape==size(y)]
    length(effects)==1 || return nothing
    effect = only(effects)
    effect.D === WD.Normal || return nothing
    name = effect.site.lhs
    block = match_block(graph, name)
    block === nothing && return nothing
    if name === alias
        length(effect.rhs.args)==3 || return nothing
        _, μ, τ = effect.rhs.args
    else
        d = prior_law(scope, effect)
        d isa WD.Normal && iszero(d.μ) && d.σ==1 || return nothing
        block.predictor === nothing && return nothing
        stmt = graph.stmts[block.predictor]
        expr = stmt isa TrackedQuantity ? stmt.expr : last(stmt.args)
        transform = affine_effect(scope, syntax(expr))
        transform !== nothing && transform.name===name || return nothing
        μ, τ=transform.shift, transform.mult
    end
    μ!==τ &&
    haskey(priors, μ) &&
    haskey(priors, τ) &&
    priors[μ].shape==priors[τ].shape==() || return nothing
    parent = prior_law(scope, priors[μ])
    proposal = prior_law(scope, priors[τ])
    parent isa WD.Normal &&
    proposal isa WD.HalfCauchy &&
    proposal.μ==0 &&
    positive_scale(proposal.σ) || return nothing
    small_design(parent.μ/minimum(err)) || return nothing
    unit = Float64(proposal.σ)
    variance = (Float64.(err) ./ unit) .^ 2
    all(positive_scale, variance) || return nothing
    # Bound the dense factorization before allocating it.
    length(y)<=128 || return nothing
    parent_sd = Float64(parent.σ)/unit
    positive_scale(parent_sd^2) && isfinite(inv(parent_sd^2)+sum(inv, variance)) ||
        return nothing
    sq, U = eigen(Symmetric(Matrix(Diagonal(variance)) .+ parent_sd^2))
    first(sq)>length(y)*eps()*last(sq) || return nothing
    centered = (Float64.(y) .- parent.μ) ./ unit
    proj = (U'*centered) .^ 2
    all(positive_scale, sq) && all(isfinite, proj) || return nothing
    # Half of the prior mass is below its scale.
    log(0.5)+projection_floor(sq, proj, 0.0, 1.0)>log(0.01) || return nothing
    return Heterogeneity(
        source_order(priors),
        (; sites=Val((μ, τ)), parent, parent_sd, unit, variance, centered, sq, proj),
    )
end

function projection_floor(sq, proj, lo, hi)
    return sum(eachindex(sq)) do j
        h = max(proj[j], sq[j])
        f(t) = -(log(t/h)+proj[j]/t-proj[j]/h)/2
        min(f(sq[j]+lo), f(sq[j]+hi))
    end
end

function propose(rng, h::Heterogeneity)
    (; sites, parent, parent_sd, unit, variance, centered, sq, proj) = h.plan
    for _ in 1:10000
        t = rand(rng, WD.HalfCauchy())
        positive_scale(t) && accept_ratio(rng, projected_ratio(sq, proj, t^2)) || continue
        precision, shift = inv(parent_sd^2), 0.0
        for i in eachindex(variance)
            w = inv(variance[i]+t^2)
            precision += w
            shift += w*centered[i]
        end
        m = parent.μ+unit*(shift/precision+randn(rng)/sqrt(precision))
        return named_draw(sites, m, unit*t)
    end
    error("heterogeneity proposal failed to accept a draw")
end

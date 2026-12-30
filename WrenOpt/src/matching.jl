# Treat an immutable prior supplied by the caller like the corresponding
# constructor during inference. Half laws store a cached normalizer too.
prior_arguments(d) = nothing
prior_arguments(d::Union{WD.Normal,WD.LogNormal,WD.HalfNormal,WD.HalfCauchy}) = (d.μ, d.σ)
prior_arguments(d::Union{WD.TDist,WD.HalfTDist}) = (d.ν, d.μ, d.σ)
prior_arguments(d::WD.Beta) = (d.α, d.β)
prior_arguments(d::Union{WD.Gamma,WD.InverseGamma}) = (d.α, d.θ)
prior_arguments(d::WD.Exponential) = (d.θ,)
prior_arguments(d::WD.Uniform) = (d.a, d.b)
prior_arguments(d::WD.Laplace) = (d.μ, d.b)

function supplied_prior(scope, name)
    haskey(scope.writes, name) && return name
    value = get(scope.args, name, nothing)
    scalar_prior(value) && convertible(value) || return name
    d = native_distribution(value)
    args = prior_arguments(d)
    args === nothing && return name
    return Expr(:call, GlobalRef(WD, nameof(typeof(d))), QuoteNode.(args)...)
end

# Match whole sites and complete loops. A reduction is exact only if every
# use of the latent in the score belongs to the same conditional update.
function site_call(scope, stmt, prior=nothing; inference=false)
    site = stmt isa IID ? stmt.tilde : stmt
    rhs = site.rhs
    dims = stmt isa IID ? stmt.size : nothing
    repeated = stmt isa IID
    if !repeated && calls(scope, rhs, WrenCore.iid, 2)
        _, rhs, dims = rhs.args
        repeated = true
    end
    source = rhs
    inference && rhs isa Symbol && (rhs = supplied_prior(scope, rhs))
    rhs = constructor_call(scope, rhs, prior)
    D = distribution(scope, rhs, WD.WrenDist)
    D === nothing && return nothing
    shape = if !repeated
        ()
    elseif dims === nothing
        data_shape(observation_data(scope, site.lhs))
    else
        dimensions(scope, dims)
    end
    shape isa Int && (shape = (shape,))
    repeated && !(shape isa Dims && !isempty(shape)) && return nothing
    rhs = syntax(rhs)
    return (; site, D, rhs, shape, dims, law=source isa Symbol ? source : rhs)
end

function observation(scope, stmt)
    if stmt isa Batch || isexpr(stmt, :for, 2)
        loop = observation_loop(scope, stmt)
        loop === nothing && return nothing
        (; site, idx, y) = loop
        y isa Union{Vector,BitVector} && !isempty(y) || return nothing
        D = distribution(scope, site.rhs)
        D === nothing && return nothing
        rhs = syntax(site.rhs)
        return (; site, D, args=rhs.args[2:end], idx, y)
    end
    stmt isa Union{Observe,Sample,IID} || return nothing
    info = site_call(scope, stmt)
    info === nothing && return nothing
    (; site, D, rhs, shape) = info
    y = observations(scope, site, site.lhs)
    y === nothing && return nothing
    value = y
    if D <: WD.MultivariateDist
        y isa Array && ndims(y) >= 1 && Base.tail(size(y)) == shape || return nothing
    else
        data_shape(y) == shape || return nothing
        y isa Number && (y = [y])
    end
    isempty(y) && return nothing
    return (; site, D, args=rhs.args[2:end], idx=nothing, y, value)
end

data_argument(scope, arg, obs) = data_argument(scope, arg, obs.idx, length(obs.y))
function data_argument(scope, arg, idx, n)
    if idx !== nothing && isexpr(arg, :ref)
        return indexed_vector(scope, arg, idx, n)
    end
    x = fixed(scope, arg)
    return x isa Real ? x : nothing
end

reciprocal(scope, x, arg) =
    calls_on(scope, x, inv, arg) ||
    (calls(scope, x, /, 2) && x.args[2] == 1 && x.args[3] == arg)

# Normal errors use a variance and Laplace errors use a scale. A Gamma
# prior must act on the reciprocal. Accept inv(sqrt(t)) and sqrt(inv(t)).
const ERROR_LAWS=(WD.Normal, WD.LogNormal, WD.Laplace)

function error_link(scope, scale; preserve_division=false)
    inverse(x) = isexpr(x, :call) && reciprocal(scope, x, last(x.args))
    # A floating numerator can widen the division before the scale is used.
    operation(x) =
        preserve_division && calls(scope, x, /, 2) ? Base.Fix1(/, x.args[2]) : inv
    if calls(scope, scale, sqrt, 1)
        x=last(scale.args)
        inverse(x) && return (sqrt∘operation(x), last(x.args))
        return sqrt, x
    elseif inverse(scale)
        x=last(scale.args)
        calls(scope, x, sqrt, 1) && return (operation(scale)∘sqrt, last(x.args))
        return operation(scale), x
    elseif calls(scope, scale, exp, 1)
        return exp, last(scale.args)
    end
    return identity, scale
end

function error_parameter(scope, D, scale, precision)
    link, x=error_link(scope, scale)
    if D===WD.Laplace
        link===(precision ? inv : identity) || return nothing
    else
        (precision ? link in (inv∘sqrt, sqrt∘inv) : link===sqrt) || return nothing
    end
    return x
end

function scalar_statistics(scope, prior, obs, assigned)
    (; D, args, idx, y) = obs
    x = prior.site.lhs
    P = prior.D
    n = length(args)
    assigned !== nothing && D !== WD.Poisson && return nothing
    if P in (WD.Beta, WD.Uniform)
        family = native_family(D)
        family in (WD.Bernoulli, WD.Binomial, WD.Geometric, WD.NegativeBinomial) ||
            return nothing
        n == (family in (WD.Binomial, WD.NegativeBinomial) ? 2 : 1) && last(args) === x ||
            return nothing
        trials = n == 1 ? nothing : data_argument(scope, args[1], obs)
        # A typed constructor can round the parameter. For external
        # counts keep the extension's checks on every fixed trial count.
        D !== family && (!(D isa UnionAll) || trials isa AbstractVector) && return nothing
        return trial_observations(D, y, trials)
    elseif P === WD.Dirichlet
        D in (WD.Categorical, WD.Multinomial) || return nothing
        n == (D === WD.Categorical ? 1 : 2) && last(args) === x || return nothing
        α = fixed(scope, last(prior.rhs.args))
        α isa Vector || return nothing
        trials = n == 2 ? fixed(scope, args[1]) : nothing
        return category_observations(D, y, trials, length(α))
    elseif P === WD.Normal && D in (WD.Normal, WD.LogNormal)
        n in (1, 2) && args[1] === x || return nothing
        σ = n == 1 ? 1.0 : data_argument(scope, args[2], obs)
        σ isa Vector && return normal_observations(y, Float64.(σ), D === WD.LogNormal)
        s = summarize(D, y)
        s === nothing && return nothing
        if σ isa Real && isfinite(σ) && σ > 0
            return normal_observations(s, Float64(σ))
        elseif σ === nothing &&
               args[2] isa Symbol &&
               args[2] !== x &&
               args[2] !== idx &&
               parameter_shape(scope, args[2]) == ()
            return :($normal_observations($(QuoteNode(s)), $(args[2])))
        end
    elseif P in (WD.Gamma, WD.InverseGamma, WD.Exponential)
        rate = P !== WD.InverseGamma
        if D === WD.Poisson && rate && n == 1
            if assigned === nothing && args[1] === x
                return count_observations(y, nothing)
            end
            pair =
                assigned === nothing ? exposures(scope, args[1], idx, length(y)) :
                exposures(scope, assigned, nothing, length(y))
            pair !== nothing && first(pair) === x || return nothing
            return count_observations(y, last(pair))
        elseif D in (WD.Exponential, WD.Gamma, WD.InverseGamma)
            n == (D === WD.Exponential ? 1 : 2) || return nothing
            inverted = rate != (D === WD.InverseGamma)
            if idx !== nothing && WrenCore.occurs_in_expr(last(args), idx)
                scales = row_scales(scope, last(args), idx, length(y))
                scales !== nothing && scales.θ === x && scales.rate == inverted ||
                    return nothing
                transformed = rescale(y, scales)
                transformed === nothing && return nothing
                data, jac = transformed
                s = scale_observations(D, data, data_argument(scope, args[1], obs))
                s === nothing && return nothing
                return (; s.shape, s.rate, constant=s.constant-jac)
            end
            (inverted ? reciprocal(scope, last(args), x) : last(args) === x) ||
                return nothing
            return scale_observations(D, y, data_argument(scope, args[1], obs))
        elseif D in ERROR_LAWS && n==2
            error_parameter(scope, D, args[2], rate)===x || return nothing
            μ=data_argument(scope, args[1], obs)
            if D!==WD.Laplace && μ isa Real
                return variance_observations(D, y, μ)
            elseif μ!==nothing
                a, b=zeros(1), zeros(1)
                constant=add_errors!(a, b, D, y, μ, 1)
                constant===nothing && return nothing
                return (; shape=only(a), rate=only(b), constant)
            elseif D===WD.Laplace &&
                   args[1] isa Symbol &&
                   args[1]!==x &&
                   args[1]!==idx &&
                   parameter_shape(scope, args[1])==()
                s=summarize(D, y)
                s===nothing && return nothing
                return :($laplace_observations($(QuoteNode(s)), $(args[1])))
            end
        end
    end
    return nothing
end

function prior_law(scope, prior)
    (; D, rhs) = prior
    args = map(x -> fixed(scope, x), rhs.args[2:end])
    if any(isnothing, args)
        D in (WD.Normal, WD.Gamma, WD.InverseGamma, WD.Beta, WD.Exponential) ||
            return nothing
        all(a -> parameter_shape(scope, a) == (), rhs.args[2:end]) || return nothing
        D === WD.Exponential && return :($(WD.Gamma)(1.0, $(last(rhs.args))))
        return rhs
    end
    d = D(args...)
    if d isa WD.Uniform
        d.a == 0 && d.b == 1 || return nothing
        return WD.Beta()
    elseif d isa WD.Exponential
        d = WD.Gamma(1.0, d.θ)
    end
    if d isa WD.Normal
        isfinite(d.μ) && positive_scale(d.σ) || return nothing
    elseif d isa Union{WD.Beta,WD.Dirichlet}
        WD.checkparams(d) || return nothing
    elseif d isa Union{WD.Gamma,WD.InverseGamma}
        all(positive_scale, (d.α, d.θ)) || return nothing
    end
    return d
end

function scalar_update(scope, prior, factors)
    d = prior_law(scope, prior)
    d === nothing && return nothing
    evidence = 0.0
    for (obs, assigned) in factors
        s = scalar_statistics(scope, prior, obs, assigned)
        s === nothing && return nothing
        if d isa Expr || s isa Expr
            # A dynamic prior contributes a likelihood for its parents.
            d = d isa Expr ? d : QuoteNode(d)
            s = s isa Expr ? s : QuoteNode(s)
            step = :($update($d, $s))
            d = :($(first)($step))
            evidence = :($(+)($evidence, $(last)($step)))
        else
            d, value = update(d, s)
            evidence += value
            isfinite(evidence) || return nothing
        end
    end
    return (; law=d isa Expr ? d : QuoteNode(d), evidence)
end

# Complete the square in the mean with a common, unknown variance. The
# determinant correction integrates the mean even when the variance stays.
function mean_variance(scope, prior, obs)
    obs.D in (WD.Normal, WD.LogNormal) && length(obs.args) == 2 || return nothing
    μ, σ = obs.args
    μ === prior.site.lhs && calls(scope, σ, sqrt, 1) || return nothing
    v = last(σ.args)
    v isa Symbol && v !== μ && v !== obs.idx && parameter_shape(scope, v) == () ||
        return nothing
    length(prior.rhs.args) == 3 || return nothing
    m = fixed(scope, prior.rhs.args[2])
    m isa Real && isfinite(m) || return nothing
    width = last(prior.rhs.args)
    calls(scope, width, sqrt, 1) || return nothing
    variance = last(width.args)
    k = if variance === v
        1.0
    elseif calls(scope, variance, /, 2) && variance.args[2] === v
        fixed(scope, last(variance.args))
    end
    positive_scale(k) || return nothing
    s = summarize(obs.D, obs.y)
    s === nothing && return nothing
    weight = float(k) + s.n
    delta = (s.origin - m) + s.offset
    center =
        k > s.n ? m + (s.n / weight) * delta : s.origin + (s.offset - (k / weight) * delta)
    rate = (abs2(s.residual) + s.n * (k / weight) * abs2(delta)) / 2
    constant = (log(k) - log(weight) - s.n * WD.log2π) / 2 - s.jac
    isfinite(rate) && isfinite(constant) || return nothing
    summary = (; shape=s.n/2, rate, constant)
    law = :($(WD.Normal)($(QuoteNode(center)), $(sqrt)($(/)($v, $(QuoteNode(weight))))))
    evidence = :($gamma_scale_kernel($v, $(QuoteNode(summary))))
    return (; law, evidence, variance=v, summary)
end

function vector_update(scope, prior, obs, assigned)
    (; y, idx, D, args) = obs
    x = prior.site.lhs
    D === WD.Normal && idx !== nothing && length(args) in (1, 2) || return nothing
    source = indexed(args[1], idx)
    source === nothing && return nothing
    σ = length(args) == 1 ? 1.0 : data_argument(scope, args[2], obs)
    if σ === nothing
        σ = args[2]
        σ isa Symbol && σ !== x && σ !== idx && parameter_shape(scope, σ) == () ||
            return nothing
    else
        all(positive_scale, σ) || return nothing
    end
    if calls(scope, assigned, cumsum, 1)
        return walk_update(scope, prior, last(assigned.args), y, σ)
    end
    X = if calls(scope, assigned, *, 2) && last(assigned.args) === x
        fixed(scope, assigned.args[2])
    elseif prior.D === WD.Flat && assigned !== nothing && prior.shape isa Tuple{Int}
        design = design_blocks(scope, assigned, length(y))
        design !== nothing && length(design.blocks) == 1 || return nothing
        get(design.blocks, x, nothing)
    end
    if X !== nothing
        X isa Matrix{Float64} && prior.shape == (size(X, 2),) && !(σ isa Vector) ||
            return nothing
        if prior.D === WD.Normal
            d = prior_law(scope, prior)
            d === nothing && return nothing
            return normal_design(X, y, d, σ)
        end
        prior.D === WD.Flat || return nothing
        s = linear_fit(X, y)
        s === nothing && return nothing
        if σ isa Symbol
            return (;
                law=:($linear_conditional($σ, $(QuoteNode(s)))),
                evidence=:($linear_evidence($σ, $(QuoteNode(s)))),
                scale=σ,
                fit=s,
            )
        end
        return (; law=QuoteNode(linear_conditional(σ, s)), evidence=linear_evidence(σ, s))
    end
    prior.D === WD.Normal && prior.shape == size(y) && all(isfinite, y) || return nothing
    d = prior_law(scope, prior)
    d === nothing && return nothing
    a, b = 1.0, 0.0
    if assigned === nothing
        source === x || return nothing
    else
        # A noncentered effect uses the same Gaussian convolution.
        effect = affine_effect(scope, assigned)
        effect !== nothing && effect.name === x || return nothing
        a, b = effect.mult, effect.shift
    end
    σ isa Number && (σ = Float64(σ))
    mult, shift = fixed(scope, a), fixed(scope, b)
    if !(d isa Expr || σ isa Symbol) && mult !== nothing && shift !== nothing
        values = (d, y, σ, mult, shift)
        evidence = normal_evidence(values...)
        isfinite(evidence) || return nothing
        return (; law=QuoteNode(normal_conditional(values...)), evidence)
    end
    prior_expr = d isa Expr ? d : QuoteNode(d)
    noise = σ isa Symbol ? σ : QuoteNode(σ)
    law = :($normal_conditional($prior_expr, $(QuoteNode(y)), $noise, $a, $b))
    data, widths = marginal_observations(y, σ)
    scale = widths isa Symbol ? widths : QuoteNode(widths)
    evidence = :($normal_evidence($prior_expr, $(QuoteNode(data)), $scale, $a, $b))
    return (; law, evidence)
end

# Match whole sites and complete loops. A reduction is exact only if every
# use of the latent in the score belongs to the same conditional update.
function site_call(scope, stmt)
    site = stmt isa IID ? stmt.tilde : stmt
    rhs = site.rhs
    dims = stmt isa IID ? stmt.size : nothing
    repeated = stmt isa IID
    if !repeated &&
       isexpr(rhs, :call, 3) &&
       binding(scope, first(rhs.args)) === WrenCore.iid
        _, rhs, dims = rhs.args
        repeated = true
    end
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
    return (; site, D, rhs=syntax(rhs), shape, dims)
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

function data_argument(scope, arg, obs)
    if obs.idx !== nothing && isexpr(arg, :ref)
        return indexed_vector(scope, arg, obs.idx, length(obs.y))
    end
    x = fixed(scope, arg)
    return x isa Real ? x : nothing
end

is_call(scope, x, f, arg) =
    isexpr(x, :call, 2) && binding(scope, x.args[1]) === f && x.args[2] == arg
reciprocal(scope, x, arg) =
    is_call(scope, x, inv, arg) || (
        isexpr(x, :call, 3) &&
        binding(scope, x.args[1]) === (/) &&
        x.args[2] == 1 &&
        x.args[3] == arg
    )

function scalar_statistics(scope, prior, obs, assigned)
    (; D, args, idx, y) = obs
    x = prior.site.lhs
    P = prior.D
    n = length(args)
    assigned !== nothing && D !== WD.Poisson && return nothing
    if P in (WD.Beta, WD.Uniform)
        D in (WD.Bernoulli, WD.Binomial, WD.Geometric, WD.NegativeBinomial) ||
            return nothing
        n == (D in (WD.Binomial, WD.NegativeBinomial) ? 2 : 1) && last(args) === x ||
            return nothing
        trials = n == 1 ? nothing : data_argument(scope, args[1], obs)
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
        elseif D in (WD.Normal, WD.LogNormal) && n == 2
            σ = args[2]
            if rate
                isexpr(σ, :call) && reciprocal(scope, σ, last(σ.args)) || return nothing
                σ = last(σ.args)
            end
            is_call(scope, σ, sqrt, x) || return nothing
            return variance_observations(D, y, fixed(scope, args[1]))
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
        isfinite(d.μ) && isfinite(d.σ) && d.σ > 0 || return nothing
    elseif d isa Union{WD.Beta,WD.Dirichlet}
        WD.checkparams(d) || return nothing
    elseif d isa Union{WD.Gamma,WD.InverseGamma}
        all(a -> isfinite(a) && a > 0, (d.α, d.θ)) || return nothing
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
    μ === prior.site.lhs && isexpr(σ, :call, 2) && binding(scope, first(σ.args)) === sqrt ||
        return nothing
    v = last(σ.args)
    v isa Symbol && v !== μ && v !== obs.idx && parameter_shape(scope, v) == () ||
        return nothing
    length(prior.rhs.args) == 3 || return nothing
    m = fixed(scope, prior.rhs.args[2])
    m isa Real && isfinite(m) || return nothing
    width = last(prior.rhs.args)
    isexpr(width, :call, 2) && binding(scope, first(width.args)) === sqrt || return nothing
    variance = last(width.args)
    k = if variance === v
        1.0
    elseif isexpr(variance, :call, 3) &&
           binding(scope, first(variance.args)) === (/) &&
           variance.args[2] === v
        fixed(scope, last(variance.args))
    end
    k isa Real && isfinite(k) && k > 0 || return nothing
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
    law = :($(WD.Normal)($center, $(sqrt)($v / $weight)))
    evidence = :($variance_evidence($v, $(QuoteNode(summary))))
    return (; law, evidence, variance=v, summary)
end

variance_evidence(v, s) = s.constant - s.shape * log(v) - s.rate / v

function vector_update(scope, prior, obs, assigned)
    if prior.D in (WD.Beta, WD.Uniform, WD.Gamma, WD.Exponential)
        return count_block(scope, prior, obs, assigned)
    end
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
    elseif σ isa Vector
        all(t -> isfinite(t) && t > 0, σ) || return nothing
    elseif !(σ isa Real && isfinite(σ) && σ > 0)
        return nothing
    end
    if isexpr(assigned, :call, 3) &&
       binding(scope, first(assigned.args)) === (*) &&
       last(assigned.args) === x
        X = fixed(scope, assigned.args[2])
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
        isexpr(assigned, :call, 3) && first(assigned.args) === :.+ || return nothing
        _, product, b = assigned.args
        isexpr(product, :call, 3) && first(product.args) === :.* || return nothing
        _, z, a = product.args
        z === x && a !== x && b !== x || return nothing
        parameter_shape(scope, a) == () && parameter_shape(scope, b) == () || return nothing
    end
    σ isa Number && (σ = fill(Float64(σ), length(y)))
    σ isa Symbol && (σ = :($(fill)($σ, $(length(y)))))
    term =
        (d isa Expr ? d : QuoteNode(d), QuoteNode(y), σ isa Expr ? σ : QuoteNode(σ), a, b)
    if !(d isa Expr || σ isa Expr) &&
       fixed(scope, a) !== nothing &&
       fixed(scope, b) !== nothing
        values = (d, y, σ, fixed(scope, a), fixed(scope, b))
        evidence = normal_evidence(values...)
        isfinite(evidence) || return nothing
        return (; law=QuoteNode(normal_conditional(values...)), evidence)
    end
    return (;
        law=:($normal_conditional($(term...))),
        evidence=:($normal_evidence($(term...))),
    )
end

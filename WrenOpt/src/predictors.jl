function indexed_vector(scope, expr, idx, n)
    isexpr(expr, :ref, 2) && last(expr.args) === idx || return nothing
    data = fixed(scope, first(expr.args))
    return data isa Vector && length(data) == n ? data : nothing
end

# The predictor can be tracked or consumed again. Keep it intact and hoist
# only the terms that depend on the fixed observations and trial counts.
function indexed_score(scope, D, rhs, idx, y)
    y isa Vector || return nothing
    n = length(y)
    args = rhs.args
    if D === WD.Normal && length(args) == 3
        σ = indexed_vector(scope, args[3], idx, n)
        σ === nothing && return nothing
        isexpr(args[2], :ref, 2) && last(args[2].args) === idx || return nothing
        μ = first(args[2].args)
        μ isa Symbol && μ !== idx || return nothing
        all(s -> isfinite(s) && s > 0, σ) || return nothing
        logs = sum(log, σ)
        return :($scaled_score($μ, $(QuoteNode(copy(y))), $(QuoteNode(copy(σ))), $logs))
    end
    y isa Vector{Int} || return nothing
    isexpr(last(args), :ref, 2) && last(last(args).args) === idx || return nothing
    η = first(last(args).args)
    η isa Symbol && η !== idx || return nothing
    if D === WD.BinomialLogit && length(args) == 3
        trials = fixed(scope, args[2])
        if !(trials isa Int)
            trials = indexed_vector(scope, args[2], idx, n)
            trials isa Vector{Int} || return nothing
        end
        stats = broadcast((k, t) -> summarize(D, (k,), t), y, trials)
        # The trial counts are already in the per-row summaries.
        D = WD.BernoulliLogit
    elseif D === WD.PoissonLog && length(args) == 2
        lo, hi = extrema(y)
        lo >= 0 || return nothing
        # Near the mode, k*η and log(k!) both grow like k*log(k). Keep the
        # direct subtraction only while rounding costs about √eps or less.
        stats = if hi * log1p(hi) <= inv(sqrt(eps(Float64)))
            map(k -> (; k, logfactorial=WD.loggamma(Float64(k) + 1)), y)
        else
            map(k -> (; k, correction=WD._stirlerr(Float64(max(k, 1)))), y)
        end
    else
        return nothing
    end
    any(isnothing, stats) && return nothing
    groups = (; labels=eachindex(y), stats)
    return :($group_score($D, $η, $(QuoteNode(groups))))
end

@inline function score(d::WD.PoissonLog, s::NamedTuple{(:k, :logfactorial)})
    T = WD.masstype(d, s.k)
    WD.basefloat(T) === Float64 || return logdensityof(d, s.k)
    η = convert(T, d.logλ)
    rate = exp(η)
    # Avoid 0*(-Inf) at zero rate and Inf-Inf when both k*η and exp(η)
    # overflow for a finite log rate.
    skip_linear = iszero(s.k) | (isfinite(η) & isinf(rate))
    return ifelse(skip_linear, -rate, s.k * η - rate - s.logfactorial)
end

# Keep the distribution's derivative k - exp(η) even when η rounds to log(k).
@inline function score(d::WD.PoissonLog, s::NamedTuple{(:k, :correction)})
    T = WD.masstype(d, s.k)
    η = convert(T, d.logλ)
    k = convert(T, s.k)
    return WD.select(
        iszero(k),
        () -> -exp(η),
        () -> WD._poissonlog_logpmf(η, max(k, one(T)), convert(T, s.correction)),
    )
end

function scaled_score(μ, y, σ, logs)
    T = float(promote_type(eltype(μ), eltype(y), eltype(σ)))
    norm = -logs - length(y) * convert(T, WD.log2π) / 2
    if WD.within_compile()
        means = axes(μ) == axes(y) ? μ : μ[eachindex(y)]
        return norm - sum(abs2, (y .- means) ./ σ) / 2
    end
    ss = zero(T)
    for i in eachindex(y)
        ss += abs2((y[i] - μ[i]) / σ[i])
    end
    return norm - ss / 2
end

# Rows with the same fixed inputs have the same predictor at every parameter
# value. Collect both the selector in a[group] and the covariate in b .* x.
function row_inputs!(columns, scope, x, n)
    if isexpr(x, :call, 3) && first(x.args) in (:.+, :.-, :.*)
        return row_inputs!(columns, scope, x.args[2], n) &&
               row_inputs!(columns, scope, x.args[3], n)
    elseif isexpr(x, :ref, 2) && first(x.args) isa Symbol
        source, x = x.args
        # Indexing a tuple can yield another vector.
        x isa Int && return parameter_shape(scope, source) isa Tuple{Integer}
        fixed(scope, x) isa Vector{<:Base.BitInteger} || return false
    elseif parameter_shape(scope, x) == ()
        return true
    end
    v = fixed(scope, x)
    v isa Vector && length(v) == n || return false
    x in columns || push!(columns, x)
    return true
end

function replace_columns(x, columns)
    x isa Symbol && return get(columns, x, x)
    if isexpr(x, :ref)
        source, key = x.args
        # A length-one slice broadcasts as a scalar without scalar device indexing.
        key isa Int && return :($source[($key):($key)])
        return Expr(:ref, source, replace_columns(key, columns))
    end
    isexpr(x, :call) || return x
    return Expr(
        :call,
        first(x.args),
        replace_columns(x.args[2], columns),
        replace_columns(x.args[3], columns),
    )
end

function predictor_score(scope, D, assigned, rhs, idx, y)
    y isa Vector || return nothing
    if D === WD.BernoulliLogit && length(rhs.args) == 2
        return signed_logits(scope, assigned, y)
    end
    D === WD.Normal && length(rhs.args) in (2, 3) || return nothing
    shared = rhs.args[3:end]
    any(arg -> WrenCore.occurs_in_expr(arg, idx), shared) && return nothing
    columns = Symbol[]
    row_inputs!(columns, scope, assigned, length(y)) && !isempty(columns) || return nothing
    data = map(name -> fixed(scope, name), columns)
    groups = group_statistics(D, y, zip(data...))
    groups === nothing && return nothing
    inputs =
        Dict(name => QuoteNode(getindex.(groups.labels, i)) for (i, name) in pairs(columns))
    predictor = replace_columns(assigned, inputs)
    ordered = (; labels=eachindex(groups.stats), groups.stats)
    return :($group_score($D, $predictor, $(QuoteNode(ordered)), $(shared...)))
end

# The Bernoulli logit likelihood is -softplus(η) for zero and -softplus(-η)
# for one. Apply these signs to the fixed rows before the matrix product.
function signed_logits(scope, expr, y)
    intercept = nothing
    if isexpr(expr, :call, 3) && first(expr.args) === :.+
        _, a, b = expr.args
        expr, intercept = isexpr(a, :call) ? (a, b) : (b, a)
        parameter_shape(scope, intercept) == () || return nothing
    end
    isexpr(expr, :call, 3) || return nothing
    f, matrix, β = expr.args
    binding(scope, f) === (*) && β isa Symbol || return nothing
    X = fixed(scope, matrix)
    X isa Matrix{Float64} && size(X, 1) == length(y) || return nothing
    parameter_shape(scope, β) == (size(X, 2),) || return nothing
    all(x -> iszero(x) || isone(x), y) || return nothing
    signs = ifelse.(isone.(y), -1.0, 1.0)
    design = signs .* X
    intercept === nothing || (design = hcat(design, signs))
    return :($logistic_score($(QuoteNode(design)), $β, $intercept))
end

function logistic_score(X, β, intercept)
    if WD.within_compile()
        η = intercept === nothing ? X * β : X[:, 1:(end-1)] * β .+ X[:, end] .* intercept
        return -sum(WD.log1pexp.(η))
    end
    coefficients = intercept === nothing ? β : vcat(β, intercept)
    return -sum(WD.log1pexp, X * coefficients)
end

# Independent draws from a Dirichlet form a matrix with one column per draw.
function matrix_shape(scope, name)
    dims = parameter_shape(scope, name)
    dims isa Tuple{Int,Int} && return dims
    site = get(scope.samples, name, nothing)
    site isa IID && scope.writes[name] == 1 || return nothing
    haskey(scope.args, name) && return nothing
    haskey(scope.conditioned, name) && return nothing
    rhs = site.tilde.rhs
    isexpr(rhs, :call, 2) && binding(scope, first(rhs.args)) === WD.Dirichlet ||
        return nothing
    α = last(rhs.args)
    v = fixed(scope, α)
    rows = if v isa Vector
        length(v)
    elseif isexpr(α, :call, 2) && binding(scope, first(α.args)) === ones
        dimensions(scope, last(α.args))
    end
    cols = dimensions(scope, site.size)
    return rows isa Int && cols isa Int ? (rows, cols) : nothing
end

# A categorical observation selects one entry of a matrix product. Compute
# just the required dot products, counting repeated (outcome, column) pairs.
function categorical_product(scope, name, product, parameter, idx, y)
    isexpr(parameter, :ref, 3) && first(parameter.args) === name || return nothing
    parameter.args[2] === :(:) || return nothing
    key = last(parameter.args)
    isexpr(key, :ref, 2) && last(key.args) === idx || return nothing
    cols = fixed(scope, first(key.args))
    y isa Vector{Int} && cols isa Vector{Int} && length(cols) == length(y) || return nothing
    isexpr(product, :call, 3) || return nothing
    op, a, b = product.args
    binding(scope, op) === (*) && a isa Symbol && b isa Symbol || return nothing
    left, right = matrix_shape(scope, a), matrix_shape(scope, b)
    left !== nothing && right !== nothing && left[2] == right[1] || return nothing
    counts = Dict{Tuple{Int,Int},Int}()
    for pair in zip(y, cols)
        i, j = pair
        1 <= i <= left[1] && 1 <= j <= right[2] || return nothing
        counts[pair] = get(counts, pair, 0) + 1
    end
    pairs = collect(keys(counts))
    cells = (; rows=first.(pairs), cols=last.(pairs), weights=getindex.(Ref(counts), pairs))
    return :($selected_logmass($a, $b, $(QuoteNode(cells))))
end

function selected_logmass(A, B, cells)
    (; rows, cols, weights) = cells
    if WD.within_compile()
        terms = A[rows, :] .* permutedims(B[:, cols])
        return sum(weights .* log.(vec(sum(terms; dims=2))))
    end
    T = float(promote_type(eltype(A), eltype(B)))
    result = zero(T)
    for t in eachindex(rows)
        p = zero(T)
        for k in axes(A, 2)
            p += A[rows[t], k] * B[k, cols[t]]
        end
        result += weights[t] * log(p)
    end
    return result
end

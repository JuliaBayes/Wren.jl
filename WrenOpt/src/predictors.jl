indexed(expr, idx) =
    isexpr(expr, :ref, 2) && last(expr.args) === idx ? first(expr.args) : nothing

function indexed_vector(scope, expr, idx, n)
    data = fixed(scope, indexed(expr, idx))
    return data isa Vector && length(data) == n ? data : nothing
end

function trial_counts(scope, arg, idx, n)
    t = fixed(scope, arg)
    t isa Base.BitInteger && return t
    counts = indexed_vector(scope, arg, idx, n)
    return counts isa Vector{<:Base.BitInteger} ? counts : nothing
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
        μ = indexed(args[2], idx)
        μ isa Symbol && μ !== idx || return nothing
        all(positive_scale, σ) || return nothing
        logs = scope.drop_constants ? zero(float(eltype(σ))) : QuoteNode(sum(log, σ))
        return :($scaled_score($μ, $(QuoteNode(copy(y))), $(QuoteNode(copy(σ))), $logs))
    end
    y isa Vector{Int} || return nothing
    η = indexed(last(args), idx)
    η isa Symbol && η !== idx || return nothing
    if D in (WD.Binomial, WD.BinomialLogit) && length(args) == 3
        trials = trial_counts(scope, args[2], idx, n)
        trials === nothing && return nothing
        all(i -> 0 <= y[i] <= group_value(trials, i), eachindex(y)) || return nothing
        if scope.drop_constants
            stats = (; z=0, yes=copy(y), no=trials .- y, coefficient=0.0)
        else
            coefficient = WD.logbinom.(Float64.(trials), Float64.(y))
            stats = (; k=copy(y), trials=copy(trials), coefficient)
        end
        if D===WD.BinomialLogit
            groups=logit_groups(trials, y)
            if groups!==nothing
                c=scope.drop_constants ? 0.0 : sum(stats.coefficient)
                return :($shared_trials($η, $(QuoteNode(stats)), $(QuoteNode(groups)), $c))
            end
        end
        # The trial counts are already in the per-row summaries.
        D = D === WD.Binomial ? WD.Bernoulli : WD.BernoulliLogit
    elseif D === WD.PoissonLog && length(args) == 2
        lo, hi = extrema(y)
        lo >= 0 || return nothing
        # Near the mode, k*η and log(k!) both grow like k*log(k). Keep the
        # direct subtraction only while rounding costs about √eps or less.
        stats = if hi * log1p(hi) <= inv(sqrt(eps(Float64)))
            scope.drop_constants ? (; k=copy(y)) :
            (; k=copy(y), logfactorial=WD.loggamma.(Float64.(y) .+ 1))
        else
            (; k=copy(y), correction=WD._stirlerr.(Float64.(max.(y, 1))))
        end
    else
        return nothing
    end
    groups = (; labels=eachindex(y), stats)
    return :($group_score($D, $η, $(QuoteNode(groups))))
end

# Rows with the same number of trials share a multiplier on the
# softplus sum. Keep the row formula when the large count terms in
# that sum and the binomial coefficients could nearly cancel.
function logit_groups(trials, y)
    limit=length(y)÷32
    limit>0 || return nothing
    hi=trials isa Integer ? trials : maximum(trials)
    length(y)*log1p(hi)*hi<=inv(sqrt(eps(Float64))) || return nothing
    trials isa Integer && return ((Int(trials), eachindex(y)),)
    too_many_values(identity, trials, limit) && return nothing
    groups=partition_rows(trials, limit)
    return groups===nothing ? nothing : collect(groups)
end

native_logits(η) = !WD.within_compile() && η isa StridedVector{Float64}

function bernoulli_rows(η, y)
    loss, _=sum_softplus(length(y), nothing) do i, state
        return ifelse(isone(y[i]), -η[i], η[i]), state
    end
    return -loss
end

function shared_trials(η, s, groups, coefficient)
    k=hasproperty(s, :k) ? s.k : s.yes
    if !native_logits(η)
        return group_score(WD.BernoulliLogit, η, (; labels=eachindex(k), stats=s))
    end
    total=coefficient
    for (trials, rows) in groups
        n=Int(trials)
        mass, linear=sum_softplus(length(rows), 0.0) do j, acc
            i=rows[j]
            x=η[i]
            a=ifelse(x>=0, -x, x)
            c=ifelse(x>=0, n-k[i], k[i])
            # A zero count must not multiply an infinite logit.
            return a, acc+c*ifelse(c==0, 0.0, a)
        end
        total+=linear-n*mass
    end
    return total
end

@inline function score(d::WD.PoissonLog, s::NamedTuple{(:k, :logfactorial)})
    T = WD.masstype(d, s.k)
    WD.basefloat(T) === Float64 || return logdensityof(d, s.k)
    return score(d, (; s.k)) - s.logfactorial
end

@inline function score(d::WD.PoissonLog, s::NamedTuple{(:k,)})
    T = WD.masstype(d, s.k)
    η = convert(T, d.logλ)
    rate = exp(η)
    # Avoid 0*(-Inf) at zero rate and Inf-Inf when both k*η and exp(η)
    # overflow for a finite log rate.
    skip_linear = iszero(s.k) | (isfinite(η) & isinf(rate))
    return ifelse(skip_linear, -rate, convert(T, s.k) * η - rate)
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

const PREDICTOR_LAWS = (
    WD.Normal,
    WD.LogNormal,
    WD.Bernoulli,
    WD.BernoulliLogit,
    WD.Binomial,
    WD.BinomialLogit,
    WD.Geometric,
    WD.Poisson,
    WD.PoissonLog,
    WD.Exponential,
)

# Turn a scalar row like a[g[i]] + b*x[i] into the broadcast expression
# a[g] .+ b .* x. Only consume this expression if it saves work.
function row_predictor(scope, expr, idx, n)
    if isexpr(expr, :call, 2)
        f, x = expr.args
        binding(scope, f) in (exp, WD.logistic) || return nothing
        input = row_predictor(scope, x, idx, n)
        return input === nothing ? nothing : Expr(:., f, Expr(:tuple, input))
    elseif isexpr(expr, :call, 3)
        f, left, right = expr.args
        op = binding(scope, f)
        op in (+, -, *) && f === nameof(op) || return nothing
        a = row_predictor(scope, left, idx, n)
        b = row_predictor(scope, right, idx, n)
        (a === nothing || b === nothing) && return nothing
        return Expr(:call, Symbol(".", nameof(op)), a, b)
    elseif isexpr(expr, :ref, 2)
        source, key = expr.args
        source isa Symbol && parameter_shape(scope, source) isa Tuple{Int} || return nothing
        key === idx && return source
        key isa Int && return expr
        selector = indexed(key, idx)
        g = fixed(scope, selector)
        g isa Vector{<:Base.BitInteger} && length(g) == n || return nothing
        return Expr(:ref, source, selector)
    end
    return expr !== idx && parameter_shape(scope, expr) == () ? expr : nothing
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
        key isa Int && return :($predictor_coefficient($source, $key))
        return Expr(:ref, source, replace_columns(key, columns))
    end
    isexpr(x, :call) || return x
    call = Expr(:call, first(x.args))
    for arg in Iterators.drop(x.args, 1)
        push!(call.args, replace_columns(arg, columns))
    end
    return call
end

# Broadcast a length-one slice on the device. Native scalar reads need
# neither the slice nor its reverse-mode buffer.
predictor_coefficient(x, i) = WD.within_compile() ? x[i:i] : x[i]

# Reversing a comparison negates its predictor. Orient each pair once,
# flipping Gaussian observations or interchanging wins and losses. Keep
# the original trial coefficients even when two rows have different totals.
function paired_rows(scope, D, expr, rhs, idx, y)
    D in (WD.Normal, WD.BernoulliLogit, WD.BinomialLogit) || return nothing
    y isa Vector && isexpr(expr, :call, 3) && first(expr.args) === :.- || return nothing
    left, right = expr.args[2:3]
    isexpr(left, :ref, 2) && isexpr(right, :ref, 2) || return nothing
    a, g = left.args
    a isa Symbol && a === first(right.args) || return nothing
    dims = parameter_shape(scope, a)
    dims isa Tuple{Int} || return nothing
    u, v = fixed(scope, g), fixed(scope, last(right.args))
    u isa Vector{Int} && v isa Vector{Int} && length(u) == length(v) == length(y) ||
        return nothing
    all(j -> 1 <= j <= only(dims), u) && all(j -> 1 <= j <= only(dims), v) || return nothing
    shared = ()
    flip = u .> v
    pairs = minmax.(u, v)
    if D === WD.Normal
        y isa Vector{Float64} && length(rhs.args) in (2, 3) || return nothing
        shared = rhs.args[3:end]
        any(x -> WrenCore.occurs_in_expr(x, idx), shared) && return nothing
        groups = group_statistics(scope, D, rhs, ifelse.(flip, .-y, y), pairs)
    else
        length(rhs.args) == (D === WD.BinomialLogit ? 3 : 2) || return nothing
        trials =
            D === WD.BinomialLogit ? trial_counts(scope, rhs.args[2], idx, length(y)) : 1
        trials === nothing && return nothing
        groups = group_statistics(scope, D, rhs, y, pairs, trials, flip)
        D = WD.BernoulliLogit
    end
    groups === nothing && return nothing
    i, j = first.(groups.labels), last.(groups.labels)
    predictor = :($a[$(QuoteNode(i))] .- $a[$(QuoteNode(j))])
    ordered = (; labels=eachindex(groups.labels), groups.stats)
    value = :($group_score($D, $predictor, $(QuoteNode(ordered)), $(shared...)))
    return (; value, guard=scope.drop_constants || :($wide_slope($a)))
end

function predictor_score(scope, D, assigned, rhs, idx, y, indexed_batch)
    y isa Union{Vector,BitVector} && D in PREDICTOR_LAWS || return nothing
    # Keep the original link. For example, logistic can round to one where
    # a direct logit likelihood would still assign mass to a failure.
    link = nothing
    if unary_broadcast(assigned)
        link = binding(scope, first(assigned.args))
        link in (exp, WD.logistic) || return nothing
        assigned = only(assigned.args[2].args)
        known_gathers(scope, assigned) || return nothing
    elseif !isexpr(assigned, :call)
        return nothing
    end
    trials = nothing
    if D in (WD.Binomial, WD.BinomialLogit)
        length(rhs.args) == 3 || return nothing
        trials = trial_counts(scope, rhs.args[2], idx, length(y))
        trials === nothing && return nothing
    elseif D in (WD.Normal, WD.LogNormal)
        length(rhs.args) in (2, 3) || return nothing
    elseif length(rhs.args) != 2
        return nothing
    end
    shared = D in (WD.Normal, WD.LogNormal) ? rhs.args[3:end] : ()
    any(arg -> WrenCore.occurs_in_expr(arg, idx), shared) && return nothing
    expr, intercept = split_intercept(scope, assigned, nothing)
    product = matrix_product(scope, expr)
    if product !== nothing
        X, β = product
        size(X, 1) == length(y) || return nothing
        intercept === nothing || parameter_shape(scope, intercept) == () || return nothing
        groups = group_statistics(scope, D, rhs, y, eachrow(X), trials)
        if groups === nothing
            D === WD.BernoulliLogit && link === nothing || return nothing
            return signed_logits(X, β, intercept, y)
        end
        predictor = Expr(:call, *, QuoteNode(stack(groups.labels; dims=1)), β)
        intercept === nothing || (predictor = :($predictor .+ $intercept))
    else
        columns = Symbol[]
        row_inputs!(columns, scope, assigned, length(y)) && !isempty(columns) ||
            return nothing
        data = map(name -> fixed(scope, name), columns)
        # A rounded Float32 mean count can change the Poisson gradient.
        # Binomial coefficients must also use the predictor's precision.
        D in (WD.Poisson, WD.PoissonLog, WD.Binomial, WD.BinomialLogit) &&
            !any(x -> x isa Vector{Float64}, data) &&
            return nothing
        groups = group_statistics(scope, D, rhs, y, zip(data...), trials)
        groups === nothing && return nothing
        inputs = Dict(
            name => table_input(getindex.(groups.labels, i)) for
            (i, name) in pairs(columns)
        )
        predictor = replace_columns(assigned, inputs)
    end
    link === nothing || (predictor = :($link.($predictor)))
    stats = groups.stats
    if indexed_batch && D === WD.Binomial
        # A directly indexed batch takes log(1 - p), while the scalar
        # distribution uses log1p(-p). Retain the batch complement.
        all(s -> (s.yes + s.no) - s.yes == s.no, stats) || return nothing
        stats = map(s -> (; k=s.yes, trials=s.yes+s.no, s.coefficient), stats)
    end
    trials === nothing || (D = D === WD.Binomial ? WD.Bernoulli : WD.BernoulliLogit)
    ordered = (; labels=eachindex(groups.labels), stats)
    return :($group_score($D, $predictor, $(QuoteNode(ordered)), $(shared...)))
end

# The Bernoulli logit likelihood is -softplus(η) for zero and -softplus(-η)
# for one. Apply these signs to the fixed rows before the matrix product.
function signed_logits(X, β, intercept, y)
    all(x -> iszero(x) || isone(x), y) || return nothing
    signs = ifelse.(isone.(y), -1.0, 1.0)
    design = similar(X, size(X, 1), size(X, 2) + (intercept !== nothing))
    design[:, axes(X, 2)] .= signs .* X
    intercept === nothing || (design[:, end] .= signs)
    width = static_width(X)
    # Sparse multiplication also saves work in the transpose product during AD.
    # Include the intercept column when deciding if the indices pay for themselves.
    if size(design, 2) >= 16 && count(!iszero, design) <= length(design) ÷ 10
        design = sparse(design)
    end
    return :($logistic_score($(QuoteNode(design)), $β, $intercept, $width))
end

# With one or two slopes the reduction can consume each logit directly.
# For wider designs, strided reads cost more than a matrix product unless
# the whole design is small.
function static_width(X)
    n, p = size(X)
    return 0 < p <= 8 && (p <= 2 || n * p <= 256) ? Val(p) : nothing
end

function logistic_score(X, β, intercept, width)
    if WD.within_compile()
        A = X isa SparseMatrixCSC ? Matrix(X) : X
        η = intercept === nothing ? A * β : A[:, 1:(end-1)] * β .+ A[:, end] .* intercept
        return -sum(WD.log1pexp.(η))
    elseif width !== nothing && length(β) == size(X, 2) - (intercept !== nothing)
        slopes = SVector(ntuple(j -> β[j], width))
        if eltype(slopes) === Float64 &&
           intercept isa Union{Float64,Nothing} &&
           size(X, 1) >= 32
            total, _ = sum_softplus(size(X, 1), nothing) do i, state
                logit = intercept === nothing ? 0.0 : X[i, end] * intercept
                for j in eachindex(slopes)
                    logit += X[i, j] * slopes[j]
                end
                return logit, state
            end
            return -total
        end
        T = promote_type(eltype(X), eltype(β))
        total = zero(T)
        for i in axes(X, 1)
            row = SVector(ntuple(j -> X[i, j], width))
            η = dot(row, slopes)
            intercept === nothing || (η += X[i, end] * intercept)
            total += WD.log1pexp(η)
        end
        return -total
    end
    dense = β isa SVector ? collect(β) : β
    coefficients = intercept === nothing ? dense : vcat(dense, intercept)
    # A dense product evaluates 0 * Inf even where a sparse product skips it.
    if X isa SparseMatrixCSC && !all(isfinite, coefficients)
        return -sum_softplus(Matrix(X) * coefficients)
    end
    return -sum_softplus(X * coefficients)
end

function sum_softplus(η)
    # A forward tangent can overflow in the product before log1p rescales it.
    eltype(η) === Float64 || return sum(WD.log1pexp, η)
    return first(sum_softplus((i, _) -> (η[i], nothing), length(η), nothing))
end

# softplus(x) = max(x, 0) + log1p(exp(-abs(x))). Share one logarithm
# across 32 rows. Accumulate the product of (1 + exp(-abs(x))) minus one
# directly so tiny terms survive. Each factor is at most two.
function sum_softplus(step, n, state)
    total = 0.0
    stop = n - n % 32
    for i in 1:32:stop
        head = tail = zero(total)
        for j in i:(i+31)
            x, state = step(j, state)
            positive = x > 0
            head += ifelse(positive, x, zero(x))
            # Saturated logits need no correction. In a cumulative sum a
            # data-dependent branch would also need a reverse-mode tape.
            if state !== nothing || !(x > -log(eps(Float64)))
                tail += exp(ifelse(positive, -x, x)) * (one(x) + tail)
            end
        end
        total += head + log1p(tail)
    end
    for i in (stop+1):n
        x, state = step(i, state)
        total += WD.log1pexp(x)
    end
    return total, state
end

# A growing categorical distribution often appends one weight to a prefix
# of a count vector. A draw can iterate it and a score reads just one entry.
struct PrefixMass{T,D} <: AbstractVector{Float64}
    counts::Vector{Int}
    n::Int
    extra::T
    denominator::D
end
Base.size(p::PrefixMass) = (p.n + 1,)
function Base.getindex(p::PrefixMass, i::Int)
    checkbounds(p, i)
    weight = i <= p.n ? p.counts[i] : p.extra
    return weight / p.denominator
end

function prefix_mass(counts, n, extra, denominator)
    if counts isa Vector{Int} &&
       n isa Int &&
       0 <= n <= length(counts) &&
       extra isa Union{Int,Float64} &&
       denominator isa Union{Int,Float64}
        return PrefixMass(counts, n, extra, denominator)
    end
    return vcat(counts[1:n], extra) ./ denominator
end

function lazy_categories(scope, stmt)
    isempty(scope.buffers) && return nothing
    binding(scope, :/) === (/) || return nothing
    header, body = stmt.args
    isexpr(body, :block) || return nothing
    items = nothing
    for (i, site) in pairs(body.args)
        site isa Union{Sample,Observe} || continue
        distribution(scope, site.rhs) === WD.Categorical && length(site.rhs.args) == 2 ||
            continue
        p = last(site.rhs.args)
        isexpr(p, :call, 3) && first(p.args) === :./ && simple_argument(p) || continue
        _, numerator, denominator = p.args
        calls(scope, numerator, vcat, 2) || continue
        _, prefix, extra = numerator.args
        isexpr(prefix, :ref, 2) || continue
        counts, range = prefix.args
        counts in scope.buffers && calls(scope, range, (:), 2) && range.args[2] === 1 ||
            continue
        # A draw writes its value before Wren scores it. It must not change
        # the counts that the lazy distribution still needs to read.
        simple_argument(site.lhs) || continue
        site isa Sample && site.lhs_top_level_symbol === counts && continue
        n = syntax(last(range.args))
        any(s -> WrenCore.occurs_in_expr(n, s), (:begin, :end)) && continue
        weights = :($prefix_mass($counts, $n, $(syntax(extra)), $(syntax(denominator))))
        items === nothing && (items = copy(body.args))
        items[i] = WrenCore._with_rhs(site, :($(WD.Categorical)($weights)))
    end
    items === nothing && return nothing
    loop = WrenExpr(:for, Any[header, WrenExpr(:block, items)])
    return native_rewrite(scope, stmt, loop)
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
    calls(scope, rhs, WD.Dirichlet, 1) || return nothing
    α = last(rhs.args)
    v = fixed(scope, α)
    rows = if v isa Vector
        length(v)
    elseif calls(scope, α, ones, 1)
        dimensions(scope, last(α.args))
    end
    cols = dimensions(scope, site.size)
    return rows isa Int && cols isa Int ? (rows, cols) : nothing
end

function category_columns(scope, parameter, idx, y)
    isexpr(parameter, :ref, 3) || return nothing
    parameter.args[2] === :(:) || return nothing
    key = last(parameter.args)
    cols = fixed(scope, indexed(key, idx))
    y isa Vector{Int} && cols isa Vector{Int} && length(cols) == length(y) || return nothing
    return cols
end

# Draws from a bank of categorical distributions need only one log mass
# per observed (outcome, column) pair. Never take the log of an unused cell.
function categorical_table(scope, parameter, idx, y)
    cols = category_columns(scope, parameter, idx, y)
    cols === nothing && return nothing
    p = first(parameter.args)
    p isa Symbol && p !== idx || return nothing
    dims = matrix_shape(scope, p)
    dims === nothing && return nothing
    rows = LinearIndices(dims)
    all(i -> checkbounds(Bool, rows, y[i], cols[i]), eachindex(y)) || return nothing
    table = summarize(WD.Categorical, getindex.(Ref(rows), y, cols))
    table === nothing && return nothing
    levels, counts=table
    value = :($category_score($p, $(QuoteNode(levels)), $(QuoteNode(counts))))
    return (; value, guard=:($(size)($p) === $(QuoteNode(dims))))
end

function category_score(p, indices, counts)
    WD.within_compile() && return sum(counts .* log.(vec(p)[indices]))
    return sum(i -> counts[i] * log(p[indices[i]]), eachindex(indices))
end

# A categorical observation selects one entry of a matrix product. Compute
# just the required dot products, counting repeated (outcome, column) pairs.
function categorical_product(scope, name, product, parameter, idx, y)
    cols = category_columns(scope, parameter, idx, y)
    cols === nothing && return nothing
    first(parameter.args) === name || return nothing
    isexpr(product, :call, 3) || return nothing
    op, a, b = product.args
    binding(scope, op) === (*) && a isa Symbol && b isa Symbol || return nothing
    left, right = matrix_shape(scope, a), matrix_shape(scope, b)
    left !== nothing && right !== nothing && left[2] == right[1] || return nothing
    all(i -> 1 <= i <= left[1], y) && all(j -> 1 <= j <= right[2], cols) || return nothing
    # Sparse assembly sums repeated cells and places each column together.
    # Bound its workspace by the data size even for very large label spaces.
    if 0 < left[2] <= 8 && max(left[1], right[2]) <= length(y)
        counts = sparse(y, cols, 1, left[1], right[2])
        cells = word_cells(counts, left[2])
        return :($selected_logmass($a, $b, $(QuoteNode(cells))))
    end
    counts = Dict{Tuple{Int,Int},Int}()
    for pair in zip(y, cols)
        counts[pair] = get(counts, pair, 0) + 1
    end
    pairs = collect(keys(counts))
    cells = (; rows=first.(pairs), cols=last.(pairs), weights=getindex.(Ref(counts), pairs))
    return :($selected_logmass($a, $b, $(QuoteNode(cells))))
end

# Four dot products share one log. Bound each factor first. A product
# of four then lies above 2^-800, including on the reverse pass.
function bounded_masses(A)
    for x in A
        0x1p-100 <= x <= 1.0 || return false
    end
    return true
end
function selected_logmass(A, B, cells)
    (; rows, cols, weights) = cells
    if WD.within_compile()
        terms = A[rows, :] .* permutedims(B[:, cols])
        return sum(weights .* log.(vec(sum(terms; dims=2))))
    elseif hasproperty(cells, :width)
        if eltype(A)===eltype(B)===Float64 && bounded_masses(A) && bounded_masses(B)
            return grouped_logmass(transpose(B), transpose(A), cells, cells.width)
        end
        return column_logmass(A, B, cells, cells.width)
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

# Reuse the short vector of mixture weights for every observed outcome
# in a column. Reactant uses the flat list of cells for its parallel gather.
function column_logmass(A, B, cells, ::Val{K}) where {K}
    (; rows, weights, offsets) = cells
    result = zero(float(promote_type(eltype(A), eltype(B))))
    for j in 1:(length(offsets)-1)
        b = ntuple(k -> B[k, j], Val(K))
        for t in offsets[j]:(offsets[j+1]-1)
            p = zero(result)
            for k in 1:K
                p += A[rows[t], k] * b[k]
            end
            result += weights[t] * log(p)
        end
    end
    return result
end

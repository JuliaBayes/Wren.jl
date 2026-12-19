# Zero-dimensional arrays broadcast like scalars, but are not numbers.
data_shape(x::Number) = ()
data_shape(x::AbstractArray) = ndims(x) == 0 ? nothing : size(x)
data_shape(::Nothing) = nothing

function parameter_shape(scope, name)
    sample = get(scope.samples, name, nothing)
    sample === nothing && return data_shape(fixed(scope, name))
    scope.writes[name] == 1 || return nothing
    haskey(scope.conditioned, name) && return data_shape(scope.conditioned[name])
    # An earlier read can still refer to the argument before the sample binds it.
    haskey(scope.args, name) && return nothing
    if sample isa IID
        distribution(scope, sample.tilde.rhs) === nothing && return nothing
        dims = dimensions(scope, sample.size)
    else
        rhs = sample.rhs
        distribution(scope, rhs) === nothing || return ()
        isexpr(rhs, :call, 3) && binding(scope, first(rhs.args)) === WrenCore.iid ||
            return nothing
        distribution(scope, rhs.args[2]) === nothing && return nothing
        dims = dimensions(scope, last(rhs.args))
    end
    dims == () && return nothing
    return dims isa Integer ? (dims,) : dims
end

# A scalar predictor a + b*x[i] and its broadcast equivalent a .+ b .* x
# share the one-column case of the matrix regression. Keep b in a tuple to
# avoid materializing a one-element parameter vector at each evaluation.
function regression(scope, assigned, rhs, idx, y)
    y isa Vector && length(rhs.args) in (2, 3) || return nothing
    σ = length(rhs.args) == 3 ? rhs.args[3] : 1
    WrenCore.occurs_in_expr(σ, idx) && return nothing
    expr = assigned === nothing ? rhs.args[2] : assigned
    plan = regression_terms(scope, expr, y, assigned === nothing ? idx : nothing)
    plan === nothing && return nothing
    value = :($regression_score($(plan.args...), $σ))
    return (; value, plan.guard)
end

function regression_terms(scope, expr, y, idx)
    intercept = nothing
    if isexpr(expr, :call, 3)
        f, a, b = expr.args
        if idx === nothing ? f === :.+ : binding(scope, f) === (+)
            expr, intercept = parameter_shape(scope, a) == () ? (b, a) : (a, b)
            parameter_shape(scope, intercept) == () || return nothing
        end
    end
    if idx === nothing && isexpr(expr, :call, 3) && binding(scope, first(expr.args)) === (*)
        _, matrix, β = expr.args
        X = fixed(scope, matrix)
        X isa Matrix{Float64} && β isa Symbol || return nothing
        parameter_shape(scope, β) == (size(X, 2),) || return nothing
    else
        slope = 1
        if isexpr(expr, :call, 3)
            f, a, b = expr.args
            (idx === nothing ? f === :.* : binding(scope, f) === (*)) || return nothing
            expr, slope = parameter_shape(scope, a) == () ? (b, a) : (a, b)
            parameter_shape(scope, slope) == () || return nothing
        end
        if idx !== nothing
            isexpr(expr, :ref, 2) && last(expr.args) === idx || return nothing
            expr = first(expr.args)
        end
        x = fixed(scope, expr)
        # Rounding the triangular factor to Float32 can swamp a small residual.
        x isa Vector{Float64} ||
            (x isa Vector{<:Base.BitInteger} && y isa Vector{Float64}) ||
            return nothing
        X = reshape(x, :, 1)
        β = Expr(:tuple, slope)
    end
    n, p = size(X)
    n == length(y) && n > 2 * (p + 2) || return nothing
    all(isfinite, X) && all(isfinite, y) || return nothing

    # Center before QR so large offsets do not swamp a small residual.
    # Keep the intercept column because rounded means need not give zero sums.
    A = Matrix{Float64}(undef, n, p + 1 + (intercept !== nothing))
    A[:, 1:p] = X
    A[:, end] = y
    centers = nothing
    if intercept !== nothing
        A[:, end-1] .= 1
        centers = (;
            x=map(center_column!, eachcol(view(A, :, 1:p))),
            y=center_column!(view(A, :, size(A, 2))),
        )
    end
    # Include the response to retain the orthogonal residual even at low rank.
    R = qr!(A).R
    all(isfinite, R) || return nothing
    stats = (; R, n, centers, z=zero(promote_type(eltype(X), eltype(y))))
    return (; args=(QuoteNode(stats), β, intercept), guard=precision_guard(X, β))
end

# Integer covariates inherit the precision of the slope. Inspect its actual
# type, since the caller can supply Float32 values even for a Float64 prior.
wide_slope(b) = !(eltype(b) <: Integer) && WD.basefloat(eltype(b)) === Float64
precision_guard(x, b) = eltype(x) === Float64 ? true : :($wide_slope($b))

function center_column!(x)
    origin = first(x)
    center = origin + sum(value -> value - origin, x) / length(x)
    x .-= center
    return center
end

function regression_score(s, β, intercept, σ)
    ss = regression_residual(s, β, intercept, σ)
    return s.n * logdensityof(WD.Normal(zero(ss), σ), zero(ss)) - ss / 2
end

function regression_residual(
    s,
    β::Union{AbstractVector,Tuple{Number}},
    intercept,
    σ::Number,
)
    p = size(s.R, 2) - (intercept === nothing ? 1 : 2)
    length(β) == p || throw(DimensionMismatch("expected $p coefficients"))
    a = intercept === nothing ? 0 : intercept
    T = float(promote_type(eltype(β), typeof(s.z), typeof(σ), typeof(a)))
    R = s.R
    if WD.within_compile() && β isa AbstractVector
        R = WD.basefloat(T).(R)
        residual = R[:, 1:p] * β .- R[:, end]
        if intercept !== nothing
            a = a - s.centers.y + sum(s.centers.x .* β)
            residual = residual .+ a .* R[:, end-1]
        end
        return sum(abs2, residual ./ σ)
    end
    if intercept !== nothing
        a -= s.centers.y
        for j in 1:p
            a += s.centers.x[j] * β[j]
        end
    end
    ss = zero(T)
    for i in axes(R, 1)
        r = -convert(T, R[i, end])
        if intercept !== nothing
            r += convert(T, R[i, end-1]) * a
        end
        for j in i:p
            r += convert(T, R[i, j]) * β[j]
        end
        ss += abs2(r / σ)
    end
    return ss
end

# Either coefficient can be shared. Varying coefficients must use the same
# group index so that one line describes every row in the group.
function coefficient(scope, expr)
    parameter_shape(scope, expr) == () && return (expr, nothing)
    isexpr(expr, :ref, 2) && first(expr.args) isa Symbol || return nothing
    name, key = expr.args
    parameter_shape(scope, name) == () && return nothing
    rows = fixed(scope, key)
    return rows isa Vector{Int} ? (name, rows) : nothing
end

function covariate(scope, expr)
    if isexpr(expr, :call, 3) && first(expr.args) === :.-
        x, shift = fixed(scope, expr.args[2]), fixed(scope, expr.args[3])
        x isa Vector && shift isa DataNumber || return nothing
        return x .- shift
    end
    return fixed(scope, expr)
end

function grouped_regression(scope, expr, y, rhs, idx)
    length(rhs.args) in (2, 3) || return nothing
    σ = length(rhs.args) == 3 ? last(rhs.args) : 1
    WrenCore.occurs_in_expr(σ, idx) && return nothing
    isexpr(expr, :call, 3) && first(expr.args) === :.+ || return nothing
    _, a, term = expr.args
    isexpr(term, :call, 3) && first(term.args) === :.* || return nothing
    _, b, input = term.args
    x = covariate(scope, input)
    if !(x isa Vector)
        b, x = input, covariate(scope, b)
    end
    x isa Vector{<:Union{Int,Float64}} && length(x) == length(y) || return nothing
    y isa Vector{<:Union{Int,Float64}} && all(isfinite, y) && all(isfinite, x) ||
        return nothing
    left, right = coefficient(scope, a), coefficient(scope, b)
    (left === nothing || right === nothing) && return nothing
    a, ga = left
    b, gb = right
    (ga === nothing || gb === nothing || ga === gb) || return nothing
    index = ga === nothing ? gb : ga
    index === nothing && return nothing
    length(index) == length(y) || return nothing
    rows = partition_rows(index)
    rows === nothing && return nothing
    labels = Base.OneTo(length(rows))
    all(i -> haskey(rows, i), labels) || return nothing
    stats = map(labels) do i
        centered_line(view(x, rows[i]), view(y, rows[i]))
    end
    any(isnothing, stats) && return nothing
    z = zero(promote_type(eltype(x), eltype(y)))
    summary = (; rows=stats, n=length(y), z)
    value = :($grouped_line_score($a, $b, $(QuoteNode(summary)), $σ))
    return (; value, guard=precision_guard(x, b))
end

# Project the centered response on a unit vector along the centered covariate.
# Compute the residual directly to retain small errors at a nearly exact fit.
function centered_line(x, y)
    u, v = centered_moments(x), centered_moments(y)
    (u === nothing || v === nothing) && return nothing
    scale = sqrt(u.ss)
    dx(i) = iszero(scale) ? 0.0 : ((x[i] - u.origin) - u.offset) / scale
    dy(i) = (y[i] - v.origin) - v.offset
    projection = sum(i -> dx(i) * dy(i), eachindex(x))
    residual = sqrt(sum(i -> abs2(dy(i) - projection * dx(i)), eachindex(x)))
    isfinite(residual) || return nothing
    return (;
        u.n,
        x0=u.origin,
        y0=v.origin,
        mx=u.offset,
        my=v.offset,
        scale,
        projection,
        residual,
    )
end

@inline function line_quadratic(a, b, s, σ)
    (; n, x0, y0, mx, my, scale, projection, residual) = s
    center = ((a - y0) + b * x0) + (b * mx - my)
    return n * abs2(center / σ) + abs2((b * scale - projection) / σ) + abs2(residual / σ)
end

group_value(x::Number, i) = x
group_value(x, i) = x[i]

function grouped_line_score(a, b, stats, σ)
    T = float(promote_type(eltype(a), eltype(b), typeof(σ), typeof(stats.z)))
    indices = eachindex(stats.rows)
    ss = if WD.within_compile()
        α = a isa Number || axes(a) == (indices,) ? a : a[indices]
        β = b isa Number || axes(b) == (indices,) ? b : b[indices]
        names = keys(first(stats.rows))
        columns = map(name -> getproperty.(stats.rows, name), names)
        cells = broadcast(α, β, columns...) do intercept, slope, fields...
            line_quadratic(intercept, slope, NamedTuple{names}(fields), σ)
        end
        sum(cells)
    else
        total = zero(T)
        for i in indices
            total += line_quadratic(group_value(a, i), group_value(b, i), stats.rows[i], σ)
        end
        total
    end
    return stats.n * logdensityof(WD.Normal(zero(T), σ), zero(T)) - convert(T, ss) / 2
end

# With equally many observations in every cell, centered row and column
# effects are orthogonal. Keep the error left after fitting both margins.
function crossed_regression(scope, expr, y, rhs, idx)
    y isa Vector{Float64} && length(rhs.args) in (2, 3) || return nothing
    σ = length(rhs.args) == 3 ? last(rhs.args) : 1
    WrenCore.occurs_in_expr(σ, idx) && return nothing
    isexpr(expr, :call, 3) && first(expr.args) === :.+ || return nothing
    left, right = coefficient(scope, expr.args[2]), coefficient(scope, expr.args[3])
    (left === nothing || right === nothing) && return nothing
    a, g = left
    b, h = right
    (g === nothing || h === nothing) && return nothing
    n = length(y)
    length(g) == length(h) == n || return nothing
    rows, cols = parameter_shape(scope, a), parameter_shape(scope, b)
    rows isa Tuple{Int} && cols isa Tuple{Int} || return nothing
    p, q = only(rows), only(cols)
    q > 0 && 0 < p <= div(n, q) && n % (p*q) == 0 || return nothing
    counts = zeros(Int, p, q)
    origin = first(y)
    row, col = zeros(p), zeros(q)
    for i in eachindex(y)
        checkbounds(Bool, counts, g[i], h[i]) || return nothing
        counts[g[i], h[i]] += 1
        row[g[i]] += y[i] - origin
        col[h[i]] += y[i] - origin
    end
    all(==(div(n, p*q)), counts) || return nothing
    grand = sum(col) / n
    row ./= div(n, p)
    col .= col ./ div(n, q) .- grand
    residual = sqrt(sum(i -> abs2((y[i] - origin) - row[g[i]] - col[h[i]]), eachindex(y)))
    isfinite(residual) || return nothing
    stats = (; n, origin, row, col, residual)
    value = :($crossed_score($a, $b, $(QuoteNode(stats)), $σ))
    guard = :($wide_slope($a) && $wide_slope($b))
    return (; value, guard)
end

function crossed_score(a, b, s, σ)
    p, q = length(s.row), length(s.col)
    # Move the second effect's mean to the first, leaving two sums of squares.
    a0 = WD.within_compile() ? sum(a[1:1]) : first(a)
    b0 = WD.within_compile() ? sum(b[1:1]) : first(b)
    base = (a0 + b0) - s.origin
    shift = (WD.within_compile() ? sum(b .- b0) : sum(x -> x - b0, b)) / q
    if WD.within_compile()
        rows = sum(abs2, ((a .- a0) .+ base .+ (shift .- s.row)) ./ σ)
        cols = sum(abs2, ((b .- b0) .- (shift .+ s.col)) ./ σ)
    else
        rows = sum(i -> abs2(((a[i] - a0) + base + (shift - s.row[i])) / σ), 1:p)
        cols = sum(i -> abs2(((b[i] - b0) - (shift + s.col[i])) / σ), 1:q)
    end
    ss = div(s.n, p) * rows + div(s.n, q) * cols + abs2(s.residual / σ)
    return s.n * logdensityof(WD.Normal(0.0, σ), 0.0) - ss / 2
end

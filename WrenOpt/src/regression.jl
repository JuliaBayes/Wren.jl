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
    if sample isa Sample && sample.rhs isa Symbol && !haskey(scope.writes, sample.rhs)
        scalar_prior(get(scope.args, sample.rhs, nothing)) && return ()
    end
    info = site_call(scope, sample; inference=true)
    info === nothing && return nothing
    if info.D === WD.MvNormalScale
        prior = diagonal_prior(scope, info)
        return prior === nothing ? nothing : size(prior.σ)
    end
    return native_family(info.D) <: WD.UnivariateDist ? info.shape : nothing
end

# A scalar predictor a + b*x[i] and its broadcast equivalent a .+ b .* x
# share the one-column case of the matrix regression. Keep b in a tuple to
# avoid materializing a one-element parameter vector at each evaluation.
function regression(scope, D, assigned, rhs, idx, y; kernel=regression_score)
    y isa Vector && length(rhs.args) in (2, 3) || return nothing
    σ = length(rhs.args) == 3 ? rhs.args[3] : 1
    widths = nothing
    jac = 0.0
    if D === WD.LogNormal
        y isa Vector{Float64} && all(>(0), y) || return nothing
        y = log.(y)
        scope.drop_constants || (jac = sum(y))
    end
    expr = assigned === nothing ? rhs.args[2] : assigned
    row = assigned === nothing ? idx : nothing
    if WrenCore.occurs_in_expr(σ, idx)
        scales = row_scales(scope, σ, idx, length(y))
        if scales === nothing
            groups = grouped_parameter(scope, σ, idx, length(y))
            groups === nothing && return nothing
            return scale_regression(scope, expr, row, y, groups, jac)
        end
        σ = common_scale(scales)
        widths = scales.divide ? inv.(scales.e) : scales.e
        all(isfinite, widths) || return nothing
    end
    if widths !== nothing
        value = weighted_mean_score(scope, expr, row, y, widths, σ)
        if value !== nothing
            iszero(jac) || (value = :($(-)($value, $(QuoteNode(jac)))))
            return (; value, guard=precision_guard(y, expr))
        end
    end
    plan = regression_terms(scope, expr, y, row, widths)
    if plan === nothing && y isa Vector{Float64}
        design = formula_design(scope, expr, row, length(y))
        if design !== nothing
            X, β, intercept = design
            plan = factor_design(X, y, β, intercept, widths)
        end
    end
    if plan !== nothing
        scope.aggressive && plan.guard === true && plan_rotation!(scope, plan.args, σ)
        value = :($kernel($(plan.args...), $σ))
        widths === nothing || scope.drop_constants || (jac += sum(log, widths))
        iszero(jac) || (value = :($(-)($value, $(QuoteNode(jac)))))
        return (; value, plan.guard)
    end
    widths === nothing && D === WD.Normal || return nothing
    if assigned === nothing
        isexpr(expr, :call, 3) && first(expr.args) === :+ || return nothing
        expr = row_predictor(scope, expr, idx, length(y))
    end
    isexpr(expr, :call, 3) && first(expr.args) === :.+ || return nothing
    design = line_design(scope, expr, length(y))
    design === nothing || return grouped_regression(scope, design, y, σ)
    plan = intercept_design(scope, expr, y)
    plan === nothing && return crossed_regression(scope, expr, y, σ)
    (; a, β, stats) = plan
    if scope.aggressive
        # A short fixed design lets Julia specialize the inner product.
        # Keep the two parts of each centered mean separate.
        p = size(stats.X, 2)
        p <= 8 && (stats = (; stats..., width=Val(p)))
    end
    value = :($intercept_score($(QuoteNode(stats)), $β, $a, $σ))
    guard = :($wide_slope($β) && $a isa $AbstractVector && $wide_slope($a))
    return (; value, guard)
end

# Delay the rotation until we know which draws precede the slopes.
function plan_rotation!(scope, args, σ)
    stats, name, intercept = args
    name isa Symbol && scope.groups !== nothing && !haskey(scope.groups, name) || return
    prior = get(scope.samples, name, nothing)
    prior isa IID && distribution(scope, prior.tilde.rhs) === WD.Normal || return
    all(x -> fixed(scope, x) isa Real, prior.tilde.rhs.args[2:end]) || return
    (; R) = stats.value
    p = size(R, 2) - (intercept === nothing ? 1 : 2)
    p > 1 && parameter_shape(scope, name) == (p,) || return
    scope.groups[name] = (; rotation=stats.value, σ, intercept)
end

function regression_map(scope, plan, info, stmts, i)
    (; σ, intercept) = plan
    (; R, n, centers) = plan.rotation
    p = only(info.shape)
    prior = prior_law(scope, info)
    prior isa WD.Normal || return nothing
    noise = available_noise(scope, σ, stmts, i)
    if noise !== nothing && (
        intercept === nothing ||
        fixed(scope, intercept) isa Real ||
        any(s -> s === get(scope.samples, intercept, nothing), view(stmts, 1:(i-1)))
    )
        # Undo the column centering within the small QR. The projection of
        # the intercept then shifts only the conditional location.
        X = R[:, 1:p]
        y = R[:, end]
        if centers !== nothing
            X .+= R[:, end-1] .* transpose(centers.x)
            y .+= centers.y .* R[:, end-1]
        end
        all(isfinite, X) && all(isfinite, y) || return nothing
        U, d, V = svd(X)
        loc = transpose(U)*(y - X*fill(prior.μ, p))
        offset = centers === nothing ? zeros(p) : transpose(U)*R[:, end-1]
        all(isfinite, loc) && all(isfinite, offset) || return nothing
        fit = (; V, d, loc, offset, width=static_width(V))
        return :($conditional_rotation(
            $(info.rhs),
            $(QuoteNode(fit)),
            $noise,
            $(something(intercept, 0.0)),
        ))
    end
    # A scale drawn later cannot enter this triangular map. Keep the
    # fixed rotation based on a residual estimate for standard priors.
    prior.μ == 0 && prior.σ == 1 || return nothing
    noise = fixed(scope, σ)
    noise === nothing && (noise = abs(R[end, end]) / sqrt(n - size(R, 2) + 1))
    noise isa Float64 && positive_scale(noise) || return nothing
    _, s, V = svd(R[1:p, 1:p])
    width = noise ./ hypot.(noise, s)
    # Skip nearly isotropic blocks and poorly resolved inverse transforms.
    sqrt(eps(Float32)) < first(width) / last(width) < 0.25 || return nothing
    return QuoteNode((; V, width, jac=sum(log, width)))
end

function weighted_mean_score(scope, expr, idx, y, widths, σ)
    if idx !== nothing && expr !== idx && parameter_shape(scope, expr) == ()
        s = weighted_normal(y, widths; aggressive=scope.drop_constants)
        s === nothing && return nothing
        return :($normal_kernel($expr, $(QuoteNode(s)), $σ))
    end
    y isa Vector{Float64} || return nothing
    grouped = grouped_parameter(scope, expr, idx, length(y))
    grouped === nothing && return nothing
    name, selector = grouped
    groups = group_statistics(selector) do rows
        weighted_normal(view(y, rows), view(widths, rows); aggressive=scope.drop_constants)
    end
    groups === nothing && return nothing
    return :($group_score($(WD.Normal), $name, $(QuoteNode(groups)), $σ))
end

function split_intercept(scope, expr, idx)
    intercept = nothing
    if isexpr(expr, :call, 3)
        f, a, b = expr.args
        if idx === nothing ? f === :.+ : binding(scope, f) === (+)
            expr, intercept = parameter_shape(scope, a) == () ? (b, a) : (a, b)
        end
    end
    return expr, intercept
end

function matrix_product(scope, expr)
    isexpr(expr, :call, 3) || return nothing
    f, matrix, β = expr.args
    binding(scope, f) === (*) && β isa Symbol || return nothing
    X = fixed(scope, matrix)
    X isa Matrix{Float64} && parameter_shape(scope, β) == (size(X, 2),) || return nothing
    return X, β
end

# Julia parses a + b*x + c*z as one call but a .+ b.*x .+ c.*z as a tree.
# Only flatten addition. Products must each have one fixed data column.
function formula_design(scope, expr, idx, n)
    isexpr(expr, :call) || return nothing
    plus, times = idx === nothing ? (:.+, :.*) : (:+, :*)
    binding(scope, :+) === (+) && binding(scope, :*) === (*) || return nothing
    columns = Vector{Float64}[]
    slopes = Any[]
    intercept = nothing
    pending = Any[expr]
    while !isempty(pending)
        term = pop!(pending)
        if isexpr(term, :call) && first(term.args) === plus
            for j in length(term.args):-1:2
                push!(pending, term.args[j])
            end
        elseif isexpr(term, :call, 3) && first(term.args) === times
            _, b, x = term.args
            col = design_column(scope, x, idx)
            if !(col isa Vector{Float64})
                b, col = x, design_column(scope, b, idx)
            end
            col isa Vector{Float64} && length(col) == n || return nothing
            b = formula_coefficient(scope, b, idx)
            b === nothing && return nothing
            push!(columns, col)
            push!(slopes, b)
        elseif intercept === nothing
            intercept = formula_coefficient(scope, term, idx)
            intercept === nothing && return nothing
        else
            return nothing
        end
    end
    0 < length(columns) && n > 2 * (length(columns) + 2) || return nothing
    return stack(columns), :($formula_slopes($(slopes...))), intercept
end

function formula_coefficient(scope, x, idx)
    x === idx && return nothing
    parameter_shape(scope, x) == () && return x
    isexpr(x, :ref, 2) || return nothing
    name, j = x.args
    name isa Symbol && name !== idx && j isa Int || return nothing
    dims = parameter_shape(scope, name)
    dims isa Tuple{Int} && 1 <= j <= only(dims) || return nothing
    return :($(sum)($predictor_coefficient($name, $j)))
end

# Promote each product with its Float64 column before mixing coefficient
# types. Read indexed coefficients through a length-one slice on the device.
function formula_slopes(xs...)
    WD.within_compile() && return vcat(map(x -> x .* 1.0, xs)...)
    slopes = map(x -> x * 1.0, xs)
    return length(xs) <= 8 ? SVector(slopes) : collect(slopes)
end

# A transform of a fixed column belongs in the design, before QR. Leave
# domain errors to the original evaluator, including at the first bad row.
function design_column(scope, expr, idx)
    if idx === nothing && unary_broadcast(expr)
        input = only(expr.args[2].args)
    elseif idx !== nothing && isexpr(expr, :call, 2)
        input = indexed(expr.args[2], idx)
    else
        return fixed(scope, idx === nothing ? expr : indexed(expr, idx))
    end
    x = fixed(scope, input)
    x isa Vector{Float64} || return nothing
    return fixed_transform(binding(scope, first(expr.args)), x, idx === nothing)
end

function regression_terms(scope, expr, y, idx, widths=nothing)
    design = regression_inputs(scope, expr, y, idx)
    design === nothing && return nothing
    X, β, intercept = design
    return factor_design(X, y, β, intercept, widths, !isexpr(β, :tuple))
end

function regression_inputs(scope, expr, y, idx)
    expr, intercept = split_intercept(scope, expr, idx)
    intercept === nothing || parameter_shape(scope, intercept) == () || return nothing
    product = idx === nothing ? matrix_product(scope, expr) : nothing
    if product !== nothing
        X, β = product
    else
        slope = 1
        if isexpr(expr, :call, 3)
            f, a, b = expr.args
            (idx === nothing ? f === :.* : binding(scope, f) === (*)) || return nothing
            expr, slope = parameter_shape(scope, a) == () ? (b, a) : (a, b)
            parameter_shape(scope, slope) == () || return nothing
        end
        x = design_column(scope, expr, idx)
        # Rounding the triangular factor to Float32 can swamp a small residual.
        x isa Vector{Float64} ||
            (x isa Vector{<:Base.BitInteger} && y isa Vector{Float64}) ||
            return nothing
        X = reshape(x, :, 1)
        β = Expr(:tuple, slope)
    end
    return X, β, intercept
end

# Each sampled scale weights a different residual norm. Factor the fixed
# rows within each label, even when no two predictor rows coincide.
function scale_regression(scope, expr, idx, y, groups, jac)
    y isa Vector{Float64} || return nothing
    σ, labels = groups
    design = regression_inputs(scope, expr, y, idx)
    design === nothing && (design = formula_design(scope, expr, idx, length(y)))
    design === nothing && return nothing
    X, β, intercept = design
    size(X, 1) == length(y) && eltype(X) === Float64 || return nothing
    p = size(X, 2)
    p > 0 && !isempty(y) || return nothing
    # Large offsets can round away variations in the original fitted value
    # that a centered factor would retain. Keep such data on the row path.
    bound = max(maximum(abs, y), p*maximum(abs, X))
    bound * sqrt(eps(Float64)) < 1 || return nothing
    rows = partition_rows(labels)
    rows === nothing && return nothing
    length(y) > 2 * length(rows) * (size(X, 2) + 2) || return nothing
    selected = collect(keys(rows))
    k = only(parameter_shape(scope, σ))
    all(g -> 1 <= g <= k, selected) || return nothing
    stats = map(selected) do g
        ix = rows[g]
        regression_factor(view(X, ix, :), view(y, ix), intercept, nothing, false)
    end
    any(isnothing, stats) && return nothing
    # Stack the short, possibly rectangular factors for one matrix product.
    R = reduce(vcat, [s.R for s in stats])
    rows = reduce(vcat, [fill(i, size(s.R, 1)) for (i, s) in pairs(stats)])
    means = if intercept !== nothing
        (;
            x=stack([s.centers.x for s in stats]; dims=1),
            y=[s.centers.y for s in stats],
            column=R[:, end-1],
        )
    end
    data = (; selected, rows, counts=[s.n for s in stats], X=R[:, 1:p], y=R[:, end], means)
    isexpr(β, :tuple) && (β = :($formula_slopes($(β.args...))))
    value = :($scale_regression_score($(QuoteNode(data)), $β, $intercept, $σ))
    iszero(jac) || (value = :($(-)($value, $jac)))
    guard = :($safe_group_scale($bound, $β, $intercept))
    return (; value, guard)
end

function safe_group_scale(bound, β, intercept)
    WD.within_compile() && return true
    a = intercept === nothing ? 0.0 : abs(intercept)
    return a + bound * maximum(abs, β) < sqrt(floatmax(Float64))
end

group_normalizer(σ) = logdensityof(WD.Normal(0.0, σ), 0.0)

function scale_regression_score(s, β, intercept, σ)
    scales = σ[s.selected]
    residual = s.X * β .- s.y
    if intercept !== nothing
        offset = intercept .+ s.means.x * β .- s.means.y
        residual = residual .+ s.means.column .* offset[s.rows]
    end
    normalizers = group_normalizer.(scales)
    return sum(s.counts .* normalizers) - sum(x -> abs2(x)/2, residual ./ scales[s.rows])
end

function factor_design(X, y, β, intercept, widths=nothing, vector=true)
    n, p = size(X)
    n == length(y) && n > 2 * (p + 2) || return nothing
    all(isfinite, X) && all(isfinite, y) || return nothing

    stats = regression_factor(X, y, intercept, widths, vector)
    stats === nothing && return nothing
    return (; args=(QuoteNode(stats), β, intercept), guard=precision_guard(X, β))
end

function regression_factor(X, y, intercept, widths, vector)
    n, p = size(X)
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
    # Whiten the whole centered row, including the column of ones. The
    # residual norm then weights row i by the inverse of its variance.
    if widths !== nothing
        A ./= widths
        all(isfinite, A) || return nothing
    end
    # Include the response to retain the orthogonal residual even at low rank.
    R = qr!(A).R
    all(isfinite, R) || return nothing
    stats = (; R, n, centers, z=zero(promote_type(eltype(X), eltype(y))))
    if intercept !== nothing && vector && 0 < p <= 8
        stats = (; stats..., width=Val(p))
    end
    return stats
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

# Read a[g] .+ X*β or a[g] .+ β[1].*x .+ β[2].*z. Keep the coefficients
# in parameter order so both forms can use the same matrix product.
function intercept_design(scope, expr, y)
    y isa Vector{Float64} && isexpr(expr, :call, 3) && first(expr.args) === :.+ ||
        return nothing
    product = matrix_product(scope, last(expr.args))
    if product !== nothing
        expr = expr.args[2]
        X, β = product
        size(X, 1) == length(y) || return nothing
        columns = eachcol(X)
    else
        cols = Vector[]
        β = nothing
        while isexpr(expr, :call, 3) && first(expr.args) === :.+
            _, expr, term = expr.args
            isexpr(term, :call, 3) && first(term.args) === :.* || return nothing
            _, b, x = term.args
            isexpr(b, :ref, 2) || return nothing
            name, j = b.args
            name isa Symbol && (β === nothing || name === β) || return nothing
            β = name
            dims = parameter_shape(scope, β)
            dims isa Tuple{Int} && j === only(dims) - length(cols) || return nothing
            col = fixed(scope, x)
            col isa Vector{<:Union{Int,Float64}} || return nothing
            length(col) == length(y) || return nothing
            push!(cols, col)
        end
        parameter_shape(scope, β) == (length(cols),) || return nothing
        columns = reverse!(cols)
    end
    group = coefficient(scope, expr)
    group === nothing && return nothing
    a, g = group
    g isa Vector{Int} && length(g) == length(y) && a !== β || return nothing
    stats = intercept_stats(g, columns, y)
    stats === nothing && return nothing
    return (; a, β, stats, integer_columns=any(col -> eltype(col) <: Integer, columns))
end

function intercept_stats(g, columns, y)
    n, p = length(y), length(columns)
    2 * (p + 1) < n || return nothing
    rows = indexed_rows(g)
    rows === nothing && return nothing

    # Within each group, centered residuals are orthogonal to its intercept.
    # One small QR factor handles all deviations. Only the group means
    # still need the random effects at evaluation time.
    A = Matrix{Float64}(undef, n, p + 1)
    for (j, col) in enumerate(columns)
        A[:, j] = col
    end
    A[:, end] = y
    means = center_groups!(A, rows)
    all(isfinite, A) || return nothing
    R = qr!(A).R
    all(isfinite, R) || return nothing
    return (; n, R, z=0.0, means...)
end

function center_groups!(A, groups, shifts=nothing)
    origins = similar(A, length(groups), size(A, 2))
    offsets = similar(origins)
    counts = length.(groups)
    for (i, indices) in pairs(groups), j in axes(A, 2)
        # Store a mean as origin + offset. Rounding them together can
        # add a spurious residual when the noise is small.
        col = view(A, indices, j)
        origins[i, j] = first(col)
        col .-= origins[i, j]
        shifts === nothing || (col .+= view(shifts, indices, j))
        offsets[i, j] = sum(col) / counts[i]
        col .-= offsets[i, j]
    end
    return (;
        counts,
        X=origins[:, 1:(end-1)],
        y=origins[:, end],
        dx=offsets[:, 1:(end-1)],
        dy=offsets[:, end],
    )
end

# After integration, groups of equal size have the same residual weight.
# Center their means a second time and reduce each set of deviations by QR.
function marginal_means(s)
    rows = partition_rows(s.counts)
    rows === nothing && return s
    width = size(s.R, 2)
    length(rows) * width < length(s.counts) || return s
    counts = collect(keys(rows))
    groups = [rows[n] for n in counts]
    A = hcat(s.X, s.y)
    means = center_groups!(A, groups, hcat(s.dx, s.dy))
    all(isfinite, A) || return s
    factors = zeros(length(groups) * width, width)
    for (i, indices) in pairs(groups)
        length(indices) == 1 && continue
        R = qr!(A[indices, :]).R
        all(isfinite, R) || return s
        factors[(i-1)*width .+ axes(R, 1), :] = R
    end
    return (; s.n, s.R, s.z, means..., frequency=means.counts, counts, factors)
end

# The mean of n residuals has variance σ²/n. Integrating out a Gaussian
# intercept adds its variance and changes the normalizing constant.
mean_penalty(δ, n, σ, ::Nothing) = n * abs2(δ / σ)
function mean_penalty(δ, n, σ, variance)
    w = n * variance
    return log1p(w) + n * abs2(δ / σ) / (1 + w)
end

function class_penalty(δ, n, σ, variance, freq, ss)
    w = n * variance
    return freq * log1p(w) + n * (freq * abs2(δ / σ) + ss) / (1 + w)
end

mean_errors(s, β, μ) = ((μ .- s.y) .+ s.X * β) .+ (s.dx * β .- s.dy)

function intercept_score(s, β, a, σ, mult=1.0, shift=0.0)
    scale = hasproperty(s, :width) ? one(σ) : σ
    ss = regression_residual(s, β, nothing, scale)
    variance = nothing
    if a isa WD.Normal
        variance = abs2(mult * a.σ / σ)
        a = mult * a.μ + shift
    end
    if WD.within_compile()
        μ = a isa Number || axes(a) == axes(s.y) ? a : a[eachindex(s.y)]
        δ = mean_errors(s, β, μ)
        if hasproperty(s, :factors)
            residual = s.factors[:, 1:(end-1)] * β .- s.factors[:, end]
            squares = vec(sum(reshape(abs2.(residual ./ σ), size(s.R, 2), :); dims=1))
            ss += sum(class_penalty.(δ, s.counts, σ, variance, s.frequency, squares))
        else
            ss += sum(mean_penalty.(δ, s.counts, scale, variance))
        end
    else
        slopes = hasproperty(s, :width) ? ntuple(j -> β[j], s.width) : β
        for i in eachindex(s.y)
            δ = group_value(a, i) - s.y[i]
            offset = -s.dy[i]
            for j in eachindex(slopes)
                δ += s.X[i, j] * slopes[j]
                offset += s.dx[i, j] * slopes[j]
            end
            if hasproperty(s, :factors)
                width = size(s.R, 2)
                squares = zero(ss)
                for k in 1:min(width, s.frequency[i])
                    row = (i - 1) * width + k
                    r = -s.factors[row, end]
                    for j in k:length(β)
                        r += s.factors[row, j] * β[j]
                    end
                    squares += abs2(r / σ)
                end
                ss += class_penalty(
                    δ + offset,
                    s.counts[i],
                    σ,
                    variance,
                    s.frequency[i],
                    squares,
                )
            else
                ss += mean_penalty(δ + offset, s.counts[i], scale, variance)
            end
        end
    end
    hasproperty(s, :width) && (ss = (ss / σ) / σ)
    return s.n * logdensityof(WD.Normal(zero(ss), σ), zero(ss)) - ss / 2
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
            a = a + sum(s.centers.x .* β) - s.centers.y
            residual = residual .+ a .* R[:, end-1]
        end
        return sum(abs2, residual ./ σ)
    end
    if intercept !== nothing && hasproperty(s, :width)
        return static_residual(s, β, a, σ, s.width)
    end
    if intercept !== nothing
        # Form the fitted mean before subtracting the response, as in the
        # original predictor. A tiny difference here is amplified by 1/σ².
        for j in 1:p
            a += s.centers.x[j] * β[j]
        end
        a -= s.centers.y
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

# After QR, the whole regression can fit in a small matrix even when the
# original data had thousands of rows. The last two columns encode the
# intercept and response. Keep the final orthogonal residual in the norm.
function static_residual(s, β, a, σ, ::Val{P}) where {P}
    R = SMatrix{P+2,P+2}(s.R)
    slopes = SVector(ntuple(j -> β[j], Val(P)))
    base = a + dot(SVector{P}(s.centers.x), slopes) - s.centers.y
    v = SVector(ntuple(j -> j <= P ? slopes[j] : (j == P+1 ? base : -one(base)), Val(P+2)))
    return sum(abs2, (R * v) ./ σ)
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

# Joint scoring and Gaussian marginalization use the same group partition.
function line_design(scope, expr, n)
    isexpr(expr, :call, 3) && first(expr.args) === :.+ || return nothing
    _, a, term = expr.args
    isexpr(term, :call, 3) && first(term.args) === :.* || return nothing
    _, b, input = term.args
    x = covariate(scope, input)
    if !(x isa Vector)
        b, x = input, covariate(scope, b)
    end
    x isa Vector && length(x) == n || return nothing
    left, right = coefficient(scope, a), coefficient(scope, b)
    (left === nothing || right === nothing) && return nothing
    a, ga = left
    b, gb = right
    (ga === nothing || gb === nothing || ga === gb) || return nothing
    return (; a, b, x, ga, gb)
end

function centered_lines(x, y, selector)
    selector === nothing && return [centered_line(x, y)]
    length(selector) == length(y) || return nothing
    rows = indexed_rows(selector)
    rows === nothing && return nothing
    return map(rows) do indices
        centered_line(view(x, indices), view(y, indices))
    end
end

function grouped_regression(scope, design, y, σ)
    (; a, b, x, ga, gb) = design
    ga === nothing && gb === nothing && return nothing
    x isa Vector{<:Union{Int,Float64}} && y isa Vector{<:Union{Int,Float64}} ||
        return nothing
    stats = centered_lines(x, y, ga === nothing ? gb : ga)
    (stats === nothing || any(isnothing, stats)) && return nothing
    z = zero(promote_type(eltype(x), eltype(y)))
    summary = (; rows=stats, n=length(y), z)
    if scope.aggressive
        # Within-group residuals share the same noise variance. Pool their
        # squared lengths once, then apply the common scale after summation.
        residual = sum(s -> abs2(s.residual), stats)
        if isfinite(residual)
            # With orthogonal columns, each group supplies independent
            # intercept and slope estimates. Decide on each block separately.
            if all(s -> iszero(s.x0 + s.mx) && s.scale > 0, stats)
                width = fixed(scope, σ)
                df = length(y) - 2 * length(stats)
                noise =
                    positive_scale(width) ? abs2(float(width)) :
                    df > 0 ? residual / df : nothing
                base = first(stats).y0
                plan_group!(
                    scope,
                    a,
                    stats,
                    σ,
                    noise,
                    base,
                    s -> (s.y0 - base) + s.my,
                    s -> inv(s.n),
                )
                plan_group!(
                    scope,
                    b,
                    stats,
                    σ,
                    noise,
                    0.0,
                    s -> s.projection / s.scale,
                    s -> inv(abs2(s.scale)),
                )
            end
            rows = map(s -> Base.structdiff(s, (; residual)), stats)
            summary = (; rows, n=length(y), z, residual)
        end
    end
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
    (; n, x0, y0, mx, my, scale, projection) = s
    center = ((a - y0) + b * x0) + (b * mx - my)
    if !hasproperty(s, :residual)
        return n * abs2(center) + abs2(b * scale - projection)
    end
    return n * abs2(center / σ) + abs2((b * scale - projection) / σ) + abs2(s.residual / σ)
end

group_value(x::Number, i) = x
group_value(x, i) = x[i]

# All groups share the same noise scale. Their within-group errors combine
# into one length. Only the distances to the group means vary by proposal.
function pooled_means(groups, aggressive)
    residual = norm(s.residual for s in groups.stats)
    isfinite(residual) || return nothing
    rows = map(s -> (; s.n, s.origin, s.offset), groups.stats)
    return (;
        groups.labels,
        rows,
        n=sum(s -> s.n, rows),
        residual,
        aggressive=Val(aggressive),
    )
end

function group_normal_score(a, s, σ)
    scale = s.aggressive isa Val{true} ? one(σ) : σ
    ss = abs2(s.residual / scale)
    if WD.within_compile()
        μ = s.labels isa Base.OneTo && axes(a) == (s.labels,) ? a : a[s.labels]
        rows = columns(s.rows)
        ss += sum(rows.n .* abs2.(((μ .- rows.origin) .- rows.offset) ./ scale))
    else
        for i in eachindex(s.rows)
            row = s.rows[i]
            δ = (a[s.labels[i]] - row.origin) - row.offset
            ss += row.n * abs2(δ / scale)
        end
    end
    s.aggressive isa Val{true} && (ss = (ss / σ) / σ)
    return s.n * logdensityof(WD.Normal(zero(ss), σ), zero(ss)) - ss / 2
end

function grouped_line_score(a, b, stats, σ)
    T = float(promote_type(eltype(a), eltype(b), typeof(σ), typeof(stats.z)))
    indices = eachindex(stats.rows)
    ss = if WD.within_compile()
        α = a isa Number || axes(a) == (indices,) ? a : a[indices]
        β = b isa Number || axes(b) == (indices,) ? b : b[indices]
        cols = columns(stats.rows)
        cells = broadcast(α, β, values(cols)...) do intercept, slope, fields...
            line_quadratic(intercept, slope, NamedTuple{keys(cols)}(fields), σ)
        end
        sum(cells)
    else
        total = zero(T)
        for i in indices
            total += line_quadratic(group_value(a, i), group_value(b, i), stats.rows[i], σ)
        end
        total
    end
    hasproperty(stats, :residual) && (ss = ((ss + stats.residual) / σ) / σ)
    return stats.n * logdensityof(WD.Normal(zero(T), σ), zero(T)) - convert(T, ss) / 2
end

function crossed_design(scope, expr, y)
    y isa Vector &&
    isexpr(expr, :call, 3) &&
    first(expr.args) === :.+ &&
    binding(scope, :+) === (+) || return nothing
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
    p > 0 && q > 0 || return nothing
    return (; a, b, g, h, p, q)
end

# Equal row and column totals are insufficient. Verify each cell before
# replacing a complete grid by its two margins.
function crossed_margins(design, y, origin)
    (; g, h, p, q) = design
    n = length(y)
    p <= div(n, q) && n % (p*q) == 0 || return nothing
    counts = zeros(Int, p, q)
    row, col = zeros(p), zeros(q)
    for i in eachindex(y)
        checkbounds(Bool, counts, g[i], h[i]) || return nothing
        counts[g[i], h[i]] += 1
        row[g[i]] += y[i] - origin
        col[h[i]] += y[i] - origin
    end
    replicas = div(n, p*q)
    all(==(replicas), counts) || return nothing
    return (; row, col, replicas)
end

# With equally many observations in every cell, centered row and column
# effects are orthogonal. Keep the error left after fitting both margins.
function crossed_moments(design, y)
    y isa Vector{Float64} && !isempty(y) || return nothing
    n, origin = length(y), first(y)
    margins = crossed_margins(design, y, origin)
    margins === nothing && return nothing
    (; g, h, p, q) = design
    (; row, col) = margins
    grand = sum(col) / n
    row ./= div(n, p)
    col .= col ./ div(n, q) .- grand
    residual = sqrt(sum(i -> abs2((y[i] - origin) - row[g[i]] - col[h[i]]), eachindex(y)))
    isfinite(residual) || return nothing
    return (; n, origin, row, col, residual)
end

function crossed_regression(scope, expr, y, σ)
    design = crossed_design(scope, expr, y)
    design === nothing && return nothing
    (; a, b, g, h, p, q) = design
    stats = crossed_moments(design, y)
    stats === nothing && return sparse_crossed(a, b, g, h, p, q, y, σ)
    value = :($crossed_score($a, $b, $(QuoteNode(stats)), $σ))
    guard = :($wide_slope($a) && $wide_slope($b))
    return (; value, guard)
end

# With unequal counts the two margins are no longer orthogonal. Keep
# only the occupied cells and pool the within-cell residuals.
function sparse_crossed(a, b, g, h, p, q, y, σ)
    y isa Vector{Float64} || return nothing
    groups = group_statistics(zip(g, h)) do rows
        centered_moments(view(y, rows))
    end
    groups === nothing && return nothing
    all(((i, j),) -> 1 <= i <= p && 1 <= j <= q, groups.labels) || return nothing
    (; n, origin, offset, ss) = columns(groups.stats)
    residual = sqrt(sum(ss))
    isfinite(residual) || return nothing
    cells = (;
        i=first.(groups.labels),
        j=last.(groups.labels),
        n,
        origin,
        offset,
        residual,
        total=length(y),
    )
    value = :($cell_score($a, $b, $(QuoteNode(cells)), $σ))
    guard = :($wide_slope($a) && $wide_slope($b))
    return (; value, guard)
end

function cell_score(a, b, s, σ)
    if WD.within_compile()
        ss = sum(s.n .* abs2.(((a[s.i] .+ b[s.j] .- s.origin) .- s.offset) ./ σ))
    else
        ss = sum(eachindex(s.n)) do k
            δ = (a[s.i[k]] + b[s.j[k]] - s.origin[k]) - s.offset[k]
            s.n[k] * abs2(δ/σ)
        end
    end
    return s.total * logdensityof(WD.Normal(0.0, σ), 0.0) - (ss + abs2(s.residual / σ)) / 2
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

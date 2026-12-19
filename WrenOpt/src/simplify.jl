# A pointwise transform with one fixed array input needs one evaluation per
# distinct value. Keep the original shape and order for all its consumers.
function map_input!(columns, scope, x)
    if isexpr(x, :call, 3)
        op, a, b = x.args
        if binding(scope, op) === (^)
            return parameter_shape(scope, a) == () && b isa Int
        end
        return op in (:.+, :.-, :.*, :./) &&
               map_input!(columns, scope, a) &&
               map_input!(columns, scope, b)
    end
    parameter_shape(scope, x) == () && return true
    x isa Symbol && fixed(scope, x) isa Union{Vector,Matrix} || return false
    push!(columns, x)
    return length(columns) == 1
end

function distinct_values(data)
    indices = Dict{eltype(data),Int}()
    values = eltype(data)[]
    restore = similar(data, Int)
    for i in eachindex(data)
        restore[i] = get!(indices, data[i]) do
            push!(values, data[i])
            length(values)
        end
        2 * length(values) > length(data) && return nothing
    end
    return values, restore
end

function repeated_map(scope, x; summed=false)
    f = binding(scope, first(x.args))
    f in (exp, expm1, tanh, sin, cos, WD.logistic) || return x
    input = only(x.args[2].args)
    columns = Set{Symbol}()
    map_input!(columns, scope, input) && !isempty(columns) || return x
    name = only(columns)
    data = fixed(scope, name)
    isempty(data) && return x
    table = distinct_values(data)
    table === nothing && return x
    values, restore = table
    reduced = replace_columns(syntax(input), Dict(name=>QuoteNode(values)))
    if summed
        counts = zeros(Int, length(values))
        for i in restore
            counts[i] += 1
        end
        return :($(sum)($f.($reduced) .* $(QuoteNode(counts))))
    end
    return :($f.($reduced)[$(QuoteNode(restore))])
end

# Reordering a sum can change a comparison or an integer conversion. Only
# simplify sums in arithmetic that feeds the log likelihood directly.
function simplify_penalty(scope, x)
    isexpr(x, :call) || return x
    f = binding(scope, first(x.args))
    f === sum && return reduce_residuals(scope, x)
    f in (+, -, *, /) || return x
    args = Any[x.args...]
    for i in 2:(f===(/) ? min(2, length(args)) : length(args))
        args[i] = simplify_penalty(scope, args[i])
    end
    all(i -> args[i] === x.args[i], eachindex(args)) && return x
    return WrenExpr(:call, args)
end

function reduce_residuals(scope, expr)
    if length(expr.args) == 3 && binding(scope, expr.args[2]) in (abs, abs2)
        f = binding(scope, expr.args[2])
        residual = last(expr.args)
    elseif length(expr.args) == 2
        square = last(expr.args)
        if isexpr(square, :call, 3) && first(square.args) === :.^ && last(square.args) === 2
            f = abs2
            residual = square.args[2]
        elseif isexpr(square, :., 2) &&
               isexpr(square.args[2], :tuple, 1) &&
               binding(scope, first(square.args)) in (abs, abs2)
            f = binding(scope, first(square.args))
            residual = only(square.args[2].args)
        elseif isexpr(square, :., 2) && isexpr(square.args[2], :tuple, 1)
            reduced = repeated_map(scope, square; summed=true)
            return reduced === square ? expr : reduced
        else
            return expr
        end
    else
        return expr
    end
    scale = 1
    if isexpr(residual, :call, 3) && first(residual.args) === :./
        _, residual, scale = residual.args
        parameter_shape(scope, scale) == () || return expr
    end
    isexpr(residual, :call, 3) && first(residual.args) === :.- || return expr
    _, a, b = residual.args
    name, μ = fixed(scope, a) isa DataArray ? (a, b) : (b, a)
    data = fixed(scope, name)
    data isa Array{<:Union{Float32,Float64}} && length(data) > 1 || return expr
    if f === abs2 && data isa Vector && isexpr(μ, :call)
        # A QR factor preserves the norm but loses the location of exact
        # zero residuals. Keep divisions by a possibly zero scale outside.
        scale === 1 || return expr
        plan = regression_terms(scope, μ, data, nothing)
        (plan === nothing || plan.guard !== true) && return expr
        return :($regression_residual($(plan.args...), 1))
    end
    parameter_shape(scope, μ) == () || return expr
    if f === abs
        # Preserve the order of subtraction at the kink of abs.
        data isa Array{Float64} && data === fixed(scope, a) && all(isfinite, data) ||
            return expr
        stats = absolute_summary(data)
        stats === nothing && return expr
        return :($absolute_sum($(QuoteNode(stats)), $μ, $scale))
    end
    stats = centered_moments(data)
    stats === nothing && return expr
    return :($residual_sum($(QuoteNode(stats)), $μ, $scale, $name))
end

@inline function residual_sum(s, μ::Number, scale::Number, data)
    T = promote_type(typeof(s.z), typeof(μ), typeof(scale))
    location = convert(promote_type(typeof(s.z), typeof(μ)), μ)
    δ = (location - s.origin) - s.offset
    return WD.select(
        iszero(scale),
        () -> sum(abs2, (data .- μ) ./ scale),
        () -> convert(T, s.n * abs2(δ / scale) + abs2(sqrt(s.ss) / scale)),
    )
end

# Only discard expressions that cannot change state or fail on the known shapes.
# In particular, keep indexing, domain checks and mismatched broadcasts.
function numeric_shape(scope, shapes, expr)
    expr isa DataNumber && return ()
    expr isa Symbol && return get(shapes, expr, nothing)
    if isexpr(expr, :., 2) && isexpr(expr.args[2], :tuple, 1)
        binding(scope, first(expr.args)) in (abs, abs2, exp, expm1, tanh, -) ||
            return nothing
        return numeric_shape(scope, shapes, only(expr.args[2].args))
    end
    isexpr(expr, :call) || return nothing
    op = first(expr.args)
    f = binding(scope, op)
    if length(expr.args) == 3 && (op in (:.+, :.-, :.*) || f in (+, -, *))
        a = numeric_shape(scope, shapes, expr.args[2])
        b = numeric_shape(scope, shapes, expr.args[3])
        (a === nothing || b === nothing) && return nothing
        if f === (*) && !isempty(a) && !isempty(b)
            length(a) == 2 && length(b) == 1 && a[2] == b[1] || return nothing
            return (a[1],)
        end
        a == b && return a
        f in (+, -) && return nothing
        return isempty(a) ? b : isempty(b) ? a : nothing
    end
    if length(expr.args) == 2 && f in (abs, abs2, exp, expm1, tanh, -)
        return numeric_shape(scope, shapes, last(expr.args)) == () ? () : nothing
    end
    if f === sum && length(expr.args) in (2, 3)
        shape = numeric_shape(scope, shapes, last(expr.args))
        return shape === nothing || isempty(shape) ? nothing : ()
    end
    return nothing
end

function drop_reads!(scope, expr)
    if expr isa Symbol
        scope.uses[expr] -= 1
    elseif expr isa Union{Expr,WrenExpr}
        foreach(arg -> drop_reads!(scope, arg), expr.args)
    end
end

# Single writes make a name stable for the rest of the model. Share only
# scalars: callers can observe the identity of two separately computed arrays.
function prune!(scope, stmts)
    any(s -> isexpr(s, :(=)), stmts) || return
    shapes = Dict{Symbol,Tuple}()
    for name in keys(scope.args)
        x = fixed(scope, name)
        dims = data_shape(x)
        dims === nothing || (shapes[name] = dims)
    end
    computed = Dict{Expr,Symbol}()
    candidates = Int[]
    for (i, stmt) in pairs(stmts)
        site = stmt isa IID ? stmt.tilde : stmt
        if site isa Sample && site.lhs isa Symbol
            dims = parameter_shape(scope, site.lhs)
            dims isa Tuple && all(d -> d isa Integer, dims) && (shapes[site.lhs] = dims)
        end
        isexpr(stmt, :(=), 2) || continue
        name, rhs = stmt.args
        scope.writes[name] == 1 && !haskey(scope.args, name) || continue
        dims = numeric_shape(scope, shapes, rhs)
        dims === nothing && continue
        shapes[name] = dims
        push!(candidates, i)
        if isempty(dims) && isexpr(rhs, :call) && !all(==('_'), String(name))
            source = get!(computed, syntax(rhs), name)
            source === name && continue
            drop_reads!(scope, rhs)
            scope.uses[source] += 1
            stmts[i] = WrenExpr(:(=), Any[name, source])
        end
    end
    # The final assignment can supply the implicit return value. Elsewhere,
    # the only remaining occurrence of an unused name is its own definition.
    final = findlast(s -> !(s isa LineNumberNode), stmts)
    for i in Iterators.reverse(candidates)
        name, rhs = stmts[i].args
        i != final && scope.uses[name] == 1 || continue
        drop_reads!(scope, rhs)
        stmts[i] = OtherStatement(nothing)
    end
end

# An opaque statement can contain a Wren submodel or a known operator.
# Rewrite the call in place. Never move work across the enclosing statement.
function trace_blocked!(stmts, scope, original, parts)
    operators = Base.get_extension(@__MODULE__, :WrenOptRecurrencesExt) !== nothing
    hmm = Base.get_extension(@__MODULE__, :WrenOptHiddenMarkovModelsExt)
    designs = any(x -> x isa Matrix{Float64}, values(scope.args))
    independent = parts.independent
    args = scope.args
    # A model can reuse one kernel in several covariance matrices.
    designs && (parts = (; parts..., kernels=IdDict{Any,Bool}()))
    for i in eachindex(original)
        parts.blocked[i] || continue
        stmt = stmts[i] = original[i]
        if parts.supplied
            reduced, args = supplied_child(scope, stmt, original, parts, args)
            if reduced !== stmt
                stmts[i] = native_rewrite(scope, stmt, reduced)
                continue
            end
        end
        if hmm !== nothing
            reduced = hmm.trace_hmm(scope, stmt, original, parts)
            if reduced !== stmt
                stmts[i] = native_rewrite(scope, stmt, reduced)
                continue
            end
        end
        if stmt isa Observe
            name = stmt.lhs
            name isa Symbol &&
            length(get(parts.users, name, ())) == 1 &&
            !haskey(scope.conditioned, name) &&
            !WrenCore.occurs_in_expr(syntax(stmt.rhs), name) || continue
            reduced = trace_density(scope, stmt, get(scope.args, name, nothing))
        else
            operators || designs || !isempty(scope.conditioned) || continue
            if independent === nothing
                independent = independent_data(scope.conditioned)
            end
            inputs = designs ? (; original, parts, i) : nothing
            inline = parts.single_call ? supplied_site(stmt) : nothing
            ctx = (; writes=parts.writes, independent, operators, inputs, inline, path=())
            reduced = trace_expr(scope, stmt, ctx)
        end
        stmts[i] = native_rewrite(scope, stmt, reduced)
    end
    return args
end

function native_rewrite(scope, stmt, reduced)
    stmt === reduced && return stmt
    return Rewrite(stmt, reduced, scope, :($(!)($(WD.within_compile)())))
end

# Conditioned arrays can alias each other across submodel boundaries.
function independent_data(conditioned, arrays=AbstractArray[])
    for x in values(conditioned)
        if x isa NamedTuple
            independent_data(x, arrays) || return false
        else
            plain_data(x) || return false
            x isa AbstractArray || continue
            any(a -> Base.mightalias(a, x), arrays) && return false
            push!(arrays, x)
        end
    end
    return true
end

# Extensions match the actual Julia callable. Unknown calls, including
# their argument order and side effects, stay in the model.
native_operation(f, scope, expr) = expr

# Delay extensions can supply a CDF and partial first moment together.
delay_moments(d) = nothing

function positional_call(x, n)
    return isexpr(x, :call, n+1) && all(Iterators.drop(x.args, 1)) do a
        !(a isa Union{Expr,WrenExpr} && a.head in (:parameters, :kw, :...))
    end
end

function trace_expr(scope, x, ctx)
    if x isa Sample
        name = x.lhs
        name isa Symbol && isexpr(x.rhs, :call) && simple_argument(x.rhs) || return x
        data = get(scope.conditioned, name, NamedTuple())
        if haskey(scope.conditioned, name)
            ctx.independent && get(ctx.writes, name, 0) == 1 && !haskey(scope.args, name) ||
                return x
            data isa NamedTuple || return trace_density(scope, x, data)
        end
        ctx.operators ||
            (isempty(ctx.path) && ctx.inputs !== nothing) ||
            !isempty(data) ||
            return x
        return trace_child(scope, x, data, ctx)
    end
    return map_calls(x) do call
        call isa Sample && return trace_expr(scope, call, ctx)
        if ctx.inputs !== nothing && isempty(ctx.path) && call.head === :call
            reduced = trace_covariance(scope, call, ctx.inputs)
            reduced === call || return reduced
        end
        if ctx.operators && call.head === :call
            return native_operation(binding(scope, first(call.args)), scope, call)
        end
        return call
    end
end

function map_calls(f, x)
    if x isa ReturnStatement || x isa AddLogLikelihood
        expr = map_calls(f, x.expr)
        expr === x.expr && return x
        return x isa ReturnStatement ? ReturnStatement(expr) :
               AddLogLikelihood(x.name, expr)
    elseif x isa Sample
        return f(x)
    elseif x isa WrenExpr && x.head in (:(=), :call, :., :tuple, :parameters, :kw)
        out = f(x)
        out === x || return out
        args = nothing
        for i in eachindex(x.args)
            x.head === :(=) && i == 1 && continue
            a = x.args[i]
            (a isa WrenExpr || a isa Sample) || continue
            b = map_calls(f, a)
            a === b && continue
            args === nothing && (args = Any[x.args...])
            args[i] = b
        end
        args === nothing || return WrenExpr(x.head, args)
    end
    return x
end

# Wren copies a matrix when constructing a submodel and can copy it again
# during differentiation. Share the read-only column plan instead.
struct ColumnPlan <: AbstractMatrix{Float64}
    rows::Int
    columns::Vector{Int}
end
Base.copy(c::ColumnPlan) = c
Base.size(c::ColumnPlan) = (c.rows, length(c.columns))
function Base.getindex(c::ColumnPlan, i::Int, j::Int)
    checkbounds(c, i, j)
    return Float64(i == c.columns[j])
end

# An identity link reshapes a view of the sampler vector for an @iid site.
# Other array types may have their own method for multiplication by Matrix.
const ParameterMatrix = Union{
    Matrix{Float64},
    Base.ReshapedArray{
        Float64,
        2,
        <:SubArray{Float64,1,Vector{Float64},Tuple{UnitRange{Int}}},
    },
}
column_product(f, a, c) = f(a, c)
column_product(f, a, c::ColumnPlan) = f(a, Matrix(c))
function column_product(
    ::typeof(*),
    a::Union{ParameterMatrix,Adjoint{Float64,Vector{Float64}}},
    c::ColumnPlan,
)
    size(a, 2) == c.rows && all(selectable, a) || return a * Matrix(c)
    if a isa ParameterMatrix
        # A two-dimensional comprehension makes Enzyme save iterator state.
        out = Matrix{Float64}(undef, size(a, 1), size(c, 2))
        for t in eachindex(c.columns)
            j = c.columns[t]
            for i in axes(a, 1)
                out[i, t] = iszero(j) ? 0.0 : a[i, j]
            end
        end
        return out
    end
    return adjoint([iszero(j) ? 0.0 : parent(a)[j] for j in c.columns])
end

# A matrix passed to a submodel may occur in other expressions, such as
# size(X,2). Accept shape reads, but no aliases or other consumers.
function design_reads(scope, x, name)
    x === name && return false
    x isa Expr || return true
    if isexpr(x, :call, 3)
        f, a, b = x.args
        a === name && b isa Int && binding(scope, f) === size && return true
    elseif isexpr(x, :call, 4) && first(x.args) === column_product && last(x.args) === name
        return design_reads(scope, x.args[3], name)
    end
    return all(a -> design_reads(scope, a, name), x.args)
end

function child_selections!(reduced, scope, site, ctx, child, f)
    ctx.inputs !== nothing && isempty(ctx.path) || return site
    (; original, parts, i) = ctx.inputs
    callee = first(site.rhs.args)
    callee isa Symbol && !haskey(parts.writes, callee) || return site
    haskey(parts.writes, :size) && return site
    args = nothing
    for (j, name) in enumerate(keys(child.args))
        arg = site.rhs.args[j+1]
        arg isa Symbol && !haskey(parts.writes, arg) && !haskey(scope.conditioned, arg) ||
            continue
        matrix = fixed(scope, arg)
        matrix isa Matrix{Float64} && 4 <= size(matrix, 1) <= size(matrix, 2) || continue
        haskey(child.conditioned, name) && continue
        symbol_count(syntax(original[i]), arg) == 1 || continue
        all(
            j -> j == i || design_reads(scope, syntax(original[j]), arg),
            get(parts.users, arg, ()),
        ) || continue
        # The child may read the matrix once in a product. Check every
        # other read after marking this use. A second product could see
        # mutations made by a custom multiplication method.
        found = Ref(false)
        candidate = map(reduced) do s
            map_calls(s) do x
                if !found[] &&
                   positional_call(x, 2) &&
                   last(x.args) === name &&
                   binding(child, first(x.args)) === (*)
                    found[] = true
                    return WrenExpr(:call, Any[column_product, x.args...])
                end
                return x
            end
        end
        found[] && all(s -> design_reads(child, syntax(s), name), candidate) || continue
        columns = selection_columns(matrix, false; allow_empty=true)
        columns === nothing && continue
        args === nothing && (args = syntax(site.rhs).args)
        args[j+1] = QuoteNode(ColumnPlan(size(matrix, 1), columns))
        copyto!(reduced, candidate)
    end
    args === nothing && return site
    return WrenCore._with_rhs(
        site,
        Expr(:if, :($callee === $f), Expr(:call, args...), syntax(site.rhs)),
    )
end

symbol_count(x, name) = Int(x === name)
symbol_count(x::Expr, name) = sum(a -> symbol_count(a, name), x.args; init=0)

# Read a single ordinary method without running its body or a generator.
# A model call and a density method can both depend on dynamic dispatch.
function single_body(f, types)
    ms = methods(f, types)
    length(ms) == 1 || return nothing
    m = first(ms)
    (m.isva || isdefined(m, :generator)) && return nothing
    Tuple{typeof(f),types.parameters...} <: m.sig || return nothing
    bodies = Base.code_lowered(f, types; generated=false)
    return length(bodies) == 1 ? only(bodies).code : nothing
end

# Compare a helper with the lowering of the same expression on this Julia
# version. Resolve globals by identity, never by spelling or by running it.
squared_exponential(d, s, l) = s^2 .* exp.(-0.5 .* d ./ l^2)
function same_kernel(scope, x, y)
    if y isa Function
        return binding(scope, x) === y
    elseif x isa GlobalRef && y isa GlobalRef
        f = binding(scope, x)
        return f !== nothing && f === binding(scope, y)
    elseif x isa Expr && y isa Expr
        return x.head === y.head && same_kernel(scope, x.args, y.args)
    elseif x isa Vector && y isa Vector
        return length(x) == length(y) &&
               all(i -> same_kernel(scope, x[i], y[i]), eachindex(x))
    end
    return x === y
end

function kernel_helper(scope, helper)
    types = Tuple{Any,Any,Any}
    body = single_body(helper, types)
    return body !== nothing &&
           same_kernel(scope, body, single_body(squared_exponential, types))
end

function kernel_binding(scope, parts, name)
    haskey(parts.writes, name) && return nothing
    any(i -> parts.unparsed[i], get(parts.users, name, ())) && return nothing
    return binding(scope, name)
end

kernel_binding(scope, ::Nothing, name) = binding(scope, name)

function kernel_args(scope, x, parts=nothing)
    if positional_call(x, 3)
        f, d, s, l = x.args
        d isa Symbol && get(scope.args, d, nothing) isa Matrix{Float64} || return nothing
        f isa Symbol || return nothing
        helper = kernel_binding(scope, parts, f)
        helper isa Function &&
        Base.issingletontype(typeof(helper)) &&
        !known_function(helper) || return nothing
        if parts===nothing
            kernel_helper(scope, helper) || return nothing
        else
            matched = get!(parts.kernels, helper) do
                kernel_helper(scope, helper)
            end
            matched || return nothing
        end
    elseif isexpr(x, :call, 3) && first(x.args) === :.*
        _, scale, term = x.args
        unary_broadcast(term) && binding(scope, first(term.args)) === exp || return nothing
        arg = only(term.args[2].args)
        isexpr(arg, :call, 3) && first(arg.args) === :./ || return nothing
        _, input, width = arg.args
        isexpr(input, :call, 3) && first(input.args) === :.* && input.args[2] === -0.5 ||
            return nothing
        all(t -> calls(scope, t, ^, 2) && last(t.args) === 2, (scale, width)) ||
            return nothing
        all(f -> kernel_binding(scope, parts, nameof(f)) === f, (exp, ^, *, /)) ||
            return nothing
        d, s, l = last(input.args), scale.args[2], width.args[2]
    else
        return nothing
    end
    d isa Symbol && s isa Symbol && l isa Symbol && d !== s && d !== l || return nothing
    return (; d, s, l)
end

# Only shape reads and the same pure kernels may share the distance matrix.
function kernel_reads(scope, x, name, parts)
    x === name && return false
    x isa Expr || return true
    if calls(scope, x, size, 2) &&
       x.args[2] === name &&
       last(x.args) isa Int &&
       kernel_binding(scope, parts, :size) === size
        return true
    end
    args = kernel_args(scope, x, parts)
    args !== nothing && args.d === name && return true
    return all(a -> kernel_reads(scope, a, name, parts), x.args)
end

function trace_covariance(scope, x, inputs)
    (; original, parts) = inputs
    pair =
        isexpr(x, :call, 3) &&
        first(x.args) === :.+ &&
        kernel_binding(scope, parts, :+) === (+)
    terms = pair ? (x.args[2], x.args[3]) : (x,)
    kernels = map(t -> kernel_args(scope, t, parts), terms)
    any(isnothing, kernels) && return x
    name = first(kernels).d
    all(k -> k.d === name, kernels) &&
    !haskey(parts.writes, name) &&
    !haskey(scope.conditioned, name) &&
    !haskey(parts.writes, :size) || return x
    d = fixed(scope, name)
    d isa Matrix{Float64} && !isempty(d) || return x
    all(
        j -> !parts.unparsed[j] && kernel_reads(scope, syntax(original[j]), name, parts),
        parts.users[name],
    ) || return x
    table = kernel_table(d)
    table === nothing && return x
    params = Any[v for k in kernels for v in (k.s, k.l)]
    guard = :($(Expr(:tuple, params...)) isa $(Tuple{Vararg{Float64}}))
    return WrenExpr(
        :if,
        Any[guard, :($kernel_matrix($(QuoteNode(table)), $(params...))), syntax(x)],
    )
end

function kernel_table(d)
    n=size(d, 1)
    same_lag(i, j) = isequal(d[i, j], d[1+abs(i-j), 1])
    if n==size(d, 2) && n>1 && all(j->all(i->same_lag(i, j), 1:n), 1:n)
        return d[:, 1]
    end
    table=distinct_values(d)
    table===nothing && return nothing
    # Keep the active lookup immutable. Gathering a temporary Vector
    # through a Cholesky solve can crash reverse-mode sampling.
    values, restore=table
    length(values)<=256 || return nothing
    nblocks=nextpow(2, cld(length(values), 16))
    blocks=ntuple(nblocks) do j
        ntuple(i->values[min(16*(j-1)+i, end)], 16)
    end
    return blocks, restore
end

@inline kernel_entry(x, s, l) = squared_exponential(x, s, l)
@inline kernel_entry(x, s, l, a, b) =
    squared_exponential(x, s, l)+squared_exponential(x, a, b)

@noinline kernel_values(row, params) = map(x->kernel_entry(x, params...), row)
function kernel_matrix(table, params::Vararg{Float64,N}) where {N}
    blocks, restore=table
    values=map(row->kernel_values(row, params), blocks)
    return map(restore) do i
        a, b=divrem(i-1, 16)
        values[a+1][b+1]
    end
end

# On a regular grid one lag supplies two diagonals. Write the scalar
# directly into the result, without an active vector of kernel values.
function kernel_matrix(lags::Vector, params::Vararg{Float64,N}) where {N}
    n=length(lags)
    K=Matrix{Float64}(undef, n, n)
    x=kernel_entry(lags[1], params...)
    for i in 1:n
        K[i, i]=x
    end
    for k in 1:(n-1)
        x=kernel_entry(lags[k+1], params...)
        for i in 1:(n-k)
            K[i, i+k]=x
            K[i+k, i]=x
        end
    end
    return K
end

# @wren embeds its statements and evaluator in the constructor. The actual
# constructor still runs. Replace the evaluator only for this definition,
# including when a local binding or a more specific method wins dispatch.
struct ChildEvaluator{F,G}
    evaluate::G
end

with_evaluator(m, plan) = m
function with_evaluator(m::Model{A,C,F}, plan::ChildEvaluator{F}) where {A,C,F}
    # Pass summaries straight to the child evaluator. Recursing through
    # PreparedEvaluator here can make Julia lose the type of the score.
    prepared = plan.evaluate
    inputs = merge(m.args, NamedTuple{(SUMMARY_ARG,)}((prepared.data,)))
    return Model(
        m.name,
        inputs,
        m.stmts,
        m.mod;
        conditioned=m.conditioned,
        enzyme_copy_argnames=m.enzyme_copy_argnames,
        _unsafe_reuse_evaluation_fn=prepared.evaluate,
        _unsafe_skip_dealias=true,
    )
end

function supplied_site(stmt)
    stmt isa ReturnStatement && (stmt = stmt.expr)
    isexpr(stmt, :(=), 2) && (stmt = last(stmt.args))
    return stmt isa Sample && stmt.lhs isa Symbol ? stmt : nothing
end

# Each use of a model argument has its own observation namespace. Attach
# the plan at the site, leaving the live child's copy settings and prefix intact.
function supplied_child(scope, stmt, original, parts, args)
    site = supplied_site(stmt)
    site === nothing && return stmt, args
    key = site.rhs
    key isa Symbol && get(args, key, nothing) isa Model || return stmt, args
    haskey(parts.writes, key) && return stmt, args
    haskey(scope.conditioned, key) && return stmt, args
    all(parts.users[key]) do i
        other = supplied_site(original[i])
        other !== nothing && other.rhs === key
    end || return stmt, args
    data = get(scope.conditioned, site.lhs, NamedTuple())
    data isa NamedTuple || return stmt, args
    # Keep the child's own observations under an override. The parent
    # already owns its part of the merged observations.
    model = args[key]
    fresh = model === scope.args[key]
    conditioned = fresh ? deepcopy(model.conditioned) : model.conditioned
    source = original_statements(model)
    observed = merge(conditioned, data)
    child = analyze(model.mod, model.args, observed, source; owned=true)
    child === nothing && return stmt, args
    result = reduce_child(site, child, source, typeof(model.evaluation_fn))
    result === site && return stmt, args
    # WrenCore shares Model arguments. Copy their inputs only when a rule
    # applies, sharing the same snapshot between uses of the same model.
    if fresh
        evaluator = model.evaluation_fn
        snapshot = rebuild(model, (; conditioned), WrenCore._model_stmts(model); evaluator)
        args = Base.setindex(args, snapshot, key)
    end
    return map_calls(x -> x === site ? result : x, stmt), args
end

# These plans run only when scoring the parent. Keep the original coordinates
# for vectorization, and keep normalizers even in an aggressive parent.
function reduce_child(site, child, source, F)
    reduced = rewrite(child, source; threaded=false)
    for (i, s) in pairs(reduced)
        s === source[i] || s isa Rewrite || (reduced[i] = Rewrite(source[i], s, child))
    end
    return child_evaluator(site, child, source, reduced, F)
end

# Forward fixed scalar settings (e.g. the size of an iid site). A sampled
# argument stays a runtime input, even if it is the child's only parameter.
function child_inputs(scope, site, names, writes)
    length(site.rhs.args) == length(names)+1 || return nothing
    inputs = Any[]
    for arg in Iterators.drop(site.rhs.args, 1)
        if arg isa Symbol && haskey(writes, arg)
            haskey(scope.samples, arg) && parameter_shape(scope, arg) == () ||
                return nothing
            push!(inputs, nothing)
        else
            value = fixed(scope, arg)
            value isa DataNumber || return nothing
            push!(inputs, value)
        end
    end
    return NamedTuple{names}(Tuple(inputs))
end

function trace_child(scope, site, data, ctx)
    # A blocked assignment can shadow the module in a qualified call.
    f = binding(scope, first(site.rhs.args), ctx.writes)
    f isa Function && Base.issingletontype(typeof(f)) && !known_function(f) || return site
    any(g -> g === f, ctx.path) && return site
    n = length(site.rhs.args) - 1
    code = single_body(f, NTuple{n,Any})
    code === nothing && return site
    isempty(code) && return site
    # A default positional argument lowers to a call of the same function
    # with more arguments. Inspect the target without evaluating the default.
    if length(code) > 1 && isexpr(code[end-1], :call)
        call = code[end-1]
        if first(call.args) === Core.SlotNumber(1) && length(call.args) > n+1
            n = length(call.args)-1
            code = single_body(f, NTuple{n,Any})
            (code === nothing || isempty(code)) && return site
        end
    end
    names = first(code)
    names isa NTuple{n,Symbol} && allunique(names) || return site
    constructors = filter(
        s -> isexpr(s, :call, 7) && s.args[6] isa WrenStmts && s.args[7] isa Module,
        code,
    )
    evaluators =
        filter(s -> isexpr(s, :call, 3) && s.args[2] isa WrenCore.EvaluationFn, code)
    length(constructors) == length(evaluators) == 1 || return site
    stmts, mod = only(constructors).args[6:7]
    original = stmts.stmts
    F = typeof(only(evaluators).args[2])
    if isempty(ctx.path) &&
       ctx.inline === site &&
       !isempty(data) &&
       all(plain_data, values(data))
        inputs = child_inputs(scope, site, names, ctx.writes)
        if inputs !== nothing
            child = analyze(mod, inputs, data, original; partial=true, owned=true)
            child === nothing || return reduce_child(site, child, original, F)
        end
    end
    args = NamedTuple{names}(ntuple(_ -> nothing, n))
    child = Scope(; mod, args, conditioned=data, aggressive=scope.aggressive)
    scanned = all(s -> scan_statement!(child, s), original)
    # Building a new evaluator would expand an unknown macro a second time.
    scanned || !any(s -> hidden_bindings(syntax(s)), original) || return site
    reduced = copy(original)
    if length(site.rhs.args) == n+1
        site = child_selections!(reduced, scope, site, ctx, child, f)
    end
    next = (;
        writes=child.writes,
        independent=scanned,
        operators=ctx.operators,
        inputs=nothing,
        path=(ctx.path..., f),
    )
    for (i, s) in pairs(reduced)
        expr = trace_expr(child, s, next)
        reduced[i] = native_rewrite(child, s, expr)
    end
    return child_evaluator(site, child, original, reduced, F)
end

function child_evaluator(site, child, original, reduced, F)
    all(i -> original[i] === reduced[i], eachindex(original)) && return site
    evaluate = prepare_evaluator(child, original, reduced, child)
    plan = ChildEvaluator{F,typeof(evaluate)}(evaluate)
    rhs = :($with_evaluator($(syntax(site.rhs)), $(QuoteNode(plan))))
    return WrenCore._with_rhs(site, rhs)
end

# A field can hold a scalar or one value per observation. Hoist scalar
# broadcasts out of the row loop. A different shape or element type keeps
# the original density, including for AD types with their own dispatch.
density_input(x, y) = x isa Float64 || (x isa Array{Float64} && size(x) == size(y))
density_term(f, xs::Number...) = f(xs...)
density_term(f, xs...) = Base.broadcasted(f, xs...)

const DENSITY_ARG = gensym(:density)
const DENSITY_OPS =
    Base.IdSet{Any}((+, -, *, /, abs, abs2, exp, log, log1p, sqrt, WD.loggamma))

function trace_broadcast(op, args)
    op in DENSITY_OPS || return nothing
    valid =
        op === (-) ? length(args) in (1, 2) :
        op === (+) || op === (*) ? length(args) >= 2 :
        op === (/) ? length(args) == 2 : length(args) == 1
    valid || return nothing
    all(
        a ->
            a isa Union{Int,Float64,Expr} ||
            (a isa QuoteNode && a.value isa Array{Float64}),
        args,
    ) || return nothing
    if all(a -> a isa Union{Int,Float64,QuoteNode}, args) && any(a -> a isa QuoteNode, args)
        vals = map(a -> a isa QuoteNode ? a.value : a, args)
        if length(args) == 1
            all(x -> valid_input(op, x) && (op !== WD.loggamma || x > 0), only(vals)) ||
                return nothing
        end
        return QuoteNode(broadcast(op, vals...))
    end
    return Expr(:call, density_term, op, args...)
end

# Follow field bindings and a fused broadcast ending in a sum. A scalar
# test may select two independent returns. Keep that test in the generated
# code. Never use a sample point to decide which branch is reachable.
function density_rows(scope, D, y)
    code = single_body(logdensityof, Tuple{D,typeof(y)})
    code === nothing && return nothing
    length(code) <= 128 || return nothing
    fields = methods(getproperty, Tuple{D,Symbol})
    length(fields) == 1 && first(fields).module === Base || return nothing
    values =
        Dict{Any,Any}(Core.SlotNumber(2)=>DENSITY_ARG, Core.SlotNumber(3)=>QuoteNode(y))
    return trace_return(scope, D, code, values, 1, length(code))
end

function trace_return(scope, D, code, values, lo, hi)
    lo <= hi || return nothing
    # Julia can leave an unreachable jump after an early return.
    code[hi] isa Core.GotoNode && (hi -= 1)
    lo <= hi && code[hi] isa Core.ReturnNode && isdefined(code[hi], :val) || return nothing
    function resolve(x)
        if x isa GlobalRef
            f = binding(scope, x)
            return f isa Function || f === Inf ? f : nothing
        end
        return x isa Union{Int,Float64,QuoteNode} ? x : get(values, x, nothing)
    end
    for i in lo:(hi-1)
        stmt = code[i]
        if stmt isa Core.GotoIfNot
            condition = resolve(stmt.cond)
            isexpr(condition, :call, 3) &&
            any(op -> first(condition.args) === op, (<, <=, >, >=, ==, !=)) ||
                return nothing
            i < stmt.dest <= hi || return nothing
            yes = trace_return(scope, D, code, copy(values), i+1, stmt.dest-1)
            yes === nothing && return nothing
            no = trace_return(scope, D, code, values, stmt.dest, hi)
            no === nothing && return nothing
            return Expr(:if, condition, yes, no)
        end
        assignment = isexpr(stmt, :(=), 2)
        assignment && !(first(stmt.args) isa Core.SlotNumber) && return nothing
        x = assignment ? last(stmt.args) : stmt
        v = if isexpr(x, :call)
            f = resolve(first(x.args))
            args = map(resolve, x.args[2:end])
            if f === getproperty && length(args) == 2 && first(args) === DENSITY_ARG
                field = last(args)
                field isa QuoteNode && field.value isa Symbol && hasfield(D, field.value) || return nothing
                :($getfield($DENSITY_ARG, $field))
            elseif f === Base.broadcasted && length(args) >= 2
                trace_broadcast(first(args), args[2:end])
            elseif f === Base.materialize && length(args) == 1 && i == hi-2
                only(args)
            elseif f === sum && length(args) == 1 && i == hi-1
                last(x.args) === Core.SSAValue(i-1) || return nothing
                rows = only(args)
                isexpr(rows, :call) && first(rows.args) === density_term ||
                    return nothing
                :($density_sum($rows))
            elseif f === (-) && length(args) == 1 && only(args) === Inf
                -Inf
            elseif length(args) == 2 && any(op -> f === op, (<, <=, >, >=, ==, !=))
                all(
                    a ->
                        a isa Union{Int,Float64} ||
                        (isexpr(a, :call) && first(a.args) === getfield),
                    args,
                ) || return nothing
                Expr(:call, f, args...)
            end
        else
            resolve(x)
        end
        v === nothing && return nothing
        values[Core.SSAValue(i)] = v
        assignment && (values[first(stmt.args)] = v)
    end
    value = resolve(code[hi].val)
    value isa Float64 && return value
    return isexpr(value, :call) && first(value.args) === density_sum ? value : nothing
end

# Both arms return a score of the same type even when their broadcasts
# have different shapes. Wren still handles the observed value and site.
struct DensitySum
    value::Float64
end
WrenCore.logdensityof(d::DensitySum, y) = d.value

function density_sum(rows)
    rows isa Number && return sum(rows)
    total = 0.0
    for i in CartesianIndices(axes(rows))
        total += rows[i]
    end
    return total
end

# Substituting a distribution must preserve custom observation and submodel dispatch.
function standard_observation(site, D, Y::Type)
    acc = Union{WrenCore.AccumulatorTuple,StandardAccumulator}
    template = site.lhs isa Symbol ? Y : Any
    types = Tuple{acc,Y,Any,D,template,Val{site.name}}
    all(m -> m.module === WrenCore, methods(WrenCore.accumulate_observe!!, types)) ||
        return false
    return !(site isa Sample) ||
           all(m -> m.module === WrenCore, methods(WrenCore.is_submodel, Tuple{Type{<:D}}))
end

function trace_density(scope, site, y)
    y isa Array{Float64} && length(y) > 1 || return site
    isexpr(site.rhs, :call) && simple_argument(site.rhs) || return site
    D = binding(scope, first(site.rhs.args))
    D isa Type &&
    Base.unwrap_unionall(D) isa DataType &&
    isstructtype(D) &&
    !known_function(D) &&
    parentmodule(D) === scope.mod || return site
    value = density_rows(scope, D, y)
    value isa Expr || return site
    standard_observation(site, D, typeof(y)) || return site
    valid = :($DENSITY_ARG isa $D)
    for field in fieldnames(D)
        valid = :(
            $valid &&
            $isdefined($DENSITY_ARG, $(QuoteNode(field))) &&
            $density_input($getfield($DENSITY_ARG, $(QuoteNode(field))), $(QuoteNode(y)))
        )
    end
    rhs = :(
        let $DENSITY_ARG = $(syntax(site.rhs))
            if $valid
                $DensitySum($value)
            else
                $DENSITY_ARG
            end
        end
    )
    return WrenCore._with_rhs(site, rhs)
end

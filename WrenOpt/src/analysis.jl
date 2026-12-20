const DataNumber = Union{Bool,Base.BitInteger,Float32,Float64}
const DataArray = Union{Array{<:DataNumber},BitArray}

# Count local writes before resolving any global names. In Julia a later binding
# can shadow a constructor even at an earlier use.
struct Scope
    mod::Module
    args::NamedTuple
    conditioned::NamedTuple
    writes::Dict{Symbol,Int}
    uses::Dict{Symbol,Int}
    samples::Dict{Symbol,Any}
    calls::Vector{Any}
    # Only observations can benefit from evaluating a conversion at setup.
    observed::Dict{Symbol,Union{Nothing,DataArray}}
end

plain_data(x) = x isa DataNumber || (x isa DataArray && isconcretetype(eltype(x)))

function analyze(mod, args, conditioned, stmts)
    all(plain_data, values(args)) && all(plain_data, values(conditioned)) || return nothing
    scope = Scope(mod, args, deepcopy(conditioned), Dict(), Dict(), Dict(), Any[], Dict())
    all(stmt -> scan_statement!(scope, stmt), stmts) || return nothing
    for call in scope.calls
        if isexpr(call, :(=), 2)
            prepare_observations!(scope, call) && continue
            call = first(last(call.args).args)
        end
        known_function(binding(scope, call)) || return nothing
    end
    return scope
end

# Delay checking the callback in y = f.(x) until we know all writes and
# observations. Only a top-level definition before the first read qualifies.
function scan_statement!(scope, stmt)
    if isexpr(stmt, :(=), 2) && unary_broadcast(last(stmt.args))
        name, expr = stmt.args
        if !haskey(scope.uses, name)
            push!(scope.calls, stmt)
            return write!(scope, name) &&
                   scan!(scope, name) &&
                   all(a -> scan!(scope, a), expr.args)
        end
    end
    return scan!(scope, stmt)
end

function binding(scope, x)
    if x isa Symbol
        (haskey(scope.args, x) || haskey(scope.writes, x)) && return nothing
        mod, name = scope.mod, x
    elseif x isa GlobalRef
        mod, name = x.mod, x.name
    elseif isexpr(x, :., 2) && last(x.args) isa QuoteNode
        mod, name = binding(scope, first(x.args)), last(x.args).value
        mod isa Module && name isa Symbol || return nothing
    else
        return nothing
    end
    return isdefined(mod, name) && isconst(mod, name) ? getfield(mod, name) : nothing
end

function known_function(f)
    f isa Type && f <: WD.WrenDist && parentmodule(f) === WD && return true
    f isa Function &&
        parentmodule(f) === parentmodule(WD.log1pexp) &&
        nameof(f) in (:logit, :logaddexp, :log1pexp) &&
        return true
    return any(
        g -> f === g,
        (
            WrenCore.iid,
            WrenCore.independent,
            Symmetric,
            cholesky,
            issuccess,
            +,
            -,
            *,
            /,
            ^,
            (:),
            eachindex,
            length,
            size,
            axes,
            firstindex,
            lastindex,
            sum,
            prod,
            minimum,
            maximum,
            abs,
            abs2,
            sqrt,
            exp,
            expm1,
            log,
            log1p,
            inv,
            sin,
            cos,
            tanh,
            min,
            max,
            zero,
            one,
            ones,
            zeros,
            fill,
            Float32,
            Float64,
            Int,
            WD.logistic,
        ),
    )
end

isexpr(x, head) = x isa Union{Expr,WrenExpr} && x.head === head
isexpr(x, head, n) = isexpr(x, head) && length(x.args) == n
unary_broadcast(x) = isexpr(x, :., 2) && isexpr(x.args[2], :tuple, 1)
syntax(x) = WrenCore.Expressions._wren_expr_to_display_expr(x)

function write!(scope, name)
    name isa Symbol || return false
    scope.writes[name] = get(scope.writes, name, 0) + 1
    return true
end
scan!(scope, x) = x isa Union{Number,LineNumberNode,Nothing,QuoteNode,GlobalRef}
function scan!(scope, x::Symbol)
    scope.uses[x] = get(scope.uses, x, 0) + 1
    return true
end
function scan!(scope, x::Sample)
    name = x.lhs_top_level_symbol
    if x.lhs isa Expr
        # Latent element assignments can mutate an alias of any input array.
        haskey(scope.conditioned, name) && haskey(scope.args, name) || return false
    end
    scope.samples[name] = x
    return write!(scope, name) && scan!(scope, x.lhs) && scan!(scope, x.rhs)
end
function scan!(scope, x::Observe)
    name = isexpr(x.lhs, :ref) ? first(x.lhs.args) : x.lhs
    name isa Symbol && (scope.observed[name] = nothing)
    return scan!(scope, x.lhs) && scan!(scope, x.rhs)
end
function scan!(scope, x::IID)
    scan!(scope, x.tilde) && scan!(scope, x.size) || return false
    if x.tilde isa Sample
        scope.samples[x.tilde.lhs_top_level_symbol] = x
    end
    return true
end
function scan!(scope, x::Batch)
    write!(scope, x.loop_idx) && scan!(scope, x.loop_iters) && scan!(scope, x.body) ||
        return false
    # A whole-symbol sample binds the entire batch, even for a scalar measure.
    isexpr(x.body, :block) || return false
    for stmt in x.body.args
        stmt isa Sample && stmt.lhs isa Symbol && delete!(scope.samples, stmt.lhs)
    end
    return true
end
scan!(scope, x::TrackedQuantity) = write!(scope, x.name) && scan!(scope, x.expr)
scan!(scope, x::Union{AddLogLikelihood,ReturnStatement,OtherStatement}) =
    scan!(scope, x.expr)
function scan!(scope, x::Union{Expr,WrenExpr})
    if x.head === :(=)
        write!(scope, first(x.args)) || return false
    elseif x.head === :call
        f = first(x.args)
        # Check the callback again after all local bindings are known.
        if length(x.args) > 2 && binding(scope, f) in (sum, prod, minimum, maximum)
            length(x.args) == 3 &&
            binding(scope, f) === sum &&
            binding(scope, x.args[2]) in (abs, abs2) || return false
            push!(scope.calls, x.args[2])
        end
        if f isa Symbol && f in (:.+, :.-, :.*, :./, :.^)
            f = Symbol(chop(String(f); head=1, tail=0))
        end
        push!(scope.calls, f)
    elseif x.head === :. && isexpr(last(x.args), :tuple)
        push!(scope.calls, first(x.args))
    elseif x.head === :parameters
        return all(a -> isexpr(a, :kw, 2) && last(a.args) isa Bool, x.args)
    elseif x.head === :if
        # Inspect the uses in each branch. Do not infer definitions across a join.
        simple_argument(first(x.args)) || return false
        for branch in x.args[2:end]
            isexpr(branch, :block) && all(
                stmt -> stmt isa Union{Observe,AddLogLikelihood,LineNumberNode},
                branch.args,
            ) || return false
        end
    elseif !(x.head in (:block, :for, :ref, :tuple, :.))
        # In particular, never expand user macros again or assume writes through
        # an alias are harmless.
        return false
    end
    return all(arg -> scan!(scope, arg), x.args)
end

# Hoisting a distribution out of a loop must never hoist a nested sample,
# assignment, or control flow out with it.
simple_argument(x) = x isa Union{Symbol,DataNumber,QuoteNode,GlobalRef}
function simple_argument(x::Union{Expr,WrenExpr})
    return x.head in (:call, :ref, :tuple, :.) && all(simple_argument, x.args)
end

function fixed(scope, name)
    name isa DataNumber && return name
    name isa Symbol && haskey(scope.args, name) || return nothing
    if haskey(scope.writes, name)
        # A conditioned argument replaces the template before the body runs.
        haskey(scope.conditioned, name) &&
        haskey(scope.samples, name) &&
        scope.writes[name] == 1 || return nothing
    end
    return get(scope.conditioned, name, scope.args[name])
end

# Only the scalar call on this element type is known to be safe. Other calls
# to the same function must still pass the ordinary checks.
function prepare_observations!(scope, stmt)
    name, expr = stmt.args
    haskey(scope.observed, name) && !haskey(scope.args, name) && scope.writes[name] == 1 ||
        return false
    f = binding(scope, first(expr.args))
    f isa Function && Base.issingletontype(typeof(f)) || return false
    x = fixed(scope, only(expr.args[2].args))
    x isa DataArray && length(x) > 1 || return false
    Core.Compiler.is_foldable_nothrow(Base.infer_effects(f, (eltype(x),))) || return false
    T = Base.promote_op(f, eltype(x))
    isconcretetype(T) && T <: DataNumber && ordinary_broadcast(f, x, T) || return false
    scope.observed[name] = f.(x)
    return true
end

# A custom broadcast can change both the values and the effects of a pure
# scalar function. Check dispatch without executing the user's array code.
function ordinary_broadcast(f::F, x::X, ::Type{T}) where {F,X,T}
    style = Base.BroadcastStyle(X)
    raw = Base.Broadcast.Broadcasted(style, f, (x,))
    full = Base.Broadcast.Broadcasted(style, f, (x,), axes(x))
    plain = Base.Broadcast.Broadcasted(nothing, f, (x,), axes(x))
    R, B = typeof(raw), typeof(full)
    dest = T === Bool ? BitArray{ndims(x)} : Array{T,ndims(x)}
    standard(op, types) = which(op, types).module === Base.Broadcast
    return standard(Base.broadcasted, (F, X)) &&
           standard(Base.broadcasted, (typeof(style), F, X)) &&
           standard(Base.materialize, (R,)) &&
           standard(Base.Broadcast.instantiate, (R,)) &&
           standard(copy, (B,)) &&
           standard(similar, Tuple{B,Type{T}}) &&
           standard(similar, Tuple{B,Type{T},typeof(axes(x))}) &&
           standard(copyto!, (dest, B)) &&
           standard(copyto!, (dest, typeof(plain)))
end

function observation_data(scope, name)
    y = get(scope.observed, name, nothing)
    return y === nothing ? fixed(scope, name) : y
end

function observations(scope, site, name)
    name isa Symbol || return nothing
    if site isa Sample
        get(scope.writes, name, 0) == 1 || return nothing
        return get(scope.conditioned, name, nothing)
    end
    return observation_data(scope, name)
end

function dimensions(scope, x)
    k = fixed(scope, x)
    k isa Integer && return k
    isexpr(x, :tuple) && return Tuple(fixed(scope, a) for a in x.args)
    isexpr(x, :call) && length(x.args) >= 2 || return nothing
    f = binding(scope, first(x.args))
    data = observation_data(scope, x.args[2])
    data isa DataArray || return nothing
    if f === length && length(x.args) == 2
        return length(data)
    elseif f === size
        length(x.args) == 2 && return size(data)
        dim = fixed(scope, x.args[3])
        length(x.args) == 3 && dim isa Int && dim > 0 && return size(data, dim)
    end
    return nothing
end

function full_range(scope, iters, y)
    isexpr(iters, :call) || return false
    f = binding(scope, first(iters.args))
    if f === eachindex && length(iters.args) == 2
        data = observation_data(scope, iters.args[2])
        return data isa DataArray && length(data) == length(y)
    elseif f === (:) && length(iters.args) == 3 && iters.args[2] === 1
        n = dimensions(scope, last(iters.args))
        return n isa Int && n == length(y)
    end
    return false
end

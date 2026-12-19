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
end

plain_data(x) = x isa DataNumber || (x isa DataArray && isconcretetype(eltype(x)))

function analyze(mod, args, conditioned, stmts)
    all(plain_data, values(args)) && all(plain_data, values(conditioned)) || return nothing
    scope = Scope(mod, args, deepcopy(conditioned), Dict(), Dict(), Dict(), Any[])
    all(stmt -> scan!(scope, stmt), stmts) || return nothing
    all(f -> known_function(binding(scope, f)), scope.calls) || return nothing
    return scope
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
scan!(scope, x::Observe) = scan!(scope, x.lhs) && scan!(scope, x.rhs)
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

function observations(scope, site, name)
    name isa Symbol || return nothing
    if site isa Sample
        get(scope.writes, name, 0) == 1 || return nothing
        return get(scope.conditioned, name, nothing)
    end
    return fixed(scope, name)
end

function dimensions(scope, x)
    k = fixed(scope, x)
    k isa Integer && return k
    isexpr(x, :tuple) && return Tuple(fixed(scope, a) for a in x.args)
    isexpr(x, :call) && length(x.args) >= 2 || return nothing
    f = binding(scope, first(x.args))
    data = fixed(scope, x.args[2])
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
        data = fixed(scope, iters.args[2])
        return data isa DataArray && length(data) == length(y)
    elseif f === (:) && length(iters.args) == 3 && iters.args[2] === 1
        n = dimensions(scope, last(iters.args))
        return n isa Int && n == length(y)
    end
    return false
end

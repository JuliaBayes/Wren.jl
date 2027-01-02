const DataNumber = Union{Bool,Base.BitInteger,Float32,Float64}
const DataArray = Union{Array{<:DataNumber},BitArray}

# Count local writes before resolving any global names. In Julia a later binding
# can shadow a constructor even at an earlier use.
Base.@kwdef struct Scope
    mod::Module
    args::NamedTuple
    conditioned::NamedTuple
    writes::Dict{Symbol,Int} = Dict{Symbol,Int}()
    uses::Dict{Symbol,Int} = Dict{Symbol,Int}()
    samples::Dict{Symbol,Any} = Dict{Symbol,Any}()
    calls::Vector{Any} = Any[]
    buffers::Set{Symbol} = Set{Symbol}()
    # Only observations can benefit from evaluating a conversion at setup.
    observed::Dict{Symbol,Union{Nothing,DataArray}} =
        Dict{Symbol,Union{Nothing,DataArray}}()
    aggressive::Bool = false
    drop_constants::Bool = false
    groups::Union{Nothing,Dict{Symbol,NamedTuple}} =
        aggressive ? Dict{Symbol,NamedTuple}() : nothing
end

plain_data(x) = x isa DataNumber || (x isa DataArray && isconcretetype(eltype(x)))
# A scalar prior with numeric fields cannot alias the observation arrays.
# Keep the prior itself in the model, including its sampling and transform.
scalar_prior(x) = false
scalar_prior(x::WD.UnivariateDist) =
    parentmodule(typeof(x)) === WD &&
    isbits(x) &&
    all(t -> t <: DataNumber, fieldtypes(typeof(x)))
plain_argument(x) = plain_data(x) || x isa Dims || scalar_prior(x)
plain_observations(x) = plain_data(x)
plain_observations(::Vector{Vector{T}}) where {T<:DataNumber} = isconcretetype(T)
plain_observations(x::NamedTuple) = all(plain_observations, values(x))

# A return in a branch can make even a literal likelihood term depend on
# the parameters. Keep constants if a proposal can skip a term.
has_return(x) = x isa Expr && (x.head === :return || any(has_return, x.args))

function known_call!(scope, call; prepare=true)
    if isexpr(call, :(=), 2)
        prepare_observations!(scope, call; prepare) && return true
        call = first(last(call.args).args)
    end
    if isexpr(call, :call)
        return literal_distribution(scope, binding(scope, first(call.args)), call)
    end
    return known_function(binding(scope, call))
end

function analyze(
    mod,
    args,
    conditioned,
    stmts;
    partial=false,
    aggressive=false,
    early_return=false,
    owned=false,
)
    plain = all(plain_data, values(conditioned))
    partial || (plain && all(plain_argument, values(args))) || return nothing
    # Unknown conditioned objects may not support copying. They and any
    # potentially aliased observations remain on the original path.
    nested = plain || plain_observations(conditioned)
    snapshot = nested && !owned ? deepcopy(conditioned) : conditioned
    drop_constants = aggressive && !early_return
    scope = Scope(; mod, args, conditioned=snapshot, aggressive, drop_constants)
    all(stmt -> scan_statement!(scope, stmt), stmts) || return nothing
    all(call -> known_call!(scope, call), scope.calls) || return nothing
    return scope
end

# Index each statement once per symbol without building a set at every
# expression. As in WrenCore.get_used_symbols, skip macro and keyword names.
function record_uses!(uses, i, expr, local_index=nothing)
    if expr isa Symbol && expr !== local_index
        indices = get!(Vector{Int}, uses, expr)
        (isempty(indices) || last(indices) != i) && push!(indices, i)
    elseif expr isa Union{Expr,WrenExpr}
        for (j, arg) in pairs(expr.args)
            j == 1 && expr.head in (:kw, :macrocall) && continue
            record_uses!(uses, i, arg, local_index)
        end
    end
end

# Only pay for the dependency graph when the whole-model scan fails. An
# unknown call can mutate its arguments through aliases. Preserve every
# statement connected to those inputs, including the definitions it reads.
function independent_statements(model, stmts)
    (; mod, args, conditioned) = model
    scope = Scope(; mod, args, conditioned)
    unparsed = falses(length(stmts))
    early_return = false
    calls = Int[]
    users = Dict{Symbol,Vector{Int}}()
    for (i, stmt) in pairs(stmts)
        stmt isa LineNumberNode && continue
        expr = syntax(stmt)
        hidden_bindings(expr) && return nothing
        local_index = nothing
        # A loop index belongs to its own body, even if another loop
        # elsewhere uses the same spelling.
        if stmt isa Batch || (isexpr(stmt, :for, 2) && isexpr(stmt.args[1], :(=), 2))
            idx, iters =
                stmt isa Batch ? (stmt.loop_idx, stmt.loop_iters) : stmt.args[1].args
            if idx isa Symbol && !WrenCore.occurs_in_expr(syntax(iters), idx)
                local_index = idx
            end
        end
        record_uses!(users, i, expr, local_index)
        unparsed[i] = !scan_statement!(scope, stmt)
        early_return |= unparsed[i] && has_return(expr)
        while length(calls) < length(scope.calls)
            push!(calls, i)
        end
    end
    blocked = copy(unparsed)
    for (call, i) in zip(scope.calls, calls)
        known_call!(scope, call; prepare=false) || (blocked[i] = true)
    end
    # A supplied child needs a parent with known calls. For an inline
    # constructor, the child itself can be the sole unknown statement.
    opaque = count(blocked)
    single_call = opaque == 1 && !any(unparsed)
    has_models = any(x -> x isa Model, values(args))
    supplied = iszero(opaque) && has_models
    # A namespace is not itself an array. Check its leaves before connecting
    # it to every other observation, including those outside the submodel.
    independent = nothing
    if has_models || any(x -> x isa NamedTuple, values(conditioned))
        arrays = AbstractArray[]
        independent = independent_data(conditioned, arrays)
        if has_models
            independent || return nothing
            all(values(args)) do x
                x isa Model || return plain_argument(x)
                return independent_data(x.args, arrays) &&
                       independent_data(x.conditioned, arrays)
            end || return nothing
        end
    end
    edges = [Int[] for _ in stmts]
    conditioned_arrays = Symbol[]
    for (name, indices) in users
        uncertain = any(i -> unparsed[i], indices)
        if haskey(args, name) || haskey(conditioned, name)
            value = haskey(conditioned, name) ? conditioned[name] : args[name]
            if !uncertain &&
               !haskey(conditioned, name) &&
               (scalar_prior(value) || value isa Dims) &&
               !haskey(scope.writes, name)
                continue
            elseif !plain_data(value)
                blocked[indices] .= true
            elseif !uncertain && value isa DataNumber && !haskey(scope.writes, name)
                continue
            end
            # Conditioned values can alias each other. Model arguments
            # already have separate storage.
            if independent !== true && haskey(conditioned, name) && !(value isa DataNumber)
                for other in conditioned_arrays
                    x = conditioned[other]
                    if !plain_data(value) || !plain_data(x) || Base.mightalias(value, x)
                        connect!(edges, (first(indices), first(users[other])))
                    end
                end
                push!(conditioned_arrays, name)
            end
        elseif name === :~ && !haskey(scope.writes, name)
            continue
        elseif !uncertain && !haskey(scope.writes, name)
            # Constructors and operators do not connect unrelated sites.
            f = binding(scope, name)
            (known_function(f) || f isa Module) && continue
        elseif !uncertain &&
               haskey(scope.samples, name) &&
               parameter_shape(scope, name) == ()
            # An opaque consumer cannot mutate a scalar draw.
            continue
        end
        connect!(edges, indices)
    end
    pending = findall(blocked)
    while !isempty(pending)
        for i in edges[pop!(pending)]
            blocked[i] && continue
            blocked[i] = true
            push!(pending, i)
        end
    end
    # A placeholder keeps statement positions and the implicit return intact.
    safe = copy(stmts)
    safe[blocked] .= Ref(OtherStatement(nothing))
    return (;
        safe,
        blocked,
        early_return,
        users,
        writes=scope.writes,
        unparsed,
        independent,
        supplied,
        single_call,
    )
end

function connect!(edges, indices)
    for i in Iterators.drop(indices, 1)
        push!(edges[first(indices)], i)
        push!(edges[i], first(indices))
    end
end

# Macros can introduce reads and writes that are absent from their syntax.
hidden_bindings(x) = false
function hidden_bindings(x::Expr)
    x.head === :macrocall &&
        !(
            first(x.args) in (
                Symbol("@observe"),
                Symbol("@sample"),
                Symbol("@iid"),
                Symbol("@track"),
                Symbol("@batch"),
                Symbol("@addloglikelihood"),
            )
        ) &&
        return true
    return any(hidden_bindings, x.args)
end

# Delay checking the callback in y = f.(x) until we know all writes and
# observations. Only a top-level definition before the first read qualifies.
function scan_statement!(scope, stmt)
    # A nested return needs the control flow check in independent_statements.
    stmt isa ReturnStatement && return scan!(scope, stmt.expr)
    if isexpr(stmt, :if)
        simple_argument(first(stmt.args)) && scan!(scope, first(stmt.args)) || return false
        for branch in stmt.args[2:end]
            isexpr(branch, :block) || return false
            for s in branch.args
                s isa LineNumberNode && continue
                if s isa Batch || isexpr(s, :for, 2)
                    body = s isa Batch ? s.body : last(s.args)
                    isexpr(body, :block) &&
                    all(x -> x isa Union{Observe,LineNumberNode}, body.args) || return false
                elseif s isa IID
                    s.tilde isa Observe || return false
                elseif !isexpr(s, :(=), 2) && !(s isa Union{Observe,AddLogLikelihood})
                    return false
                end
                scan!(scope, s) || return false
            end
        end
        return true
    end
    if isexpr(stmt, :(=), 2) &&
       first(stmt.args) isa Symbol &&
       unary_broadcast(last(stmt.args))
        name, expr = stmt.args
        if !haskey(scope.uses, name)
            push!(scope.calls, stmt)
            return write!(scope, name) &&
                   scan!(scope, name) &&
                   all(a -> scan!(scope, a), expr.args)
        end
    end
    scan!(scope, stmt) || return false
    # A fresh local array can receive indexed draws without modifying
    # observations through an alias. Rebinding the name ends that guarantee.
    if isexpr(stmt, :(=), 2)
        name, rhs = stmt.args
        if name isa Symbol &&
           isexpr(rhs, :call) &&
           !haskey(scope.args, name) &&
           !haskey(scope.conditioned, name) &&
           scope.writes[name] == 1
            f = binding(scope, first(rhs.args))
            (f === zeros || f === ones || f === fill) && push!(scope.buffers, name)
        end
    end
    return true
end

function binding(scope, x, writes=scope.writes)
    if x isa Symbol
        (haskey(scope.args, x) || haskey(writes, x)) && return nothing
        mod, name = scope.mod, x
    elseif x isa GlobalRef
        mod, name = x.mod, x.name
    elseif isexpr(x, :., 2) && last(x.args) isa QuoteNode
        mod, name = binding(scope, first(x.args), writes), last(x.args).value
        mod isa Module && name isa Symbol || return nothing
    else
        return nothing
    end
    return isdefined(mod, name) && isconst(mod, name) ? getfield(mod, name) : nothing
end

# Check identity, including for user functions with a custom == method.
const KNOWN_CALLS = let calls = Base.IdSet{Any}()
    union!(
        calls,
        (
            WrenCore.iid,
            WrenCore.independent,
            Diagonal,
            Symmetric,
            cholesky,
            issuccess,
            dot,
            !,
        ),
    )
    union!(calls, (vcat, transpose, adjoint, <, <=, >, >=, ==, !=, iszero, isfinite))
    union!(
        calls,
        (+, -, *, /, ^, (:), eachindex, length, size, axes, firstindex, lastindex),
    )
    union!(calls, (sum, cumsum, mean, prod, minimum, maximum, abs, abs2, sqrt, min, max))
    union!(calls, (exp, expm1, log, log1p, inv, sin, cos, tanh, WD.logistic))
    union!(calls, (zero, one, ones, zeros, fill, typeof, eltype, Float32, Float64, Int))
end

# A constructor taking a vector of distributions can also have overloads
# that invoke arbitrary callbacks. Verify the whole call after scanning.
literal_distribution(scope, D, call) = false
function known_function(f)
    f in KNOWN_CALLS && return true
    if f isa Type
        return (f <: WD.WrenDist && parentmodule(f) === WD) || has_summary(f)
    end
    return f isa Function &&
           parentmodule(f) === parentmodule(WD.log1pexp) &&
           nameof(f) in (:logit, :logaddexp, :log1pexp)
end

isexpr(x, head) = x isa Union{Expr,WrenExpr} && x.head === head
isexpr(x, head, n) = isexpr(x, head) && length(x.args) == n
calls(scope, x, f, n) = isexpr(x, :call, n + 1) && binding(scope, first(x.args)) === f
calls_on(scope, x, f, arg) = calls(scope, x, f, 1) && last(x.args) == arg
unary_broadcast(x) = isexpr(x, :., 2) && isexpr(x.args[2], :tuple, 1)
syntax(x) = WrenCore.Expressions._wren_expr_to_display_expr(x)

function write!(scope, name)
    name isa Symbol || return false
    delete!(scope.buffers, name)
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
        if isexpr(x.lhs, :ref, 2) && name in scope.buffers
            scope.writes[name] += 1
            return scan!(scope, x.lhs) && scan!(scope, x.rhs)
        end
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
scan!(scope, x::Union{AddLogLikelihood,OtherStatement}) = scan!(scope, x.expr)
function scan!(scope, x::Union{Expr,WrenExpr})
    if x.head in (:(=), :(+=)) && isexpr(first(x.args), :ref, 2)
        # As for indexed draws, only a fresh local buffer can be written.
        lhs, rhs = x.args
        name = first(lhs.args)
        name in scope.buffers || return false
        scope.writes[name] += 1
        x.head === :(+=) && push!(scope.calls, :+)
        return scan!(scope, lhs) && scan!(scope, rhs)
    elseif x.head === :(+=)
        name = first(x.args)
        haskey(scope.writes, name) && write!(scope, name) || return false
        push!(scope.calls, :+)
    elseif x.head === :(=)
        write!(scope, first(x.args)) || return false
    elseif x.head === :call
        f = first(x.args)
        # marginalize inserts this function directly, with its projected
        # design as a literal. Its remaining arguments are still live.
        if f===mixed_evidence && length(x.args)>=3 && x.args[2] isa QuoteNode
            return all(a->scan!(scope, a), @view x.args[3:end])
        end
        if length(x.args) >= 2 && isexpr(x.args[2], :vect)
            push!(scope.calls, x)
            return all(x.args) do arg
                isexpr(arg, :vect) ?
                all(a -> simple_argument(a) && scan!(scope, a), arg.args) :
                scan!(scope, arg)
            end
        end
        # Check the callback again after all local bindings are known.
        reducer = length(x.args) > 2 ? binding(scope, f) : nothing
        if any(g -> reducer === g, (sum, mean, prod, minimum, maximum))
            callback = binding(scope, x.args[2])
            length(x.args) == 3 &&
            reducer === sum &&
            (callback === abs || callback === abs2) || return false
            push!(scope.calls, x.args[2])
        end
        if f isa Symbol && f in (:.+, :.-, :.*, :./, :.^)
            f = Symbol(chop(String(f); head=1, tail=0))
        end
        push!(scope.calls, f)
    elseif x.head === :. && isexpr(last(x.args), :tuple)
        push!(scope.calls, first(x.args))
    elseif x.head === :parameters
        return all(x.args) do a
            isexpr(a, :kw, 2) &&
                (last(a.args) isa Bool || (first(a.args) === :dims && last(a.args) === 2))
        end
    elseif x.head === :if
        # Inspect the uses in each branch. Do not infer definitions across a join.
        simple_argument(first(x.args)) || return false
        for branch in x.args[2:end]
            isexpr(branch, :block) && all(
                stmt -> stmt isa Union{Observe,AddLogLikelihood,LineNumberNode},
                branch.args,
            ) || return false
        end
    elseif !(x.head in (:block, :for, :ref, :tuple, :., Symbol("'")))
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
    # A previous pass can have replaced a pure transform with its fixed data.
    name isa QuoteNode && plain_data(name.value) && return name.value
    name isa DataNumber && return name
    name isa Symbol && haskey(scope.args, name) || return nothing
    if haskey(scope.writes, name)
        # A conditioned argument replaces the template before the body runs.
        haskey(scope.conditioned, name) &&
        haskey(scope.samples, name) &&
        scope.writes[name] == 1 || return nothing
    end
    value = get(scope.conditioned, name, scope.args[name])
    return plain_data(value) ? value : nothing
end

# Only the scalar call on this element type is known to be safe. Other calls
# to the same function must still pass the ordinary checks.
function prepare_observations!(scope, stmt; prepare=true)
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
    prepare && (scope.observed[name] = f.(x))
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
    if x isa Symbol && !haskey(scope.writes, x) && !haskey(scope.conditioned, x)
        dims = get(scope.args, x, nothing)
        dims isa Dims && return dims
    end
    isexpr(x, :tuple) && return Tuple(dimensions(scope, a) for a in x.args)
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

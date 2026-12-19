module Expressions

using ..WrenCore: WrenCore

get_top_level_symbol(expr::Symbol) = expr
function get_top_level_symbol(expr::Expr)
    return if Meta.isexpr(expr, :ref)
        get_top_level_symbol(expr.args[1])
    elseif Meta.isexpr(expr, :.)
        get_top_level_symbol(expr.args[1])
    else
        WrenCore.@_issue_error("get_top_level_symbol: unhandled expression $(expr)")
    end
end

"""
    AbstractWrenExpr

Wren's probabilistic intermediate representation. This is for the most part a copy of
Julia's `Expr` type, but with a few additional node types for probabilistic statements,
namely [`Sample`](@ref), [`Observe`](@ref), [`IID`](@ref), and [`Batch`](@ref).

The [`ReturnStatement`](@ref) type is used as a convenient wrapper around `Expr(:return,
...)` to allow for dispatch, but has the same meaning.

TODO: I think we should create `WrenExpr` types for every Julia expression type that we
handle, so that we can dispatch on them, but also so that users can create models more
easily without dealing with Julia's Expr internals.
"""
abstract type AbstractWrenExpr end

"""
    WrenStmts

A collection of either [`AbstractWrenExpr`](@ref)s or [`LineNumberNode`]s. This is used to
represent the body of a model.
"""
struct WrenStmts
    stmts::Vector{Union{AbstractWrenExpr,LineNumberNode}}
end

"""
    Sample

Representation of `lhs ~ rhs`.
"""
struct Sample{L,R} <: AbstractWrenExpr
    name::Symbol
    lhs::L
    rhs::R
    # This is (e.g.) `x` if `lhs == :(x[i])`. This is populated during the first traversal
    # of the Julia AST. Technically this is redundant information but it makes the dataflow
    # analysis pass a bit easier to implement.
    lhs_top_level_symbol::Symbol
    # This is `true` if `lhs_top_level_symbol` appears in the model body after this Sample
    # statement. Note that this is quite a conservative check: for example, we could
    # _reassign_ to the same variable which would not count as a 'reuse'. However, such
    # situations are hopefully uncommon, so this is likely to be good enough for the
    # majority of use cases.
    #
    # During the first pass (when the `Sample` is initially constructed) this is set to
    # `true`. The dataflow analysis pass will then reconstruct `Sample` nodes with the
    # correct value.
    #
    # TODO(penelopeysm): Add an escape hatch for users to manually declare that a variable
    # is not reused.
    lhs_is_reused::Bool
end

"""
    Observe

Representation of `@observe lhs ~ rhs`. Note that `Sample` statements that are conditioned
on do become observations, but do not become `Observe` nodes in the AST. The same model
can be evaluated with different sets of whole variables conditioned on.
"""
struct Observe{L,R} <: AbstractWrenExpr
    name::Symbol
    lhs::L
    rhs::R
end

"""
    IID

Representation of `@iid lhs ~ rhs` (wrapping a [`Sample`](@ref)), or of
`@iid @observe lhs ~ rhs` / `@observe @iid lhs ~ rhs` (wrapping an [`Observe`](@ref)).

The wrapped tilde-statement is stored as written; the meaning `lhs ~ iid(rhs, size(lhs))`
is only given to it at the second stage of lowering, in `emit_model_expr`.
"""
struct IID{T<:Union{Sample,Observe},S} <: AbstractWrenExpr
    tilde::T
    size::S
end

"""
    Batch

Representation of

```julia
@batch [name=NAME] [size=SIZE] [force=FORCE] for LOOP_IDX in LOOP_ITERS
    BODY
end
```

`name` must be a single Symbol. If not specified, a gensym'd name is used. If `size` is not
specified, it will be `nothing` (i.e. inferred from `loop_iters`). If a sample may depend
on another iteration, Wren keeps the original loop. `force=true` disables this and the
`independent(dists)` fallback.
"""
struct Batch{I,S,B} <: AbstractWrenExpr
    name::Symbol
    loop_idx::Symbol
    loop_iters::I
    size::S
    body::B
    force::Bool
    has_explicit_name::Bool
end

"""
    AddLogLikelihood

Representation of `@addloglikelihood [name=NAME] EXPR`. Manually adds the value of `EXPR`
to the log-likelihood accumulator.

`name` must be a single Symbol. If not specified, a gensym'd name is used. The name is
intended for use with pointwise log-likelihoods.
"""
struct AddLogLikelihood{E} <: AbstractWrenExpr
    name::Symbol
    expr::E
end

"""
    TrackedQuantity

Represents `@track name = expr`, or `@track name` (short for `@track name = name`).
`name` must be a single Symbol.

`always_evaluated` and `tqs_triggering_evaluation` are set by dataflow analysis.
If an `expr` is `always_evaluated`, we know its `name` appears in a later statement
(other than a different TQ that is not `always_evaluated`), and `expr` needs to be
evaluated on every model evaluation. Otherwise `expr` is evaluated only when the quantity
or one of the tracked quantities in `tqs_triggering_evaluation` is requested.
"""
struct TrackedQuantity{E} <: AbstractWrenExpr
    name::Symbol
    expr::E
    always_evaluated::Bool
    tqs_triggering_evaluation::Vector{Symbol}
end

"""
    ReturnStatement

Wrapper around `Expr(:return, ...)` to allow for dispatch.
"""
struct ReturnStatement{E} <: AbstractWrenExpr
    expr::E
end

"""
    OtherStatement

Any other statement without special probabilistic meaning. (Note, by statement, we mean a
top-level expression -- things like for loops, etc. become `WrenExpr` nodes. This might be
changed in the future.)
"""
struct OtherStatement{E} <: AbstractWrenExpr
    expr::E
end

"""
    WrenExpr

A direct representation of Julia's `Expr` type that subtypes `AbstractWrenExpr`.
"""
struct WrenExpr{A} <: AbstractWrenExpr
    head::Symbol
    args::A
end

"""
    to_wren_exprs(expr, mod::Module)

Convert a Julia expression into a vector of `AbstractWrenExpr`s.
"""
function to_wren_exprs(expr, mod::Module)
    dest = Union{AbstractWrenExpr,LineNumberNode}[]
    if Meta.isexpr(expr, :block)
        for stmt in expr.args
            to_wren_exprs!(dest, stmt, mod)
        end
    else
        to_wren_exprs!(dest, expr, mod)
    end
    return dest
end

"""
    to_wren_exprs!(dest, expr, mod::Module)

Convert `expr` into `AbstractWrenExpr`s and push them to `dest`.
"""
function to_wren_exprs!(dest, lnn::LineNumberNode, ::Module)
    push!(dest, lnn)
    return dest
end
function to_wren_exprs!(dest, expr, mod::Module)
    lowered = lower_to_wren(expr, mod, true)
    push!(dest, lowered isa AbstractWrenExpr ? lowered : OtherStatement(lowered))
    return dest
end

"""
    lower_wren_expr(expr, mod::Module, statement_position::Bool=false)

The actual function that handles part 1 of lowering, i.e., transforming the user's model
into Wren's IR.
"""
lower_to_wren(expr, ::Module, ::Bool=false) = expr

_is_macrocall(expr, name::Symbol) = Meta.isexpr(expr, :macrocall) && expr.args[1] == name
_macro_args(expr::Expr) = filter(a -> !(a isa LineNumberNode), expr.args[2:end])

function _name_option(macro_name, arg)
    value = arg.args[2]
    value isa QuoteNode && value.value isa Symbol ||
        error("$macro_name: `name` must be a single Symbol (e.g. `name=:site`)")
    return value.value
end

function _tilde_macro_args(expr::Expr)
    name, inner = nothing, nothing
    macro_name = expr.args[1]
    for arg in _macro_args(expr)
        if Meta.isexpr(arg, :(=)) && arg.args[1] == :name
            name = _name_option(macro_name, arg)
        elseif Meta.isexpr(arg, :(=)) && arg.args[1] == :size
            error("$macro_name: invalid `size` argument, use `@iid` as the innermost macro")
        elseif inner === nothing
            inner = arg
        else
            error("$macro_name: unexpected argument `$arg`")
        end
    end
    return name, inner
end

function _lower_tilde(expr, mod::Module, macro_name::Symbol, name=nothing)
    if !(Meta.isexpr(expr, :call) && expr.args[1] == :~)
        error("$macro_name: expected an expression of the form `value ~ distribution`")
    end
    length(expr.args) == 3 || error("$macro_name: expected ~ to have 2 arguments")
    lhs, rhs = expr.args[2:3]
    sitename = name === nothing ? Symbol(lhs) : name
    right = lower_to_wren(rhs, mod)
    macro_name == Symbol("@observe") && return Observe(sitename, lhs, right)
    return Sample(sitename, lhs, right, get_top_level_symbol(lhs), true)
end

# Trailing options belong to the innermost macro, including a surrounding macro's name.
function _iid_args(expr::Expr, macro_name=nothing, name=nothing)
    size_expr = nothing
    inner = nothing
    for arg in _macro_args(expr)
        if arg isa Expr && arg.head == :(=) && arg.args[1] == :size
            size_expr = arg.args[2]
        elseif macro_name !== nothing && Meta.isexpr(arg, :(=)) && arg.args[1] == :name
            name = _name_option(macro_name, arg)
        elseif inner === nothing
            inner = arg
        else
            error("@iid: unexpected argument `$arg`")
        end
    end
    inner === nothing &&
        error("@iid: expected a single expression of the form `value ~ distribution`")
    return size_expr, inner, name
end

function _lower_tq(expr::Expr, mod::Module)
    args = _macro_args(expr)
    length(args) == 1 || error("@track: expected `@track name = expr` or `@track name`")
    arg = only(args)
    name, value_expr = if Meta.isexpr(arg, :(=), 2)
        arg.args[1], arg.args[2]
    else
        arg, arg
    end
    name isa Symbol || error(
        "@track: the name must be a single symbol, got `$name`; " *
        "indexed or field names such as `x[1]` or `x.a` are not supported",
    )
    lowered = lower_to_wren(value_expr, mod)
    _contains_probabilistic_stmt(lowered) && error(
        "@track: the expression for `$name` must not contain probabilistic statements " *
        "(`~`, `@sample`, `@observe`, `@iid`, `@batch`, `@addloglikelihood`) or `return`",
    )
    return TrackedQuantity(name, lowered, false, Symbol[])
end

function _contains_tq(x)
    return _is_macrocall(x, Symbol("@track")) ||
           x isa Expr && x.head !== :quote && any(_contains_tq, x.args)
end

_contains_probabilistic_stmt(::Any) = false
_contains_probabilistic_stmt(::AbstractWrenExpr) = true
_contains_probabilistic_stmt(::OtherStatement) = false
_contains_probabilistic_stmt(expr::WrenExpr) = any(_contains_probabilistic_stmt, expr.args)

function lower_to_wren(expr::Expr, mod::Module, statement_position::Bool=false)
    if _is_macrocall(expr, Symbol("@track"))
        statement_position || error("@track must be used as a statement")
        return _lower_tq(expr, mod)
    end

    if expr.head == :macrocall && expr.args[1] in (Symbol("@sample"), Symbol("@observe"))
        macro_name = expr.args[1]
        statement_position || error("$macro_name must be used as a statement")
        name, inner = _tilde_macro_args(expr)
        if _is_macrocall(inner, Symbol("@iid"))
            size_expr, inner, name = _iid_args(inner, macro_name, name)
            return IID(_lower_tilde(inner, mod, macro_name, name), size_expr)
        end
        return _lower_tilde(inner, mod, macro_name, name)
    end

    if expr.head == :macrocall && expr.args[1] == Symbol("@iid")
        statement_position || error("@iid must be used as a statement")
        size_expr, inner, _ = _iid_args(expr)
        lowered = lower_to_wren(inner, mod, true)
        lowered isa Union{Sample,Observe} ||
            error("@iid: expected an expression of the form `value ~ distribution`")
        return IID(lowered, size_expr)
    end

    if expr.head == :macrocall && expr.args[1] == Symbol("@batch")
        statement_position || error("@batch must be used as a statement")

        # Parse and validate arguments to the macro.
        batch_args = filter(a -> !(a isa LineNumberNode), expr.args[2:end])
        size_expr = nothing
        name_expr = nothing
        force_expr = nothing
        for_expr = nothing
        for arg in batch_args
            if arg isa Expr && arg.head == :(=) && arg.args[1] == :size
                size_expr = arg.args[2]
            elseif arg isa Expr && arg.head == :(=) && arg.args[1] == :name
                name_expr = _name_option(expr.args[1], arg)
            elseif arg isa Expr && arg.head == :(=) && arg.args[1] == :force
                force_expr = arg.args[2]
                if !(force_expr isa Bool)
                    error("@batch: `force` must be a boolean literal")
                end
            elseif arg isa Expr && arg.head == :for
                for_expr = arg
            else
                error("@batch: unexpected argument `$arg`")
            end
        end
        for_expr !== nothing || error("@batch: expected a for loop")
        loop_spec = for_expr.args[1] # e.g. `:(i = 1:N)`
        loop_spec isa Expr && loop_spec.head == :(=) ||
            error("@batch: expected `for VAR in ITERS`")
        loop_idx = loop_spec.args[1]
        loop_idx isa Symbol || error("@batch: loop variable must be a single identifier")
        loop_iters = loop_spec.args[2]
        loop = lower_to_wren(for_expr, mod, true)
        loop_body = loop.args[2]
        force = force_expr === nothing ? false : force_expr
        for stmt in loop_body.args
            stmt isa Union{Sample,Observe,LineNumberNode} || error(
                "@batch loop body can only contain `~` statements, but got `$(_wren_expr_to_display_expr(stmt))`",
            )
        end

        # Check for possible dependencies between iterations of the loop
        dep = WrenCore.find_loop_carried_symbol(loop_body.args, loop_idx)
        if dep !== nothing
            reason = WrenCore.LoopDependency(dep)
            force && throw(WrenCore.CannotBatch(for_expr, reason))
            @info "`@batch` annotation was ignored because $(WrenCore.batch_info(reason))."
            # TODO(penelopeysm): This returns the IR corresponding to the original for loop.
            # However, we should probably return a 'disabled' version of Batch instead, so
            # that we retain the information about the user's intent.
            return loop
        end

        has_explicit_name = name_expr !== nothing
        name = has_explicit_name ? name_expr : gensym(:batch)
        return Batch(
            name,
            loop_idx,
            loop_iters,
            size_expr,
            loop_body,
            force,
            has_explicit_name,
        )
    end

    if expr.head == :macrocall && expr.args[1] == Symbol("@addloglikelihood")
        statement_position || error("@addloglikelihood must be used as a statement")
        addloglik_args = filter(a -> !(a isa LineNumberNode), expr.args[2:end])
        name_expr = nothing
        value_expr = nothing
        for arg in addloglik_args
            if arg isa Expr && arg.head == :(=) && arg.args[1] == :name
                name_expr = _name_option(expr.args[1], arg)
            else
                value_expr !== nothing &&
                    error("@addloglikelihood: expected a single expression")
                value_expr = arg
            end
        end
        value_expr !== nothing || error("@addloglikelihood: expected an expression")
        addloglik_name = name_expr === nothing ? gensym(:addloglikelihood) : name_expr
        return AddLogLikelihood(addloglik_name, lower_to_wren(value_expr, mod))
    end

    # In order to keep the AST sensible, we preserve macros instead of expanding them -- but
    # we will lower their arguments. This means that something like
    #
    # @inbounds for i in 1:N
    #    x[i] ~ Normal()
    # end
    #
    # will be correctly handled. However, it does also mean that macros which expand into
    # new probabilistic statements are not supported. That's probably fine.
    #
    # TODO(penelopeysm): This limitation should be documented.
    if expr.head == :macrocall
        args = map(enumerate(expr.args)) do (index, arg)
            index <= 2 ? arg : lower_to_wren(arg, mod, statement_position)
        end
        return WrenExpr(:macrocall, args)
    end

    if expr.head == :call && expr.args[1] == :~
        return _lower_tilde(expr, mod, Symbol("@wren"))
    end

    if expr.head == :return
        value = only(expr.args)
        return ReturnStatement(value === nothing ? nothing : lower_to_wren(value, mod))
    end

    if expr.head in (:quote, :function, :(->), :macro, :module, :baremodule)
        expr.head in (:function, :(->)) &&
            _contains_tq(expr) &&
            error("@track must be used at the top level of the model body")
        return OtherStatement(expr)
    end

    args = map(enumerate(expr.args)) do (index, arg)
        child_is_statement =
            expr.head in (:block, :toplevel) ||
            expr.head in (:if, :elseif) && index >= 2 ||
            expr.head in (:while, :for) && index == 2 ||
            expr.head == :let && index == length(expr.args)
        lower_to_wren(arg, mod, child_is_statement)
    end
    return WrenExpr(expr.head, args)
end

"""
    _wren_expr_to_display_expr(expr)

Unlower a Wren expression back into the way it was written in the model,
for display purposes.
"""
_wren_expr_to_display_expr(expr) = expr
function _wren_expr_to_display_expr(stmt::WrenExpr)
    return Expr(stmt.head, map(_wren_expr_to_display_expr, stmt.args)...)
end
function _wren_expr_to_display_expr(stmt::Batch)
    body = _wren_expr_to_display_expr(stmt.body)
    for_expr = Expr(:for, Expr(:(=), stmt.loop_idx, stmt.loop_iters), body)
    args = Any[Symbol("@batch"), nothing]
    if stmt.has_explicit_name
        push!(args, Expr(:(=), :name, QuoteNode(stmt.name)))
    end
    if stmt.size !== nothing
        push!(args, Expr(:(=), :size, stmt.size))
    end
    if stmt.force
        push!(args, Expr(:(=), :force, stmt.force))
    end
    push!(args, for_expr)
    return Expr(:macrocall, args...)
end
_tilde_expr(stmt::Union{Sample,Observe}) =
    Expr(:call, :~, stmt.lhs, _wren_expr_to_display_expr(stmt.rhs))

function _wren_expr_to_display_expr(stmt::Sample)
    expr = _tilde_expr(stmt)
    return stmt.name == Symbol(stmt.lhs) ? expr : _tilde_macrocall(stmt, expr)
end
function _wren_expr_to_display_expr(stmt::Observe)
    return _tilde_macrocall(stmt, _tilde_expr(stmt))
end
function _tilde_macrocall(stmt, expr)
    macro_name = stmt isa Observe ? Symbol("@observe") : Symbol("@sample")
    args = Any[macro_name, nothing, expr]
    stmt.name == Symbol(stmt.lhs) || push!(args, Expr(:(=), :name, QuoteNode(stmt.name)))
    return Expr(:macrocall, args...)
end
function _wren_expr_to_display_expr(stmt::IID)
    args = Any[Symbol("@iid"), nothing, _tilde_expr(stmt.tilde)]
    if stmt.size !== nothing
        push!(args, Expr(:(=), :size, stmt.size))
    end
    iid_expr = Expr(:macrocall, args...)
    # An observed statement prints as `@observe @iid lhs ~ rhs size=dims`, with `@observe`
    # outermost: written the other way round, the inner `@observe` macrocall absorbs the
    # trailing `size=dims`, so the printed code no longer parses back to this node.
    if stmt.tilde isa Observe || stmt.tilde.name != Symbol(stmt.tilde.lhs)
        return _tilde_macrocall(stmt.tilde, iid_expr)
    end
    return iid_expr
end
function _wren_expr_to_display_expr(stmt::AddLogLikelihood)
    args = Any[Symbol("@addloglikelihood"), nothing]
    if !startswith(string(stmt.name), "##addloglikelihood#")
        push!(args, Expr(:(=), :name, QuoteNode(stmt.name)))
    end
    push!(args, _wren_expr_to_display_expr(stmt.expr))
    return Expr(:macrocall, args...)
end
function _wren_expr_to_display_expr(stmt::TrackedQuantity)
    assignment = Expr(:(=), stmt.name, _wren_expr_to_display_expr(stmt.expr))
    return Expr(:macrocall, Symbol("@track"), nothing, assignment)
end
function _wren_expr_to_display_expr(stmt::ReturnStatement)
    value = stmt.expr === nothing ? nothing : _wren_expr_to_display_expr(stmt.expr)
    return Expr(:return, value)
end
_wren_expr_to_display_expr(stmt::OtherStatement) = stmt.expr

function _show_wren_exprs(io::IO, stmts, indent::Int=0; max_exprs::Int=typemax(Int))
    return _show_wren_exprs(io, stmts, ' '^indent; max_exprs)
end
function _show_wren_exprs(io::IO, stmts, prefix::String; max_exprs::Int=typemax(Int))
    n_shown = 0
    n_total = count(s -> s isa AbstractWrenExpr, stmts)
    indent = length(prefix)
    for stmt in stmts
        stmt isa AbstractWrenExpr || continue
        if n_shown >= max_exprs
            println(io)
            print(io, prefix, "... ($(n_total - max_exprs) more)")
            break
        end
        n_shown > 0 && println(io)
        print(io, prefix)
        _show_wren_expr(io, stmt, indent)
        n_shown += 1
    end
    return nothing
end
function _show_wren_expr(io::IO, stmt::AbstractWrenExpr, indent::Int=0)
    expr = deepcopy(_wren_expr_to_display_expr(stmt))
    expr isa Expr && Base.remove_linenums!(expr)
    if stmt isa Batch
        # Print the loop separately so its `end` aligns with `@batch`.
        loop = pop!(expr.args)
        Base.show_unquoted(io, expr, indent, -1)
        print(io, ' ')
        return Base.show_unquoted(io, loop, indent, 0)
    end
    return Base.show_unquoted(io, expr, indent, 0)
end

Base.show(io::IO, e::AbstractWrenExpr) = _show_wren_expr(io, e)
Base.show(io::IO, ::MIME"text/plain", e::AbstractWrenExpr) = _show_wren_expr(io, e)
function Base.show(
    io::IO,
    ::MIME"text/plain",
    stmts::AbstractVector{<:Union{AbstractWrenExpr,LineNumberNode}},
)
    println(io, "Wren expressions:")
    return _show_wren_exprs(io, stmts, 2)
end

end # module Expressions

# A crude, syntax-level, dataflow analysis for Sample statements in Wren model bodies.

using Accessors: Accessors

get_used_symbols(::Any) = Set{Symbol}() # literals etc
get_used_symbols(::QuoteNode) = Set{Symbol}()
get_used_symbols(symbol::Symbol) = Set([symbol])
function get_used_symbols(expr::Union{Expr,WrenExpr})
    # Skip names of keyword arguments and names of macros
    args_to_check = if expr.head === :kw || expr.head === :macrocall
        expr.args[2:end]
    else
        expr.args
    end
    return union(Set{Symbol}(), get_used_symbols.(args_to_check)...)
end
get_used_symbols(stmt::OtherStatement) = get_used_symbols(stmt.expr)
function get_used_symbols(::AbstractWrenExpr)
    @_issue_error("unhandled node in get_used_symbols")
end

get_lhs_index_symbols(::Symbol) = Set{Symbol}()
# For a lhs (or part of one) erased by `erase_subexprs`
get_lhs_index_symbols(::Nothing) = Set{Symbol}()
function get_lhs_index_symbols(expr::Expr)
    return if Meta.isexpr(expr, :ref)
        union(get_lhs_index_symbols(expr.args[1]), get_used_symbols.(expr.args[2:end])...)
    elseif Meta.isexpr(expr, :.)
        get_lhs_index_symbols(expr.args[1])
    else
        get_used_symbols(expr)
    end
end

"""
    same_expr(a, b)

Check whether `a` and `b` are structurally equal, treating `Expr` and `WrenExpr` nodes
with the same head and arguments as equal. This allows a raw `Expr` (e.g. the lhs of a
`Sample`) to be compared with a lowered `WrenExpr` (e.g. part of its rhs).
"""
same_expr(a, b) = isequal(a, b)
function same_expr(a::Union{Expr,WrenExpr}, b::Union{Expr,WrenExpr})
    return a.head === b.head &&
           length(a.args) == length(b.args) &&
           all(splat(same_expr), zip(a.args, b.args))
end

"""
    erase_subexprs(expr, targets)

Replace every subexpression of `expr` that is structurally equal (as defined by `same_expr`)
to one of `targets` with `nothing`.

```julia
julia> erase_subexprs(:(x[i] + y[i]), [:(x[i])])
:(nothing + y[i])

julia> erase_subexprs(:(f(x[i], x[j]) * x[i - 1]), [:(x[i]), :(x[j])])
:(f(nothing, nothing) * x[i - 1])

julia> erase_subexprs(:(x[i]), [:(x[i])])  # can erase the whole expression

```
"""
erase_subexprs(x, _) = x
function erase_subexprs(expr::Expr, targets)
    any(target -> same_expr(expr, target), targets) && return nothing
    return Expr(expr.head, map(arg -> erase_subexprs(arg, targets), expr.args)...)
end
function erase_subexprs(expr::WrenExpr, targets)
    any(target -> same_expr(expr, target), targets) && return nothing
    return WrenExpr(expr.head, map(arg -> erase_subexprs(arg, targets), expr.args))
end

"""
    find_loop_carried_symbol(body, idx)

Attempt to prove that iterations of a batched for loop are independent.

In the following example:

```julia
@batch for i in 1:N
    stmt1
    stmt2
end
```

`body_stmts` is `[stmt1, stmt2]` (possibly with some `LineNumberNode`s, which we ignore),
and `idx` is `:i`.

If a symbol `sym` is sampled in one iteration and used in a later iteration, then the
iterations are not (provably) independent. In such cases this function will return that
symbol. For example, in

```julia
@batch for i in 2:N
    x[i] ~ Normal(x[i - 1])
end
```

this function will return `:x`.

If no such symbol can be found, then the iterations must be independent and this function
will return `nothing`.

!!! warning "Syntactic analysis does not handle aliasing"

    This function operates on a purely syntactic level and thus cannot detect, for example,
when different symbols refer to the same underlying memory.

!!! warning "Syntactic analysis can be conservative"

    This function may return a `Symbol` even if the iterations are actually independent.
This is because at the syntax level we don't have the ability to prove independence of
different indices (for example, `x[i]` and `x[i - 1]` are independent for different values
of `i`, but this function will not prove that).
"""
function find_loop_carried_symbol(body_stmts::Vector, idx::Symbol)
    sampled_syms = Set(s.lhs_top_level_symbol for s in body_stmts if s isa Sample)
    isempty(sampled_syms) && return nothing

    # This accumulates indexing expressions which were sampled earlier in the same
    # iteration, e.g. `x[i] ~ dist`.
    sampled_exprs = Expr[]

    for stmt in body_stmts
        if stmt isa LineNumberNode
            continue
        elseif !(stmt isa Union{Sample,Observe})
            # Should have been checked previously.
            @_issue_error("unexpected statement in batched for loop body: $stmt")
        end

        # Determine which symbols are read from in this statement. This includes all rhs
        # symbols, as well as all lhs symbols except for the top-level lhs symbol (e.g. `x`
        # in `x[i] ~ Normal()`), which is only written to.
        # 
        # Note that we discount subexpressions corresponding to LHS's of previous Sample
        # statements, because it's safe to read them again. e.g. in
        #
        #     x[i] ~ Normal(...)
        #     y[i] ~ Normal(x[i])
        #
        # `x[i]` will be added to `sampled_exprs`, and when we process the second statement
        # we ignore the fact that it shows up again.
        rhs_symbols = get_used_symbols(erase_subexprs(stmt.rhs, sampled_exprs))
        lhs_symbols = if stmt isa Sample
            # TODO(penelopeysm): in practice, `Sample` statements can still be observes if
            # they are conditioned on, so this is again too conservative. The problem is
            # that the model can't determine this until runtime, so the codegen becomes a
            # lot uglier as we have to introduce a branch.
            get_lhs_index_symbols(erase_subexprs(stmt.lhs, sampled_exprs))
        else
            get_used_symbols(erase_subexprs(stmt.lhs, sampled_exprs))
        end
        read_symbols = union(rhs_symbols, lhs_symbols)
        for sym in read_symbols
            sym in sampled_syms && return sym
        end
        if stmt isa Sample && Meta.isexpr(stmt.lhs, :ref) && idx in stmt.lhs.args[2:end]
            push!(sampled_exprs, stmt.lhs)
        end
    end
    return nothing
end

struct DataflowAnalysisState
    # All top-level symbols on the LHS of Sample nodes, and names of TrackedQuantity nodes
    lhs_syms::Set{Symbol}
    # Top-level symbols on the LHS of Sample nodes
    sample_syms::Set{Symbol}
    # Names of TrackedQuantity nodes
    tq_syms::Set{Symbol}
    # The subset of `lhs_syms` that were seen again in a later expression, which we thus
    # need the values of
    required_syms::Set{Symbol}
    # Tracked quantities that are not required, i.e. whose expressions are only
    # evaluated when a tracked quantity that depends on them is requested. This is
    # filled in by `analyse_dataflow` after the traversal.
    skippable_tqs::Set{Symbol}
    # For each tracked quantity, the `lhs_syms` used in its expression. Uses inside
    # tracked quantity expressions are recorded here instead of `required_syms`, because
    # whether they are required depends on whether the tracked quantity is required.
    tq_uses::Dict{Symbol,Set{Symbol}}
    # The tracked quantity whose expression is being traversed, if any
    enclosing_tq::Base.RefValue{Union{Nothing,Symbol}}
    # All model arguments
    args::Set{Symbol}
    # Arguments which have potentially been written to
    dirty_args::Set{Symbol}
    # Dirty arguments which have potentially been read from again
    args_to_copy::Set{Symbol}
end
function DataflowAnalysisState(args::Set{Symbol})
    return DataflowAnalysisState(
        Set{Symbol}(),
        Set{Symbol}(),
        Set{Symbol}(),
        Set{Symbol}(),
        Set{Symbol}(),
        Dict{Symbol,Set{Symbol}}(),
        Ref{Union{Nothing,Symbol}}(nothing),
        args,
        Set{Symbol}(),
        Set{Symbol}(),
    )
end
function mark_lhs_symbol!(state::DataflowAnalysisState, sym::Symbol)
    # Record that we've seen `sym` on the LHS of a tilde or as a tracked quantity name
    push!(state.lhs_syms, sym)
    return nothing
end
function mark_symbol_used!(state::DataflowAnalysisState, syms::Set{Symbol})
    # Record that we've used `syms` in a later expression. In general, 'use' means
    # that the symbol may have been both written to and read from.
    used_lhs_syms = intersect(state.lhs_syms, syms)
    enclosing_tq = state.enclosing_tq[]
    if enclosing_tq === nothing
        union!(state.required_syms, used_lhs_syms)
    else
        union!(get!(Set{Symbol}, state.tq_uses, enclosing_tq), used_lhs_syms)
    end
    args = intersect(state.args, syms)
    union!(state.dirty_args, args)
    union!(state.args_to_copy, args)
    return nothing
end
function mark_as_written_to!(state::DataflowAnalysisState, syms::Set{Symbol})
    # Record that we've written to `syms` in a later expression. This is a special case for
    # the lhs of Sample statements which we know are only written to, not read from.
    union!(state.dirty_args, intersect(state.args, syms))
    return nothing
end
function mark_as_read_from!(state::DataflowAnalysisState, syms::Set{Symbol})
    # Record that we've read from `syms` in a later expression. This is a special case for
    # the lhs of Observe statements which we know are only read from, not written to.
    union!(state.required_syms, intersect(state.lhs_syms, syms))
    union!(state.args_to_copy, intersect(state.dirty_args, syms))
    return nothing
end

parse_variables!(::Any, ::DataflowAnalysisState) = nothing # e.g. literal
parse_variables!(::T, ::DataflowAnalysisState) where {T<:AbstractWrenExpr} =
    @_issue_error("unhandled node of type $(T) in dataflow analysis")
parse_variables!(::LineNumberNode, ::DataflowAnalysisState) = nothing
function parse_variables!(sym::Symbol, state::DataflowAnalysisState)
    mark_symbol_used!(state, Set([sym]))
    return nothing
end
function parse_variables!(expr::Expr, state::DataflowAnalysisState)
    # Raw Julia expressions, e.g. inside `OtherStatement`s or `@batch` loop iterators.
    used = get_used_symbols(expr)
    # TODO(penelopeysm): This is a very conservative analysis because it assumes that
    # any appearance of a symbol in an expression counts as BOTH a write and a read. This
    # can happen in, for example,
    #
    #  f(x, y) = x .= y; return x
    #
    # where `x` is written to and then subsequently read from. This is kind of pathological
    # but sadly we have to be safe in the presence of arbitrary Julia code.
    mark_symbol_used!(state, used)
    return nothing
end
function parse_variables!(stmt::Sample, state::DataflowAnalysisState)
    # In e.g. `x[i] ~ y`, `i` and `y` are considered uses, so we need to check both lhs and
    # rhs. However `x` itself is not considered used since it's only written to.
    used = union(get_lhs_index_symbols(stmt.lhs), get_used_symbols(stmt.rhs))
    mark_symbol_used!(state, used)
    # TODO(penelopeysm): Appearing on the LHS of a Sample statement doesn't necessarily mean
    # that the symbol is written to, since it might have been conditioned on. So this is
    # overly conservative. See https://github.com/JuliaBayes/Wren.jl/issues/139.
    #
    # Note: in the case where it's conditioned on, the symbol isn't read from because Wren
    # will read from the `model.conditioned` NamedTuple instead. This might change if #139 is
    # implemented.
    mark_as_written_to!(state, Set([stmt.lhs_top_level_symbol]))
    # Record the top-level LHS symbol itself.
    mark_lhs_symbol!(state, stmt.lhs_top_level_symbol)
    push!(state.sample_syms, stmt.lhs_top_level_symbol)
    return nothing
end
function parse_variables!(stmt::Observe, state::DataflowAnalysisState)
    lhs_used = get_used_symbols(stmt.lhs)
    rhs_used = get_used_symbols(stmt.rhs)
    # LHS is only read from, but RHS can in general be either.
    mark_as_read_from!(state, lhs_used)
    mark_symbol_used!(state, rhs_used)
    return nothing
end
function parse_variables!(stmt::IID, state::DataflowAnalysisState)
    parse_variables!(stmt.tilde, state)
    parse_variables!(stmt.size, state)
    return nothing
end
function parse_variables!(stmt::Batch, state::DataflowAnalysisState)
    # TODO(penelopeysm): Inside the for loop, we know that the loop index is a new symbol,
    # so uses of it inside the loop body should not be considered as reusing a top-level
    # symbol. However, the chance that the loop index shadows a top-level symbol is pretty
    # low, so we can ignore this for now.
    parse_variables!(stmt.loop_iters, state)
    parse_variables!(stmt.size, state)
    parse_variables!(stmt.body, state)
    return nothing
end
function parse_variables!(stmt::AddLogLikelihood, state::DataflowAnalysisState)
    parse_variables!(stmt.expr, state)
    return nothing
end
function parse_variables!(stmt::TrackedQuantity, state::DataflowAnalysisState)
    state.enclosing_tq[] = stmt.name
    parse_variables!(stmt.expr, state)
    state.enclosing_tq[] = nothing
    mark_lhs_symbol!(state, stmt.name)
    push!(state.tq_syms, stmt.name)
    return nothing
end
function parse_variables!(stmt::ReturnStatement, state::DataflowAnalysisState)
    parse_variables!(stmt.expr, state)
    return nothing
end
function parse_variables!(stmt::OtherStatement, state::DataflowAnalysisState)
    parse_variables!(stmt.expr, state)
    return nothing
end
function parse_variables!(expr::WrenExpr, state::DataflowAnalysisState)
    # TODO(penelopeysm): This is very generic and thus suboptimal. For example:
    #
    #  - `x = 2` will reassign to 2 and thus `x` should not be considered as reused.
    #
    #  - if/elseif/else branches are mutually exclusive, so uses of a symbol in the if
    #    branch should not be considered as reusing a symbol in the else branch. e.g.
    #
    #        @wren function g()
    #            if x
    #                a ~ Normal()
    #            else
    #                b = a  # Should not count as a use of `a` in the if branch.
    #            end
    #        end
    #
    # We could definitely do better here. However, the current implementation is still
    # technically correct, just a bit conservative - so we can leave the optimisations to
    # the future.
    for arg in expr.args
        parse_variables!(arg, state)
    end

    # For and while loop bodies have to be traversed twice to make sure we pick up edges
    # between different iterations of the loop. See e.g. discussion in
    # https://github.com/JuliaBayes/Wren.jl/pull/124.
    if expr.head === :for
        # For a `for` loop, the loop iters (`expr.args[1]`) are only evaluated once at the
        # beginning of the loop, so we can skip it.
        for arg in expr.args[2:end]
            parse_variables!(arg, state)
        end
    elseif expr.head === :while
        # For a `while` loop the condition is evaluated on every iteration so we need to
        # include it.
        for arg in expr.args
            parse_variables!(arg, state)
        end
    end
    return nothing
end

struct DataflowAnalysisResult
    required_syms::Set{Symbol}
    # For each tracked quantity that is not required, the other tracked quantities
    # whose evaluation needs its value
    tq_dependents::Dict{Symbol,Vector{Symbol}}
end

reconstruct_statement(@nospecialize(x::Any), ::DataflowAnalysisResult) = x
reconstruct_statement(::T, ::DataflowAnalysisResult) where {T<:AbstractWrenExpr} =
    @_issue_error("unhandled node of type $(T) in reconstruct_statement")
function reconstruct_statement(stmt::Sample, result::DataflowAnalysisResult)
    lhs_is_reused = stmt.lhs_top_level_symbol in result.required_syms
    return Accessors.@set stmt.lhs_is_reused = lhs_is_reused
end
reconstruct_statement(stmt::Observe, ::DataflowAnalysisResult) = stmt
# The expression of a TrackedQuantity cannot contain Samples.
function reconstruct_statement(stmt::TrackedQuantity, result::DataflowAnalysisResult)
    always_evaluated = stmt.name in result.required_syms
    tqs_triggering_evaluation = get(result.tq_dependents, stmt.name, Symbol[])
    return TrackedQuantity(
        stmt.name,
        stmt.expr,
        always_evaluated,
        tqs_triggering_evaluation,
    )
end
# The contents of an OtherStatement are not lowered, so they can't contain Samples.
reconstruct_statement(stmt::OtherStatement, ::DataflowAnalysisResult) = stmt
function reconstruct_statement(stmt::IID, result::DataflowAnalysisResult)
    return Accessors.@set stmt.tilde = reconstruct_statement(stmt.tilde, result)
end
function reconstruct_statement(stmt::Batch, result::DataflowAnalysisResult)
    return Accessors.@set stmt.body = reconstruct_statement(stmt.body, result)
end
function reconstruct_statement(stmt::AddLogLikelihood, result::DataflowAnalysisResult)
    return Accessors.@set stmt.expr = reconstruct_statement(stmt.expr, result)
end
function reconstruct_statement(stmt::ReturnStatement, result::DataflowAnalysisResult)
    return Accessors.@set stmt.expr = reconstruct_statement(stmt.expr, result)
end
function reconstruct_statement(expr::WrenExpr, result::DataflowAnalysisResult)
    new_args = map(arg -> reconstruct_statement(arg, result), expr.args)
    return WrenExpr(expr.head, new_args)
end

# A tracked quantity is required if a statement other than a tracked quantity uses it,
# or if a required tracked quantity uses it. Uses inside tracked quantities are
# recorded in `tq_uses` during the traversal, and then propagated from the required
# tracked quantities in a flood fill.
function analyse_dataflow(
    stmts::Vector{Union{AbstractWrenExpr,LineNumberNode}},
    args::Set{Symbol},
)
    state = DataflowAnalysisState(args)
    for stmt in stmts
        parse_variables!(stmt, state)
    end
    # Flood fill: everything used by a required tracked quantity is required too.
    frontier = collect(intersect(state.required_syms, state.tq_syms))
    while !isempty(frontier)
        tq = pop!(frontier)
        for sym in get(state.tq_uses, tq, ())
            if !(sym in state.required_syms)
                push!(state.required_syms, sym)
                sym in state.tq_syms && push!(frontier, sym)
            end
        end
    end
    union!(state.skippable_tqs, setdiff(state.tq_syms, state.required_syms))
    # A skippable tracked quantity is only evaluated alongside the tracked quantities
    # that depend on it, but any sampled variable it uses must always be bound.
    for used_syms in values(state.tq_uses)
        union!(state.required_syms, intersect(used_syms, state.sample_syms))
    end
    @debug "Dataflow analysis" lhs_syms=state.lhs_syms required_syms=state.required_syms tq_uses=state.tq_uses args_to_copy=state.args_to_copy
    return state
end

function get_required_syms_and_args(
    stmts::Vector{Union{AbstractWrenExpr,LineNumberNode}},
    args::Set{Symbol},
)
    state = analyse_dataflow(stmts, args)
    return state.required_syms, state.args_to_copy
end

# The dependents of `tq` are the tracked quantities whose expressions use `tq`, directly
# or through other skippable tracked quantities.
function get_tq_dependents(state::DataflowAnalysisState)
    tq_dependents = Dict{Symbol,Vector{Symbol}}()
    for tq in state.skippable_tqs
        dependents = Set{Symbol}()
        frontier = [tq]
        while !isempty(frontier)
            used_tq = pop!(frontier)
            for (user_tq, used_syms) in state.tq_uses
                if used_tq in used_syms && user_tq != tq && !(user_tq in dependents)
                    push!(dependents, user_tq)
                    push!(frontier, user_tq)
                end
            end
        end
        tq_dependents[tq] = sort!(collect(dependents))
    end
    return tq_dependents
end

function run_dataflow_analysis(
    stmts::Vector{Union{AbstractWrenExpr,LineNumberNode}},
    args::Set{Symbol},
)
    state = analyse_dataflow(stmts, args)
    result = DataflowAnalysisResult(state.required_syms, get_tq_dependents(state))
    new_stmts = map(stmt -> reconstruct_statement(stmt, result), stmts)
    return Vector{Union{AbstractWrenExpr,LineNumberNode}}(new_stmts), state.args_to_copy
end

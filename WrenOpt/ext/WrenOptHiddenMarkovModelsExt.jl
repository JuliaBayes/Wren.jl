module WrenOptHiddenMarkovModelsExt

using HiddenMarkovModels: HiddenMarkovModels, AbstractHMM, HMM
using WrenCore: WrenCore, logdensityof
using WrenDists: Normal, Categorical
using StaticArrays: SVector, SMatrix
using WrenOpt: WrenOpt, Sample, Observe, TrackedQuantity, WrenExpr, binding, isexpr

const Sequence = Union{Vector{Float64},Vector{Int}}
const Dense{T} = Union{Vector{T},SVector{N,T} where N}
const Emission = Union{Normal{Float64,Float64},Categorical{<:Dense{Float64}}}
const SmallHMM =
    HMM{<:Dense{Float64},<:Union{Matrix{Float64},SMatrix{M,N,Float64} where {M,N}},<:Dense}

# The wrapper may define its own simulation law. Its score must be exactly
# logdensityof(d.field, y) or logdensityof(make_hmm(d), y). Keep the actual
# helper call, including its constructor checks, at the point of scoring.
function forwarded_source(scope, D, Y)
    D isa Type && isstructtype(D) && parentmodule(D) === scope.mod || return nothing
    code = WrenOpt.single_body(logdensityof, Tuple{D,Y})
    code !== nothing && length(code) in 3:5 || return nothing
    # Julia 1.10 puts function references directly in the call.
    i = length(code) - 2
    read, call, ret = code[i], code[i+1], code[i+2]
    ret isa Core.ReturnNode && isdefined(ret, :val) && ret.val === Core.SSAValue(i+1) ||
        return nothing
    isexpr(call, :call, 3) &&
    call.args[2] === Core.SSAValue(i) &&
    call.args[3] === Core.SlotNumber(3) || return nothing
    i == 1 || first(call.args) === Core.SSAValue(1) || return nothing
    f = i == 1 ? first(call.args) : first(code)
    f isa GlobalRef && binding(scope, f) === logdensityof || return nothing
    if isexpr(read, :call, 2) && last(read.args) === Core.SlotNumber(2)
        i == 1 || (i == 3 && first(read.args) === Core.SSAValue(2)) || return nothing
        g = i == 1 ? first(read.args) : code[2]
        g isa GlobalRef || return nothing
        helper = binding(scope, g)
        helper isa Function && Base.issingletontype(typeof(helper)) || return nothing
        body = WrenOpt.single_body(helper, Tuple{D})
        body !== nothing && any(
            x ->
                x isa GlobalRef && binding(scope, x) === HMM ||
                WrenOpt.calls(scope, x, HMM, 3),
            body,
        ) || return nothing
        return helper
    end
    i <= 2 &&
    isexpr(read, :call, 3) &&
    binding(scope, read.args[1]) === getproperty &&
    read.args[2] === Core.SlotNumber(2) || return nothing
    field = read.args[3]
    field isa QuoteNode &&
    field.value isa Symbol &&
    hasfield(D, field.value) &&
    fieldtype(D, field.value) <: AbstractHMM || return nothing
    return field
end

function hmm_source(scope, rhs, original, parts)
    WrenOpt.calls(scope, rhs, HMM, 3) && return true
    rhs isa Symbol || return false
    get(scope.args, rhs, nothing) isa HMM && return true
    for i in get(parts.users, rhs, ())
        s = original[i]
        if s isa TrackedQuantity && s.name === rhs
            return WrenOpt.calls(scope, s.expr, HMM, 3)
        elseif isexpr(s, :(=), 2) && first(s.args) === rhs
            return WrenOpt.calls(scope, last(s.args), HMM, 3)
        end
    end
    return false
end

# Keep generated names stable across panels so the evaluator can be reused.
const PANEL_SCORES = gensym(:scores)
const PANEL_ROWS = gensym(:rows)

# Change just the distribution at each observed site. Wren still binds each
# sequence, in order, and the forward filter starts afresh for every call.
function trace_hmm(scope, stmt, original, parts)
    if isexpr(stmt, :for, 2)
        header, body = stmt.args
        isexpr(header, :(=), 2) && isexpr(body, :block) || return stmt
        site = WrenOpt.only_statement(body)
        site isa Sample || return stmt
        name = WrenOpt.indexed(site.lhs, first(header.args))
        name isa Symbol || return stmt
        data = get(scope.conditioned, name, nothing)
        data isa Vector{<:Sequence} && isconcretetype(eltype(data)) && !isempty(data) ||
            return stmt
        WrenOpt.full_range(scope, last(header.args), data) || return stmt
        reduced = trace_site(scope, site, original, parts, eltype(data))
        reduced === site && return stmt
        loop(s) = WrenExpr(:for, Any[header, WrenExpr(:block, Any[s])])
        h, idx = site.rhs, first(header.args)
        if data isa Vector{Vector{Int}} &&
           h isa Symbol &&
           h !== idx &&
           h !== name &&
           length(scope.conditioned) == 1 &&
           !haskey(scope.args, name) &&
           all(!isempty, data)
            paths = shared_paths(data)
            if paths !== nothing
                # The range can have side effects. Evaluate it exactly once,
                # before reading the transition and emission parameters.
                scores, rows = PANEL_SCORES, PANEL_ROWS
                range = WrenExpr(:(=), Any[rows, last(header.args)])
                setup =
                    WrenExpr(:call, Any[history_scores, h, name, rows, QuoteNode(paths)])
                prepare = WrenExpr(:(=), Any[scores, setup])
                read = WrenExpr(:call, Any[history_site, h, scores, idx])
                binding = WrenExpr(:(=), Any[idx, rows])
                body = WrenExpr(:block, Any[WrenCore._with_rhs(site, read)])
                return WrenExpr(
                    :block,
                    Any[range, prepare, WrenExpr(:for, Any[binding, body])],
                )
            end
        end
        return loop(reduced)
    end
    stmt isa Union{Observe,Sample} && stmt.lhs isa Symbol || return stmt
    name = stmt.lhs
    if stmt isa Sample
        get(parts.writes, name, 0) == 1 || return stmt
        y = get(scope.conditioned, name, nothing)
    else
        length(get(parts.users, name, ())) == 1 || return stmt
        haskey(scope.conditioned, name) && return stmt
        y = get(scope.args, name, nothing)
    end
    y isa Sequence && !isempty(y) || return stmt
    return trace_site(scope, stmt, original, parts, typeof(y))
end

function trace_site(scope, site, original, parts, Y)
    rhs = site.rhs
    if hmm_source(scope, rhs, original, parts)
        D = SmallHMM
        expr = WrenExpr(:call, Any[streamed, rhs])
    else
        isexpr(rhs, :call) && WrenOpt.simple_argument(rhs) || return site
        D = binding(scope, first(rhs.args))
        source = forwarded_source(scope, D, Y)
        source === nothing && return site
        expr = WrenExpr(:call, Any[streamed, rhs, D, source])
    end
    ms = methods(logdensityof, Tuple{SmallHMM,Y})
    length(ms) == 1 && first(ms).module === HiddenMarkovModels || return site
    WrenOpt.standard_observation(site, D, Y) || return site
    return WrenCore._with_rhs(site, expr)
end

struct ForwardScore{D,F}
    dist::D
    source::F
end

streamed(d) = d
streamed(h::SmallHMM) = ForwardScore(h, identity)
streamed(d, D, source) = d isa D ? ForwardScore(d, source) : d

function WrenCore.logdensityof(d::ForwardScore, y::Sequence)
    h = d.source isa Symbol ? getproperty(d.dist, d.source) : d.source(d.dist)
    h isa SmallHMM && !isempty(y) || return logdensityof(h, y)
    n = length(h.init)
    n == 2 && return forward_score(h, y, Val(2))
    n == 3 && return forward_score(h, y, Val(3))
    n == 4 && return forward_score(h, y, Val(4))
    n == 5 && return forward_score(h, y, Val(5))
    return logdensityof(h, y)
end

# Each edge extends a previous history by one symbol. Parents always
# precede children, so one forward sweep supplies all terminal scores.
function shared_paths(data)
    limit = sum(length, data) ÷ 2
    edges = Dict{Tuple{Int,Int},Int}()
    nodes = Tuple{Int,Int}[]
    ends = Int[]
    for y in data
        parent = 0
        for label in y
            edge = (parent, label)
            parent = get!(edges, edge) do
                push!(nodes, edge)
                length(nodes)
            end
            parent > limit && return nothing
        end
        push!(ends, parent)
    end
    return (; nodes, ends)
end

struct HistoryScore
    value::Float64
end
WrenCore.logdensityof(s::HistoryScore, ::Vector{Int}) = s.value
history_site(h, ::Nothing, i) = streamed(h)
history_site(h, scores, i) = HistoryScore(scores[i])

history_scores(h, template, rows, paths) = nothing
function history_scores(
    h::SmallHMM,
    ::Vector{Vector{Int}},
    rows::AbstractUnitRange{Int},
    paths,
)
    rows isa Union{Base.OneTo{Int},UnitRange{Int}} && rows == eachindex(paths.ends) ||
        return nothing
    h.dists isa Dense{<:Categorical{<:Dense{Float64}}} || return nothing
    n = length(h.init)
    n == 2 && return histories(h, paths, Val(2))
    n == 3 && return histories(h, paths, Val(3))
    n == 4 && return histories(h, paths, Val(4))
    n == 5 && return histories(h, paths, Val(5))
    return nothing
end

function histories(h, paths, n::Val{N}) where {N}
    initial = ntuple(i -> h.init[i], n)
    columns = ntuple(i -> ntuple(j -> h.trans[j, i], n), n)
    emissions = ntuple(i -> h.dists[i], n)
    states = Vector{NTuple{N,Float64}}(undef, length(paths.nodes))
    scores = Vector{Float64}(undef, length(paths.nodes))
    for k in eachindex(paths.nodes)
        parent, label = paths.nodes[k]
        pred = parent == 0 ? initial : predict(states[parent], columns, n)
        current, step = update(pred, emissions, label, n)
        states[k] = current
        scores[k] = parent == 0 ? step : scores[parent]+step
    end
    return scores[paths.ends]
end

@inline function predict(previous, columns, n)
    return ntuple(i -> sum(ntuple(j -> previous[j]*columns[i][j], n)), n)
end

# Preserve the package's per-observation scaling, including zero transition
# probabilities. The likelihood needs only the current filtered probabilities.
@inline function weights(dists, y, n)
    scores = ntuple(i -> logdensityof(dists[i], y), n)
    shift = maximum(scores)
    return ntuple(i -> exp(scores[i] - shift), n), shift
end

@inline function weights(table::Vector, y, n)
    return table[Int(y)]
end

@inline function update(predicted, emissions, y, n)
    factors, shift = weights(emissions, y, n)
    mass = ntuple(i -> predicted[i] * factors[i], n)
    scale = inv(sum(mass))
    return ntuple(i -> mass[i] * scale, n), shift - log(scale)
end

function forward_score(h, y, n)
    init = ntuple(i -> h.init[i], n)
    columns = ntuple(i -> ntuple(j -> h.trans[j, i], n), n)
    # Convert only the emissions used by the filter. Tracked HMMs retain their types.
    all(WrenOpt.convertible, h.dists) || return logdensityof(h, y)
    dists = ntuple(i -> WrenOpt.native_distribution(h.dists[i]), n)
    dists isa Tuple{Vararg{Emission}} || return logdensityof(h, y)
    # Repeated labels have the same normalized emissions within a proposal.
    # Avoid differentiating log(0) for unobserved, impossible labels.
    if dists isa Tuple{Vararg{Categorical}}
        k = length(first(dists).p)
        if k <= length(y) ÷ 2 &&
           all(d -> length(d.p) == k && all(>(0), d.p), dists) &&
           all(v -> isinteger(v) && 1 <= v <= k, y)
            table = [weights(dists, i, n) for i in 1:k]
            return filter_score(init, columns, table, y, n)
        end
    end
    return filter_score(init, columns, dists, y, n)
end

function filter_score(init, columns, dists, y, n)
    current, score = update(init, dists, first(y), n)
    for t in 2:length(y)
        predicted = predict(current, columns, n)
        current, step = update(predicted, dists, y[t], n)
        score += step
    end
    return score
end

end

module WrenOptHiddenMarkovModelsExt

using HiddenMarkovModels: HiddenMarkovModels, AbstractHMM, HMM
using WrenCore: WrenCore, logdensityof
using WrenDists: Normal
using WrenOpt: WrenOpt, Sample, TrackedQuantity, WrenExpr, binding, isexpr

const GaussianHMM = HMM{Vector{Float64},Matrix{Float64},Vector{Normal{Float64,Float64}}}

# A length-aware wrapper can define its own simulation law. Only follow a
# score that does exactly logdensityof(d.field, y), with no other operations.
function forwarded_field(scope, D, y)
    D isa Type && isstructtype(D) && parentmodule(D) === scope.mod || return nothing
    any(t -> t <: AbstractHMM, fieldtypes(D)) || return nothing
    fields = methods(getproperty, Tuple{D,Symbol})
    length(fields) == 1 && first(fields).module === Base || return nothing
    code = WrenOpt.single_body(logdensityof, Tuple{D,typeof(y)})
    code !== nothing && length(code) in (3, 4) || return nothing
    # Julia 1.10 puts the function reference directly in the call.
    i = length(code) - 2
    read, call, ret = code[i], code[i+1], code[i+2]
    isexpr(call, :call, 3) &&
    call.args[2] === Core.SSAValue(i) &&
    call.args[3] === Core.SlotNumber(3) || return nothing
    i == 1 || first(call.args) === Core.SSAValue(1) || return nothing
    f = i == 1 ? first(call.args) : first(code)
    f isa GlobalRef && binding(scope, f) === logdensityof || return nothing
    isexpr(read, :call, 3) &&
    binding(scope, read.args[1]) === getproperty &&
    read.args[2] === Core.SlotNumber(2) || return nothing
    field = read.args[3]
    field isa QuoteNode &&
    field.value isa Symbol &&
    hasfield(D, field.value) &&
    fieldtype(D, field.value) <: AbstractHMM || return nothing
    ret isa Core.ReturnNode && isdefined(ret, :val) && ret.val === Core.SSAValue(i+1) ||
        return nothing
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

function trace_hmm(scope, site, original, parts)
    name = site.lhs
    if site isa Sample
        get(parts.writes, name, 0) == 1 || return site
        y = get(scope.conditioned, name, nothing)
    else
        length(get(parts.users, name, ())) == 1 || return site
        haskey(scope.conditioned, name) && return site
        y = get(scope.args, name, nothing)
    end
    y isa Vector{Float64} && !isempty(y) || return site
    rhs = site.rhs
    if hmm_source(scope, rhs, original, parts)
        D = GaussianHMM
        expr = WrenExpr(:call, Any[streamed, rhs])
    else
        isexpr(rhs, :call) && WrenOpt.simple_argument(rhs) || return site
        D = binding(scope, first(rhs.args))
        field = forwarded_field(scope, D, y)
        field === nothing && return site
        expr = WrenExpr(:call, Any[streamed, rhs, D, field])
    end
    ms = methods(logdensityof, Tuple{GaussianHMM,typeof(y)})
    length(ms) == 1 && first(ms).module === HiddenMarkovModels || return site
    WrenOpt.standard_observation(site, D, y) || return site
    return WrenCore._with_rhs(site, expr)
end

struct ForwardScore{H}
    hmm::H
end

streamed(d) = d
streamed(h::GaussianHMM) = ForwardScore(h)
function streamed(d, D, field)
    d isa D && isdefined(d, field) || return d
    h = getfield(d, field)
    return h isa GaussianHMM ? ForwardScore(h) : d
end

function WrenCore.logdensityof(d::ForwardScore, y::Vector{Float64})
    h = d.hmm
    n = length(h.init)
    n == 2 && return forward_score(h, y, Val(2))
    n == 3 && return forward_score(h, y, Val(3))
    n == 4 && return forward_score(h, y, Val(4))
    n == 5 && return forward_score(h, y, Val(5))
    return logdensityof(h, y)
end

# Preserve the package's per-observation scaling, including zero transition
# probabilities. The likelihood needs only the current filtered probabilities.
@inline function update(predicted, dists, y, n)
    scores = ntuple(i -> logdensityof(dists[i], y), n)
    shift = maximum(scores)
    mass = ntuple(i -> predicted[i] * exp(scores[i] - shift), n)
    scale = inv(sum(mass))
    return ntuple(i -> mass[i] * scale, n), shift - log(scale)
end

function forward_score(h, y, n)
    init = ntuple(i -> h.init[i], n)
    columns = ntuple(i -> ntuple(j -> h.trans[j, i], n), n)
    dists = ntuple(i -> h.dists[i], n)
    current, score = update(init, dists, first(y), n)
    for t in 2:length(y)
        previous = current
        predicted = ntuple(i -> sum(ntuple(j -> previous[j] * columns[i][j], n)), n)
        current, step = update(predicted, dists, y[t], n)
        score += step
    end
    return score
end

end

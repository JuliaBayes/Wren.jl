# A density on a latent array may stay in a marginal model. The recorded
# reads prevent removal of its inputs. A direct sampler must account for it.
latent_observation(stmt, priors) =
    stmt isa IID && stmt.tilde isa Observe && haskey(priors, stmt.tilde.lhs)

# A fixed model argument can switch a whole likelihood on or off. Select
# its branch before building the use lists. Check the switch again after
# scanning the selected code, since a local assignment can rebind the flag.
function inference_sites(model; specialize=false)
    original = original_statements(model)
    switches = Pair{Any,Bool}[]
    if specialize && any(s -> isexpr(s, :if), original)
        scope = Scope(; model.mod, model.args, model.conditioned)
        selected = empty(original)
        for stmt in original
            if !isexpr(stmt, :if)
                push!(selected, stmt)
                continue
            end
            condition = first(stmt.args)
            value = fixed_switch(scope, condition)
            value isa Bool || throw(ArgumentError("expected a fixed likelihood switch"))
            push!(switches, condition => value)
            !value && length(stmt.args) == 2 && continue
            body = stmt.args[value ? 2 : 3]
            isexpr(body, :block) || throw(ArgumentError("unsupported branch"))
            append!(selected, body.args)
        end
        original = selected
    end
    stmts = original
    if any(independent_batch, original)
        stmts = empty(original)
        for stmt in original
            independent_batch(stmt) ? append!(stmts, batch_parts(stmt)) : push!(stmts, stmt)
        end
    end
    scope = analyze(model.mod, model.args, model.conditioned, stmts)
    scope === nothing && throw(ArgumentError("cannot prove the model's dependencies"))
    all(pair -> fixed_switch(scope, first(pair)) === last(pair), switches) ||
        throw(ArgumentError("ambiguous likelihood switch"))
    priors = Dict{Symbol,NamedTuple}()
    data = Dict{Int,NamedTuple}()
    uses = Dict{Symbol,Vector{Int}}()
    definitions = Dict{Symbol,Int}()
    reads = scope.uses
    for (i, stmt) in pairs(stmts)
        stmt isa LineNumberNode && continue
        # Output-only tracks and returns can run after conditional draws.
        if stmt isa ReturnStatement || (stmt isa TrackedQuantity && !stmt.always_evaluated)
            # Ignore output reads when inlining a predictor, but preserve
            # scope.uses for posterior models that still return the predictor.
            if stmt.expr !== :nothing && simple_argument(stmt.expr)
                reads === scope.uses && (reads = copy(reads))
                drop_reads!((; uses=reads), stmt.expr)
            end
        else
            record_uses!(uses, i, syntax(stmt))
        end
        if stmt isa ReturnStatement
            simple_argument(stmt.expr) &&
            !any(s -> !(s isa LineNumberNode), stmts[(i+1):end]) ||
                throw(ArgumentError("expected one final return"))
        elseif stmt isa TrackedQuantity || isexpr(stmt, :(=), 2)
            stmt isa TrackedQuantity ||
                first(stmt.args) isa Symbol ||
                throw(ArgumentError("unsupported assignment"))
            expr = stmt isa TrackedQuantity ? stmt.expr : last(stmt.args)
            simple_argument(expr) || throw(ArgumentError("unsupported assignment"))
            if !(stmt isa TrackedQuantity)
                name = first(stmt.args)
                if scope.writes[name] == 1 && !haskey(scope.args, name)
                    definitions[name] = i
                end
            end
        elseif stmt isa AddLogLikelihood && simple_argument(stmt.expr)
            continue
        elseif specialize && latent_observation(stmt, priors)
            continue
        else
            site = stmt isa IID ? stmt.tilde : stmt
            if site isa Sample &&
               site.lhs isa Symbol &&
               !haskey(scope.conditioned, site.lhs)
                name = site.lhs
                scope.writes[name] == 1 && !haskey(scope.args, name) ||
                    throw(ArgumentError("ambiguous binding for $name"))
                prior = site_call(scope, stmt; inference=true)
                prior === nothing && throw(ArgumentError("unsupported prior for $name"))
                priors[name] = (; prior..., i)
            else
                obs = observation(scope, stmt)
                obs === nothing &&
                    throw(ArgumentError("expected fixed observations over complete sites"))
                data[i] = obs
            end
        end
    end
    filter!(p -> reads[first(p)] == 2, definitions)
    return (; scope, stmts, priors, data, uses, definitions)
end

function uses_of(graph, name, definition)
    return filter(!=(definition), graph.uses[name])
end

# Eliminate each mean before its common variance. A leaf then contributes
# just three scalars, and the variance can be drawn first on reconstruction.
function block_order(priors, names=())
    candidates = isempty(names) ? collect(keys(priors)) : unique(names)
    return sort!(candidates; by=x -> !haskey(priors, x) || priors[x].D !== WD.InverseGamma)
end

function variance_block(graph, name, uses, names)
    (; scope, priors, stmts, data) = graph
    parent = priors[name]
    d = prior_law(scope, parent)
    d isa WD.InverseGamma || return nothing
    children = Sample[]
    factors = Int[]
    evidence = 0.0
    for i in uses
        i > parent.i || return nothing
        haskey(data, i) && continue
        stmt = stmts[i]
        stmt isa Sample && haskey(priors, stmt.lhs) || return nothing
        isempty(names) || stmt.lhs in names || return nothing
        prior = priors[stmt.lhs]
        prior.D === WD.Normal && prior.shape == () || return nothing
        leaf = match_block(graph, stmt.lhs)
        leaf !== nothing && get(leaf, :variance, nothing) === name || return nothing
        push!(children, WrenCore._with_rhs(stmt, leaf.law))
        push!(factors, only(leaf.uses))
        d, term = update(d, leaf.summary)
        evidence += term
    end
    isempty(children) && return nothing
    # Account for any direct observations too. An unmatched reader leaves
    # the variance in the sampler and still permits each leaf reduction.
    covered = Set(factors)
    for i in uses
        haskey(data, i) && !(i in covered) || continue
        summary = scalar_statistics(scope, parent, data[i], nothing)
        summary isa NamedTuple || return nothing
        push!(factors, i)
        d, term = update(d, summary)
        evidence += term
    end
    isfinite(evidence) || return nothing
    return (; law=QuoteNode(d), evidence, uses=factors, children, predictor=nothing)
end

function match_block(graph, name, names=())
    (; scope, stmts, priors, data) = graph
    prior = priors[name]
    uses = uses_of(graph, name, prior.i)
    isempty(uses) && return nothing
    if prior.D === WD.InverseGamma && prior.shape == () && any(i -> !haskey(data, i), uses)
        return variance_block(graph, name, uses, names)
    end
    predictor = nothing
    assigned = nothing
    if length(uses) == 1 && !haskey(data, only(uses))
        predictor = only(uses)
        stmt = stmts[predictor]
        if stmt isa TrackedQuantity
            alias, assigned = stmt.name, syntax(stmt.expr)
        elseif isexpr(stmt, :(=), 2)
            alias, assigned = stmt.args[1], syntax(stmt.args[2])
        else
            return nothing
        end
        prior.i < predictor && scope.writes[alias] == 1 && !haskey(scope.args, alias) ||
            return nothing
        uses = uses_of(graph, alias, predictor)
        length(uses) == 1 && predictor < only(uses) && haskey(data, only(uses)) ||
            return nothing
        obs = data[only(uses)]
        pos = obs.D in (WD.Binomial, WD.NegativeBinomial) ? length(obs.args) : 1
        obs.idx !== nothing &&
        !isempty(obs.args) &&
        obs.args[pos] == :($alias[$(obs.idx)]) || return nothing
        any(
            j -> j != pos && WrenCore.occurs_in_expr(obs.args[j], alias),
            eachindex(obs.args),
        ) && return nothing
    end
    all(i -> haskey(data, i) && i > prior.i, uses) || return nothing
    result = if prior.shape == ()
        if prior.D === WD.Uniform && assigned !== nothing && length(uses)==1
            shift = poisson_intercept(scope, prior, data[only(uses)], assigned, alias)
            shift === nothing || return (; shift..., uses, predictor)
        end
        if prior.D === WD.Normal && assigned === nothing && length(uses) == 1
            pair = mean_variance(scope, prior, data[only(uses)])
            pair === nothing || return (; pair..., uses, predictor)
        end
        scalar_update(scope, prior, ((data[i], assigned) for i in uses))
    elseif prior.D in (WD.Beta, WD.Uniform, WD.Gamma, WD.Exponential, WD.InverseGamma)
        count_block(scope, prior, ((data[i], assigned) for i in uses))
    elseif length(uses) == 1
        vector_update(scope, prior, data[only(uses)], assigned)
    end
    result === nothing && return nothing
    return (; result..., uses, predictor)
end

function observed_value(obs)
    obs.idx === nothing || return OtherStatement(nothing)
    lhs = obs.site.lhs
    return OtherStatement(obs.site isa Sample ? :($lhs = $(QuoteNode(obs.value))) : lhs)
end

"""
    posterior(model::Model) -> Model

Build a Wren model whose prior is the normalized joint posterior at the
current observations. Draw with `parameters(posterior(model), rng)`.
Throw `ArgumentError` if any factor cannot be accounted for exactly.
"""
posterior(model::Model) = posterior_model(model, inference_sites(model))

function posterior_model(model, graph)
    (; stmts, priors, data) = graph
    any(s -> s isa AddLogLikelihood || latent_observation(s, priors), stmts) &&
        throw(ArgumentError("unmatched likelihood term"))
    result = copy(stmts)
    remaining = Set(keys(data))
    for name in block_order(priors)
        prior = priors[name]
        result[prior.i] === stmts[prior.i] || continue
        block = match_block(graph, name)
        if block === nothing
            continue
        elseif haskey(block, :variance)
            throw(ArgumentError("no exact variance posterior for $(block.variance)"))
        elseif haskey(block, :children)
            result[prior.i] = WrenCore._with_rhs(prior.site, block.law)
            for child in block.children
                result[priors[child.lhs].i] = child
            end
        elseif haskey(block, :fit)
            scale = get(priors, block.scale, nothing)
            scale !== nothing &&
            scale.D === WD.PositiveFlat &&
            scale.shape == () &&
            uses_of(graph, block.scale, scale.i) == block.uses ||
                throw(ArgumentError("no exact scale posterior for $(block.scale)"))
            d = residual_scale(block.fit, data[only(block.uses)].y)
            d === nothing && throw(ArgumentError("the scale posterior must be proper"))
            # The scale must be drawn before its conditional coefficients.
            scale_draw = WrenCore._with_rhs(scale.site, QuoteNode(d))
            coefficients = WrenCore._with_rhs(prior.site, block.law)
            if scale.i < prior.i
                result[scale.i] = scale_draw
                result[prior.i] = coefficients
            else
                result[prior.i] = WrenExpr(:block, Any[scale_draw, coefficients])
                result[scale.i] = OtherStatement(nothing)
            end
        else
            block.law isa QuoteNode ||
                throw(ArgumentError("the likelihood for $name also depends on other sites"))
            result[prior.i] = WrenCore._with_rhs(prior.site, block.law)
        end
        # Reconstruct a predictor only if the return or a track needs it.
        if block.predictor !== nothing
            stmt = stmts[block.predictor]
            if isexpr(stmt, :(=), 2) && graph.scope.uses[first(stmt.args)] == 2
                result[block.predictor] = OtherStatement(nothing)
            end
        end
        for i in block.uses
            i in remaining || throw(ArgumentError("overlapping likelihood factors"))
            delete!(remaining, i)
            result[i] = observed_value(data[i])
        end
    end
    isempty(remaining) || throw(ArgumentError("no exact posterior for every observation"))
    for prior in values(priors)
        result[prior.i] === stmts[prior.i] || continue
        prior.D <: Union{WD.Flat,WD.PositiveFlat,WD.TruncatedFlat} &&
            throw(ArgumentError("unresolved flat prior"))
    end
    return inference_model(model, graph.scope, result, :posterior)
end

struct Reconstruction{M,R,C} <: Function
    original::M
    reduced::R
    conditional::C
end

function (r::Reconstruction)(rng, params)
    values = WrenCore.parameters(r.reduced, params)
    return restore(r.original, r.conditional, rng, values)
end

# Reconstruction and independent draws do not differentiate the Gamma
# quantile. Ordinary model evaluation keeps its original source.
struct ConditionalSource{R} <: WrenCore.AbstractLatentSource
    rng::R
end
WrenCore.scope(s::ConditionalSource, ::WrenCore.VarName) = s
WrenCore.get_latent(s::ConditionalSource, vn::WrenCore.VarName, d, name::Val) =
    WrenCore.get_latent(WrenCore.FromPrior(s.rng), vn, d, name)

conditional_source(rng) =
    WD.within_compile() ? WrenCore.FromPrior(rng) : ConditionalSource(rng)

function WrenCore.get_latent(
    s::ConditionalSource,
    vn::WrenCore.VarName,
    d::ResidualScale,
    name::Val,
)
    σ=sqrt(d.scale)/sqrt(proposal_gamma(s.rng, d.shape))
    return WrenCore.TransformedValue(σ, WrenCore.AsOriginal())
end

const ScaleDraw=Union{WD.Gamma{Float64,Float64},WD.InverseGamma{Float64,Float64}}
const NativeShapeLaw=Union{ScaleDraw,WD.Beta{Float64,Float64}}

function conditional_draw(rng, d::ScaleDraw)
    positive_scale(d.α) && positive_scale(d.θ) || return rand(rng, d)
    if d.α<1
        g=log_gamma_draw(rng, d.α)
        return exp(log(d.θ)+(d isa WD.Gamma ? g : -g))
    end
    x=proposal_gamma(rng, d.α)
    return d isa WD.Gamma ? d.θ*x : d.θ/x
end

function conditional_draw(rng, d::WD.Beta)
    WD.checkparams(d) || return rand(rng, d)
    a, b=d.α, d.β
    if min(a, b)<1
        s=sqrt(floatmin(Float64))
        t=log_gamma_draw(rng, a, s)-log_gamma_draw(rng, b, s)
        return WD.logistic(t/s)
    end
    x, y=proposal_gamma(rng, a), proposal_gamma(rng, b)
    return x>y ? inv(1+y/x) : (x/y)/(1+x/y)
end

function conditional_draw(rng, d::WD.Dirichlet)
    WD.checkparams(d) || return rand(rng, d)
    maximum(d.α) > floatmax(Float64)/length(d.α) && return rand(rng, d)
    return mixture_simplex!(rng, copy(d.α))
end
function WrenCore.get_latent(
    s::ConditionalSource,
    vn::WrenCore.VarName,
    d::Union{NativeShapeLaw,WD.Dirichlet{Vector{Float64}}},
    name::Val,
)
    return WrenCore.TransformedValue(conditional_draw(s.rng, d), WrenCore.AsOriginal())
end

function WrenCore.get_latent(
    s::ConditionalSource,
    vn::WrenCore.VarName,
    d::WD.Independent{<:Vector{<:NativeShapeLaw}},
    name::Val,
)
    z=map(law->conditional_draw(s.rng, law), d.components)
    return WrenCore.TransformedValue(z, WrenCore.AsOriginal())
end

function restore(original, conditional, rng, values)
    source = WrenCore.FromValues(values, conditional_source(rng))
    return WrenCore.parameters(conditional, source)
end

"""
    marginalize(model::Model, names::Symbol...) -> (; model, reconstruct)

Integrate out complete conjugate blocks, or just the named sites. The smaller
model scores the remaining parameters and the data, including all constants.
Call `reconstruct(rng, params)` on its parameters to draw the omitted sites
conditionally. Use the original model to evaluate tracked and returned values.
For a FlexiChains `VNChain`, `reconstruct(rng, chain)` returns a new chain with
the original parameters, tracked quantities, return values and scores.
"""
function marginalize(model::Model, names::Symbol...)
    series = series_marginal(model, names)
    series === nothing || return series
    projection = projection_marginal(model, names)
    projection === nothing || return projection
    panel = panel_marginal(model, names)
    panel === nothing || return panel
    profile = profile_marginal(model, names)
    profile === nothing || return profile
    graph = inference_sites(model; specialize=true)
    mixture = mixture_marginal(model, graph, names)
    mixture === nothing || return mixture
    (; stmts, priors, data) = graph
    retained = copy(stmts)
    draws = Sample[]
    blocks = Union{NamedTuple,SharedRegression,GroupedLines}[]
    consumed = Set{Int}()
    eliminated = Set{Symbol}()
    for (i, obs) in data
        if line_block!(graph, i, obs, names, retained, draws, blocks, eliminated) ||
           regression_block!(graph, i, obs, names, retained, blocks, eliminated)
            push!(consumed, i)
        end
    end
    for name in block_order(priors, names)
        name in eliminated && continue
        haskey(priors, name) || throw(ArgumentError("unknown latent site $name"))
        prior = priors[name]
        block = match_block(graph, name, names)
        if block === nothing || !isdisjoint(block.uses, consumed)
            isempty(names) && continue
            throw(ArgumentError("cannot integrate out $name"))
        end
        push!(draws, WrenCore._with_rhs(prior.site, block.law))
        retained[prior.i] = OtherStatement(nothing)
        for child in get(block, :children, ())
            push!(draws, child)
            push!(eliminated, child.lhs)
            retained[priors[child.lhs].i] = OtherStatement(nothing)
        end
        if block.predictor !== nothing
            retained[block.predictor] = get(block, :replacement, OtherStatement(nothing))
        end
        for i in block.uses
            push!(consumed, i)
            # The marginal model returns nothing. Only a conditioned sample
            # can introduce a binding needed by a later statement.
            obs = data[i]
            retained[i] =
                obs.site isa Observe ? OtherStatement(nothing) : observed_value(obs)
        end
        lastsite = last(block.uses)
        evidence = block.evidence isa Number ? QuoteNode(block.evidence) : block.evidence
        term = AddLogLikelihood(data[lastsite].site.name, evidence)
        retained[lastsite] = WrenExpr(:block, Any[retained[lastsite], term])
    end
    isempty(draws) &&
        isempty(blocks) &&
        throw(ArgumentError("no conjugate site to integrate out"))
    for (name, y) in graph.scope.observed
        y === nothing && continue
        uses = graph.uses[name]
        if all(i -> i in consumed, Iterators.drop(uses, 1))
            retained[first(uses)] = OtherStatement(nothing)
        end
    end
    filter!(
        s -> !(s isa ReturnStatement || (s isa TrackedQuantity && !s.always_evaluated)),
        retained,
    )
    reduced =
        inference_model(model, graph.scope, [retained; ReturnStatement(nothing)], :marginal)
    conditional =
        isempty(draws) ? nothing :
        inference_model(
            model,
            graph.scope,
            [retained; draws; ReturnStatement(nothing)],
            :conditional,
        )
    isempty(blocks) || (conditional = RegressionConditional(conditional, Tuple(blocks)))
    return reconstruction(model, reduced, conditional)
end

function reconstruction(model, reduced, conditional)
    # Reuse the original evaluator even when the input drops constants.
    original =
        model.evaluation_fn.rgf isa PreparedEvaluator ? WrenCore.condition(model, (;)) :
        model
    reconstruct = Reconstruction(original, reduced, conditional)
    return (; model=reduced, reconstruct)
end

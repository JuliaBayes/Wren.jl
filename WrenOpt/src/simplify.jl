const TOTAL_MAPS = (exp, expm1, abs, abs2, tanh, WD.logistic, -)
const ROW_MAPS = (TOTAL_MAPS..., log, log1p, sqrt, sin, cos)

# Feed each increment directly to Julia's pairwise scan. A running sum
# in a scalar loop can change the trajectory returned by the model.
function prefix_broadcast(f, a, b)
    expr = Base.broadcasted(f, a, b)
    if !WD.within_compile() &&
       a isa Union{Float64,StridedVector{Float64}} &&
       b isa Union{Float64,StridedVector{Float64}} &&
       (a isa AbstractVector || b isa AbstractVector)
        return cumsum(Effects(expr))
    end
    return cumsum(Base.materialize(expr))
end

function valid_input(f, x)
    isfinite(x) || return false
    f === log && return x > 0
    f === log1p && return x > -1
    f === sqrt && return x >= 0
    return true
end

# Preserve domain errors at evaluation time. Reject custom array dispatch
# even if the corresponding scalar operation is pure.
function fixed_transform(f, x, dotted)
    x isa Array{<:Union{Float32,Float64}} && !isempty(x) || return nothing
    f in ROW_MAPS && all(v -> valid_input(f, v), x) || return nothing
    dotted && !ordinary_broadcast(f, x, eltype(x)) && return nothing
    return map(f, x)
end

# A fused broadcast evaluates even a scalar dotted subexpression once per
# element. Remove the dot for total scalar functions. A fixed array transform
# can be cached inside a larger broadcast, which still makes a fresh result.
function hoist_broadcast(scope, x, nested=false)
    if unary_broadcast(x)
        f = binding(scope, first(x.args))
        f in ROW_MAPS || return x
        input = only(x.args[2].args)
        if nested
            data = fixed_transform(f, fixed(scope, input), true)
            data === nothing || return QuoteNode(data)
        end
        arg = hoist_broadcast(scope, input, true)
        if f in TOTAL_MAPS && scalar_input(scope, arg)
            return :($f($(syntax(arg))))
        end
        return arg === input ? x : Expr(:., first(x.args), Expr(:tuple, syntax(arg)))
    elseif isexpr(x, :call, 3) && first(x.args) in (:.+, :.-, :.*, :./)
        op, a, b = x.args
        left = hoist_broadcast(scope, a, true)
        right = hoist_broadcast(scope, b, true)
        if scalar_input(scope, left) && scalar_input(scope, right)
            f = binding(scope, Symbol(chop(String(op); head=1, tail=0)))
            return :($f($(syntax(left)), $(syntax(right))))
        end
        return a === left && b === right ? x : Expr(:call, op, syntax(left), syntax(right))
    end
    return x
end

function scalar_input(scope, x)
    isexpr(x, :call) || return parameter_shape(scope, x) == ()
    f = first(x.args)
    op = f isa Function ? f : binding(scope, f)
    op in TOTAL_MAPS || op in (+, *, /) || return false
    return all(a -> scalar_input(scope, a), Iterators.drop(x.args, 1))
end

# A pointwise transform needs one evaluation per distinct row of fixed
# inputs. Keep the original shape and order for all its consumers.
function map_input!(columns, scope, x)
    if isexpr(x, :call, 3)
        op, a, b = x.args
        if binding(scope, op) === (^)
            return parameter_shape(scope, a) == () && b isa Int
        end
        if op in (:.+, :.-, :.*, :./)
            return map_input!(columns, scope, a) && map_input!(columns, scope, b)
        end
    end
    scalar_input(scope, x) && return true
    x isa Symbol && fixed(scope, x) isa Union{Vector,Matrix} || return false
    x in columns || push!(columns, x)
    return true
end

# A column containing one unit selects one column of the left operand.
# In a cumulative sum, an empty column repeats the preceding level.
function fixed_selection(scope, expr, cumulative)
    if cumulative
        kw = expr.args[2]
        isexpr(kw, :parameters, 1) &&
        isexpr(only(kw.args), :kw, 2) &&
        only(kw.args).args == Any[:dims, 2] || return nothing
        expr = last(expr.args)
        calls(scope, expr, *, 2) || return nothing
    end
    _, A, C = expr.args
    data = fixed(scope, C)
    # Short, dense products often beat a gather. A scan saves another
    # full-sized temporary, so it pays at smaller widths.
    data isa Matrix{Float64} &&
    size(data, 1) >= (cumulative ? 4 : 16) &&
    size(data, 2) >= size(data, 1) || return nothing
    if isexpr(A, Symbol("'"), 1)
        simple_argument(only(A.args)) || return nothing
    else
        simple_argument(A) && parameter_shape(scope, A) != () || return nothing
    end
    columns = selection_columns(data, cumulative)
    columns === nothing && return nothing
    return :($selected_product($(syntax(A)), $C, $(QuoteNode(columns)), $cumulative))
end

function selection_columns(data, cumulative; allow_empty=false)
    columns = Vector{Int}(undef, size(data, 2))
    level = 0
    for j in axes(data, 2)
        row = 0
        for i in axes(data, 1)
            # A compressed matrix must reproduce the sign of each entry.
            data[i, j] === 0.0 && continue
            isone(data[i, j]) && iszero(row) || return nothing
            row = i
        end
        if cumulative
            if !iszero(row)
                level += 1
                row == level || return nothing
            end
            columns[j] = level
        else
            iszero(row) && !allow_empty && return nothing
            columns[j] = row
        end
    end
    cumulative && level != size(data, 1) && return nothing
    return columns
end

function selected_product(A, C, columns, cumulative)
    if !WD.within_compile() && A isa AbstractMatrix && size(A, 2) == size(C, 1)
        if A isa StridedMatrix{Float64} && all(selectable, A)
            if cumulative
                levels = cumsum(A; dims=2)
                return [iszero(j) ? 0.0 : levels[i, j] for i in axes(A, 1), j in columns]
            end
            return A[:, columns]
        elseif !cumulative &&
               A isa Union{Adjoint{Float64,<:Vector},Transpose{Float64,<:Vector}} &&
               all(selectable, parent(A))
            v = parent(A)[columns]
            return A isa Adjoint ? adjoint(v) : transpose(v)
        end
    end
    product = A * C
    return cumulative ? cumsum(product; dims=2) : product
end

selectable(x) = isfinite(x) && x !== -0.0

# Each occupied bit proves that at least one key is distinct. Collisions
# can only send us to the exact table. A short first pass keeps a small
# alphabet from paying for a bitmap proportional to the data.
function too_many_values(key, data, limit)
    limit>=1024 || return false
    for target in (512, limit)
        seen=falses(nextpow(2, 2target))
        mask=UInt(length(seen)-1)
        for x in Iterators.take(data, 2target)
            i=Int(hash(key(x)) & mask)+1
            @inbounds seen[i]=true
        end
        count(seen)>target || return false
    end
    return true
end

function distinct_values(data; counted=false, key=identity, limit=length(data)÷2)
    too_many_values(key, data, limit) && return nothing
    indices = Dict{eltype(data),Int}()
    values = eltype(data)[]
    restore = counted ? Int[] : Array{Int}(undef, size(data))
    for (i, x) in enumerate(data)
        j=get!(indices, key(x), length(values)+1)
        if j>length(values)
            j>limit && return nothing
            push!(values, x)
            counted && push!(restore, 0)
        end
        if counted
            restore[j]+=1
        else
            restore[i]=j
        end
    end
    return values, restore
end

function repeated_map(scope, x; summed=nothing, nested=false)
    f = binding(scope, first(x.args))
    f in (exp, expm1, tanh, sin, cos, WD.logistic) || return x
    input = only(x.args[2].args)
    columns = Symbol[]
    map_input!(columns, scope, input) && !isempty(columns) || return x
    data=map(name->fixed(scope, name), columns)
    isempty(first(data)) && return x
    # Singleton expansion can produce rows that a zip would never see.
    all(v->size(v)==size(first(data)), data) || return x
    single=length(data)==1
    table = distinct_values(single ? first(data) : zip(data...); counted=summed!==nothing)
    table === nothing && return x
    values, restore = table
    inputs=Dict{Symbol,Any}()
    for (i, name) in pairs(columns)
        column=single ? values : getindex.(values, i)
        # A shared derivative multiplies the row weight by the covariate
        # before cancellation. Leave extreme covariates in their original order.
        T=eltype(column)
        T <: AbstractFloat && any(x->abs(x)>sqrt(floatmax(T)), column) && return x
        inputs[name]=nested ? table_input(column) : QuoteNode(column)
    end
    reduced = replace_columns(syntax(input), inputs)
    if summed!==nothing
        mapped=:($f.($reduced))
        summed===identity || (mapped=:($summed.($mapped)))
        return :($(sum)($mapped .* $(QuoteNode(restore))))
    end
    nested && return :($gather_input($f.($reduced), $(QuoteNode(restore))))
    return :($f.($reduced)[$(QuoteNode(restore))])
end

# The enclosing broadcast produces a fresh array. Index the distinct values
# directly on the CPU, where a full gather would allocate a second result.
gather_input(x, indices) = WD.within_compile() ? x[indices] : view(x, indices)
# Use fixed-size storage only for intermediate tables. The surrounding
# broadcast or reduction determines the public result type.
function table_input(values)
    length(values) <= 16 || return QuoteNode(values)
    return :($small_table($(QuoteNode(values)), $(Val(length(values)))))
end
small_table(x, width) = WD.within_compile() ? x : SVector(ntuple(i -> x[i], width))

# Reordering a sum can change a comparison or an integer conversion. Only
# simplify sums in arithmetic that feeds the log likelihood directly.
function simplify_penalty(scope, x)
    isexpr(x, :call) || return x
    f = binding(scope, first(x.args))
    if f === sum
        reduced = zero_mixture_sum(scope, x)
        reduced === nothing || return reduced
        reduced = survival_sum(scope, x)
        reduced === nothing || return reduced
        # A fixed inner map can expose the next one, then a summary of the
        # entire sum. Revisit only this reduction. Each fold removes an
        # operation, and a successful reduction is terminal.
        while isexpr(x, :call) && binding(scope, first(x.args)) === sum
            reduced = reduce_residuals(scope, x)
            reduced === x || return reduced
            folded = fold_data(scope, x)
            folded === x && break
            x = folded
        end
        return x
    end
    f in (+, -, *, /) || return x
    args = Any[x.args...]
    for i in 2:(f===(/) ? min(2, length(args)) : length(args))
        args[i] = simplify_penalty(scope, args[i])
    end
    all(i -> args[i] === x.args[i], eachindex(args)) && return x
    return WrenExpr(:call, args)
end

# A zero count has probability (1-w) + w*(1-p)^n in a mixture with a
# structural zero. The sampler also needs to check which rows use it.
function zero_mixture(scope, x)
    calls(scope, x, sum, 1) || return nothing
    expr=last(x.args)
    isexpr(expr, :., 2) && isexpr(last(expr.args), :tuple, 2) || return nothing
    binding(scope, first(expr.args))===parentmodule(WD.log1pexp).logaddexp || return nothing
    a, b=last(expr.args).args
    isexpr(a, :call, 3) && first(a.args)===:.- && binding(scope, :-)===(-) || return nothing
    _, prior, loss=a.args
    calls(scope, prior, log, 1) && calls(scope, b, log1p, 1) || return nothing
    w=last(prior.args)
    w isa Symbol && calls_on(scope, last(b.args), (-), w) || return nothing
    n=1
    if isexpr(loss, :call, 3) && first(loss.args)===:.*
        binding(scope, :*)===(*) || return nothing
        _, n, loss=loss.args
    end
    unary_broadcast(loss) && binding(scope, first(loss.args))===WD.log1pexp ||
        return nothing
    data=only(loss.args[2].args)
    if isexpr(data, :ref, 2)
        η, rows=data.args
        rows isa Symbol && fixed(scope, rows) isa Vector{Int} || return nothing
    else
        η, rows=data, nothing
    end
    η isa Symbol || return nothing
    return (; w, n, η, rows)
end

function zero_mixture_sum(scope, x)
    mix=zero_mixture(scope, x)
    mix===nothing && return nothing
    (; w, n, η, rows)=mix
    trials=fixed(scope, n)
    trials isa Int && 1<=trials<=16 || return nothing
    return :($zero_mixture_score($w, $η, $rows, $(QuoteNode(Val(trials)))))
end

# Use the original expression for boundary weights and traced inputs.
function zero_mixture_score(w, η, rows, ::Val{N}) where {N}
    if WD.within_compile() || !(w isa Float64 && η isa StridedVector{Float64} && 0<w<1)
        data=rows===nothing ? η : η[rows]
        logaddexp=parentmodule(WD.log1pexp).logaddexp
        return sum(logaddexp.(log(w) .- N .* WD.log1pexp.(data), log1p(-w)))
    end
    # A block accumulates 1/prod(P) - 1, where P is the probability
    # of one zero. Each P is at least 1-w >= 2^-53, so the reciprocal
    # stays below 2^849 even with sixteen factors.
    idx=rows===nothing ? eachindex(η) : rows
    score=0.0
    for start in 1:16:length(idx)
        t=0.0
        for j in start:min(start+15, length(idx))
            x=η[idx[j]]
            e=exp(ifelse(x>0, -x, x))
            q=ifelse(x>0, e, 1.0)/(1+e)
            p=ifelse(x>0, 1.0, e)/(1+e)
            # Keep 1-q^N accurate when q rounds to one. When q^N is
            # small, differentiating 1-q^N directly avoids cancellation.
            miss, hit=q, p
            for _ in 2:N
                hit+=p*miss
                miss*=q
            end
            hit=ifelse(miss<0.5, 1.0-miss, hit)
            t=(t+w*hit)/((1-w)+w*miss)
        end
        score-=log1p(t)
    end
    return score
end

# A row at risk contributes log(rate) only for an event, but always
# contributes its exposure. Keep censored rows in the exposure total.
function survival_sum(scope, x, alias=nothing)
    length(x.args) == 2 || return nothing
    expr = last(x.args)
    if unary_broadcast(expr) && binding(scope, first(expr.args)) === log
        alias === nothing || return nothing
        return risk_sum(scope, only(expr.args[2].args))
    end
    isexpr(expr, :call, 3) && first(expr.args) === :.- || return nothing
    binding(scope, :*) === (*) && binding(scope, :-) === (-) || return nothing
    _, hit, integral = expr.args
    all(a -> isexpr(a, :call, 3) && first(a.args) === :.*, (hit, integral)) ||
        return nothing
    _, event, link = hit.args
    flags = fixed(scope, event)
    flags isa Union{Vector{Int},Vector{Float64},BitVector,Vector{Bool}} &&
    length(flags) > 1 &&
    all(d -> iszero(d) || isone(d), flags) || return nothing
    _, a, b = integral.args
    if calls(scope, link, log, 1)
        rate = last(link.args)
        alias === nothing && rate isa Symbol && parameter_shape(scope, rate) == () ||
            return nothing
        lograte = false
        hazard, duration = a === rate ? (a, b) : (b, a)
        hazard === rate || return nothing
    else
        hazard, duration = unary_broadcast(a) ? (a, b) : (b, a)
        unary_broadcast(hazard) &&
        binding(scope, first(hazard.args)) === exp &&
        isequal(syntax(only(hazard.args[2].args)), syntax(link)) || return nothing
        lograte = true
        alias === nothing || link === first(alias.args) || return nothing
        rate = alias === nothing ? link : last(alias.args)
    end
    time = fixed(scope, duration)
    if isexpr(duration, :call, 3) && first(duration.args) === :.-
        stop, start = fixed(scope, duration.args[2]), fixed(scope, duration.args[3])
        stop isa Vector{Float64} &&
        start isa Vector{Float64} &&
        axes(stop) == axes(start) || return nothing
        time = stop .- start
    end
    time isa Vector{Float64} &&
    length(time) == length(flags) &&
    all(>(0), time) &&
    isfinite(sum(time)) || return nothing
    if rate isa Symbol && parameter_shape(scope, rate) == ()
        alias === nothing || return nothing
        n, t = QuoteNode(sum(flags)), QuoteNode(sum(time))
        return lograte ? :($n * $rate - $t * $exp($rate)) : :($n * $log($rate) - $t * $rate)
    end
    lograte && isexpr(rate, :ref, 2) || return nothing
    name, key = rate.args
    group = fixed(scope, key)
    shape = parameter_shape(scope, name)
    shape isa Tuple{Int} &&
    group isa Vector{Int} &&
    length(group) == length(flags) &&
    all(i -> 1 <= i <= only(shape), group) || return nothing
    cells = group_statistics(group) do rows
        (; events=sum(view(flags, rows)), exposure=sum(view(time, rows)))
    end
    cells === nothing && return nothing
    stats = (; cells.labels, columns(cells.stats)...)
    return :($exposure_score($name, $(QuoteNode(stats))))
end

function exposure_score(a, s)
    if WD.within_compile()
        rates = a[s.labels]
        return sum(s.events .* rates .- s.exposure .* exp.(rates))
    end
    return sum(eachindex(s.labels)) do j
        η = a[s.labels[j]]
        s.events[j]*η - s.exposure[j]*exp(η)
    end
end

# Tied events in a Cox likelihood can share the same risk set.
function risk_sum(scope, product)
    calls(scope, product, *, 2) || return nothing
    _, data, hazard = product.args
    unary_broadcast(hazard) && binding(scope, first(hazard.args)) === exp || return nothing
    a = only(hazard.args[2].args)
    R = fixed(scope, data)
    R isa Matrix{Float64} && a isa Symbol && parameter_shape(scope, a) == (size(R, 2),) ||
        return nothing
    all(x -> iszero(x) || isone(x), R) || return nothing
    plan = nested_risks(R)
    if plan !== nothing && (length(plan.ends) > 16 || 2 * length(plan.ends) > size(R, 1))
        return :($risk_scan($a, $(QuoteNode(plan))))
    end
    sets = group_statistics(rows -> (; n=length(rows)), eachrow(R))
    sets === nothing && return nothing
    risk = QuoteNode(stack(sets.labels; dims=1))
    counts = QuoteNode(getproperty.(sets.stats, :n))
    return :($sum($counts .* $log.($risk * $exp.($a))))
end

# If the sets are nested, the most frequent columns must come first.
# Prove that every row is a prefix in this order before discarding R.
function nested_risks(R)
    m, n = size(R)
    min(m, n) >= 3 || return nothing
    order = sortperm(vec(sum(R; dims=1)); rev=true)
    lengths = zeros(Int, m)
    for (j, col) in pairs(order), i in axes(R, 1)
        iszero(R[i, col]) && continue
        lengths[i] == j-1 || return nothing
        lengths[i] = j
    end
    any(iszero, lengths) && return nothing
    counts = zeros(Int, n)
    for k in lengths
        counts[k] += 1
    end
    ends = findall(!iszero, counts)
    length(ends) >= 3 || return nothing
    return (; order, ends, counts=counts[ends])
end

function risk_scan(η, s)
    axes(η) == axes(s.order) || throw(DimensionMismatch("risk matrix and hazards disagree"))
    if !WD.within_compile()
        total = value = zero(promote_type(Float64, eltype(η)))
        k = 1
        for (i, col) in pairs(s.order)
            rate = exp(η[col])
            i > first(s.ends) && !isfinite(rate) && return oftype(value, NaN)
            total += rate
            if k <= length(s.ends) && i == s.ends[k]
                value += s.counts[k] * log(total)
                k += 1
            end
        end
        return value
    end
    rates = exp.(η[s.order]) .* 1.0
    # A nonfinite hazard excluded from even one row gives 0 * Inf or
    # 0 * NaN in the original matrix product. Keep that domain boundary.
    valid = all(isfinite, rates[(first(s.ends)+1):end])
    totals = cumsum(rates)
    value = sum(log.(totals[s.ends]) .* s.counts)
    return ifelse(valid, value, oftype(value, NaN))
end

# Follow the array operand of each affine broadcast. A scalar on the left of
# subtraction reverses the order, so the largest exponent can start at the
# smallest observation. Only replay the operations on the summary, in order.
function affine_sum(scope, f, input)
    isexpr(input, :call, 3) || return nothing
    steps = Tuple{Symbol,Bool,Any}[]
    reversed = false
    while isexpr(input, :call, 3)
        op, a, b = input.args
        op in (:.+, :.-) || (f !== exp && op in (:.*, :./)) || return nothing
        left = parameter_shape(scope, a) == ()
        input, t = left ? (b, a) : (a, b)
        left || parameter_shape(scope, t) == () || return nothing
        value = fixed(scope, t)
        value isa Real && !isfinite(value) && return nothing
        if op === :./
            # A zero divisor can change a mixture of Inf and NaN to Inf.
            !left && value isa Real && !iszero(value) || return nothing
        end
        reversed ⊻= left && op === :.-
        push!(steps, (op, left, t))
        scope.aggressive || break
    end
    data = fixed(scope, input)
    data isa Array{Float64} && length(data) > 1 || return nothing
    # Pass summaries through the evaluator's data slots. New observations
    # of the same type can then reuse the compiled scalar expression.
    if f === exp
        lo, hi = extrema(data)
        isfinite(lo) && isfinite(hi) || return nothing
        center = QuoteNode(reversed ? lo : hi)
        mass = reversed ? sum(v -> exp(lo - v), data) : sum(v -> exp(v - hi), data)
    else
        s = centered_moments(data; mean_only=f === identity)
        s === nothing && return nothing
        center = QuoteNode(s.origin)
        offset = QuoteNode(reversed ? -s.offset : s.offset)
        f === abs2 && (spread = QuoteNode(sqrt(s.ss)))
    end
    for (op, left, t) in Iterators.reverse(steps)
        if op in (:.+, :.-)
            shift = op === :.+ ? (+) : (-)
            center = left ? :($shift($t, $center)) : :($shift($center, $t))
        else
            scale = op === :.* ? (*) : (/)
            center = :($scale($center, $t))
            offset = :($scale($offset, $t))
            f === abs2 && (spread = :($scale($spread, $t)))
        end
    end
    f === exp && return :($(*)($(QuoteNode(mass)), $(exp)($center)))
    n = QuoteNode(s.n)
    μ = :($(+)($center, $offset))
    f === identity && return :($(*)($n, $μ))
    return :($(+)($(*)($n, $(abs2)($μ)), $(abs2)($spread)))
end

# Factor a scalar out of a whole reduction. The result can feed a product
# with a parameter, so even here the reduced sum must keep its fixed part.
function factored_sum(scope, f, input)
    isexpr(input, :call, 3) || return nothing
    op, a, b = input.args
    op in (:.*, :./) || return nothing
    left = parameter_shape(scope, a) == ()
    data, t = left ? (fixed(scope, b), a) : (fixed(scope, a), b)
    data isa Array{Float64} && length(data) > 1 && parameter_shape(scope, t) == () ||
        return nothing
    if f === log
        all(positive_scale, data) || return nothing
        base = QuoteNode(sum(log, data))
        term = :($(*)($(QuoteNode(length(data))), $(log)($(*)($t, 1.0))))
        op === :.* && return :($(+)($base, $term))
        return left ? :($(-)($term, $base)) : :($(-)($base, $term))
    end
    left && op === :./ && return nothing
    # A zero observation divided by zero gives NaN even if the remaining
    # entries have nonzero norm. Leave that case to the original expression.
    f in (abs, abs2) && all(x -> isfinite(x) && !iszero(x), data) || return nothing
    total = f === abs2 ? norm(data) : sum(abs, data)
    isfinite(total) || return nothing
    scale = op === :.* ? (*) : (/)
    return :($f($scale($(QuoteNode(total)), $t)))
end

# Both spellings occur under a reduction, including square powers.
function magnitude(scope, x)
    if unary_broadcast(x)
        f = binding(scope, first(x.args))
        (f === abs || f === abs2) && return (f, only(x.args[2].args))
    elseif isexpr(x, :call, 3) && first(x.args) === :.^ && last(x.args) === 2
        return (abs2, x.args[2])
    end
    return nothing
end

function reduce_residuals(scope, expr)
    if length(expr.args) == 3 && binding(scope, expr.args[2]) in (abs, abs2)
        f = binding(scope, expr.args[2])
        residual = last(expr.args)
    elseif length(expr.args) == 2
        square = last(expr.args)
        power = magnitude(scope, square)
        if power !== nothing
            f, residual = power
        elseif unary_broadcast(square)
            op = binding(scope, first(square.args))
            input = only(square.args[2].args)
            if scope.aggressive && op === log
                factored = factored_sum(scope, log, input)
                factored === nothing || return factored
            elseif op === exp
                shifted = affine_sum(scope, exp, input)
                shifted === nothing || return shifted
            end
            reduced = repeated_map(scope, square; summed=identity)
            return reduced === square ? expr : reduced
        elseif isexpr(square, :call, 3)
            op, a, b = square.args
            if scope.aggressive &&
               (op in (:.+, :.-) || isexpr(a, :call) || isexpr(b, :call))
                return something(affine_sum(scope, identity, square), expr)
            end
            op in (:./, :.*) || return expr
            data = fixed(scope, a)
            data isa Array{Float64} &&
            length(data) > 1 &&
            parameter_shape(scope, b) == () || return expr
            # Positive waiting times have no cancellation or 0/0 at zero scale.
            all(>(0), data) || return expr
            total = sum(data)
            isfinite(total) || return expr
            scale = op === :./ ? (/) : (*)
            return :($scale($(QuoteNode(total)), $b))
        else
            return expr
        end
    else
        return expr
    end
    # abs(abs(x)), abs2(abs(x)) and abs(abs2(x)) each remove one map.
    # Keep both squares in abs2(abs2(x)). Commit only if the resulting
    # reduction proves that the underlying array is numeric.
    while true
        power = magnitude(scope, residual)
        power === nothing && break
        g, inner = power
        f === abs2 && g === abs2 && break
        f === abs && (f = g)
        residual = inner
    end
    if unary_broadcast(residual)
        reduced=repeated_map(scope, residual; summed=f)
        return reduced===residual ? expr : reduced
    end
    if scope.aggressive && isexpr(residual, :call, 3)
        factored = factored_sum(scope, f, residual)
        factored === nothing || return factored
        if f === abs2 && (
            first(residual.args) === :.+ ||
            isexpr(residual.args[2], :call) ||
            isexpr(residual.args[3], :call)
        )
            summary = affine_sum(scope, f, residual)
            summary === nothing || return summary
        end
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
    # The original subtraction precedes division and can overflow in Float32.
    data isa Array{Float32} && maximum(abs, data)>floatmax(Float32)/2 && return expr
    return :($residual_sum($(QuoteNode(stats)), $μ, $scale, $name))
end

@inline function residual_sum(s, μ::Number, scale::Number, data)
    T = promote_type(typeof(s.z), typeof(μ), typeof(scale))
    location = convert(promote_type(typeof(s.z), typeof(μ)), μ)
    δ = (location - s.origin) - s.offset
    return WD.select(
        iszero(scale) | (s.z isa Float32 && abs(location)>floatmax(Float32)/2),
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
    if length(expr.args) == 3 && op === :.^ && last(expr.args) === 2
        return numeric_shape(scope, shapes, expr.args[2])
    end
    if length(expr.args) == 3 && (op in (:.+, :.-, :.*, :./) || f in (+, -, *))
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
    if length(expr.args) == 2 && f === (-)
        return numeric_shape(scope, shapes, last(expr.args))
    end
    if length(expr.args) == 2 && f in (abs, abs2, exp, expm1, tanh)
        return numeric_shape(scope, shapes, last(expr.args)) == () ? () : nothing
    end
    if (f === sum && length(expr.args) in (2, 3)) ||
       (length(expr.args) == 2 && f in (prod, length, minimum, maximum))
        shape = numeric_shape(scope, shapes, last(expr.args))
        (shape === nothing || isempty(shape)) && return nothing
        f in (minimum, maximum) && any(iszero, shape) && return nothing
        return ()
    end
    return nothing
end

# Look through single-use numeric temporaries only for a successful reduction.
# The producer and consumer keep their original statements for other accumulators.
function expand_inputs(x, definitions, stmts, used, before)
    if x isa Symbol
        i = get(definitions, x, before)
        i < before || return x
        push!(used, i)
        # A caller requesting the tracked value still needs all its inputs.
        stmts[i] isa TrackedQuantity && return stmts[i].expr
        return expand_inputs(last(stmts[i].args), definitions, stmts, used, i)
    end
    x isa Union{Expr,WrenExpr} && x.head in (:call, :., :tuple) || return x
    args = map(a -> expand_inputs(a, definitions, stmts, used, before), x.args)
    all(i -> args[i] === x.args[i], eachindex(args)) && return x
    return WrenExpr(x.head, args)
end

function fuse_penalty!(scope, stmts, definitions, stmt, i, previous)
    # A gathered log rate occurs twice in the same sum. Remove the
    # binding only after checking both reads and all indices.
    if previous !== nothing &&
       isexpr(stmts[previous], :(=), 2) &&
       calls(scope, stmt.expr, sum, 1)
        alias = stmts[previous]
        name = first(alias.args)
        if name isa Symbol &&
           get(scope.writes, name, 0) == 1 &&
           !haskey(scope.args, name) &&
           get(scope.uses, name, 0) == 3 &&
           isexpr(last(alias.args), :ref, 2)
            score = survival_sum(scope, stmt.expr, alias)
            if score !== nothing
                stmts[previous] = OtherStatement(nothing)
                stmts[i] = AddLogLikelihood(stmt.name, score)
                return
            end
        end
    end
    isempty(definitions) && return
    used = Int[]
    expr = expand_inputs(stmt.expr, definitions, stmts, used, i)
    isempty(used) && return
    reduced = simplify_penalty(scope, expr)
    reduced === expr && return
    stmts[i] = AddLogLikelihood(stmt.name, fold_data(scope, reduced))
    for j in used
        prior=stmts[j]
        stmts[j] = prior isa TrackedQuantity ? lazy_track(prior) : OtherStatement(nothing)
    end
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
    definitions = Dict{Symbol,Int}()
    any(s -> isexpr(s, :(=)) || (s isa TrackedQuantity && s.always_evaluated), stmts) ||
        return definitions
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
        if stmt isa TrackedQuantity && stmt.always_evaluated
            name=stmt.name
            scope.writes[name]==1 &&
            !haskey(scope.args, name) &&
            get(scope.uses, name, 0)==1 || continue
            j=findnext(is_statement, stmts, i+1)
            j!==nothing && stmts[j] isa AddLogLikelihood || continue
            WrenCore.occurs_in_expr(syntax(stmts[j].expr), name) || continue
            numeric_shape(scope, shapes, stmt.expr)===nothing || (definitions[name]=i)
            continue
        end
        isexpr(stmt, :(=), 2) || continue
        name, rhs = stmt.args
        name isa Symbol || continue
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
    final = findlast(is_statement, stmts)
    for i in Iterators.reverse(candidates)
        name, rhs = stmts[i].args
        scope.uses[name] == 2 && (definitions[name] = i)
        i != final && scope.uses[name] == 1 || continue
        drop_reads!(scope, rhs)
        stmts[i] = OtherStatement(nothing)
    end
    return definitions
end

# WrenOpt

WrenOpt is a graph-based model optimizer for Wren. It computes fixed parts of a likelihood once and reuses them at each proposal.

```julia
using WrenOpt
fast = optimize_model(model)
```

Apply conditioning first. Use `fast` anywhere you use the original model.
If no rule applies, `optimize_model` returns the input unchanged.

| Goal                                       | Call                                                                         | What changes                              |
|:------------------------------------------ |:---------------------------------------------------------------------------- |:----------------------------------------- |
| Evaluate the same model many times         | [`optimize_model(model)`](#one-likelihood-two-ways)                          | The work per evaluation                   |
| Sample the same posterior                  | [`optimize_model(model; aggressive=true)`](#when-only-density-ratios-matter) | Scores and sampler coordinates can change |
| Draw directly from a known joint posterior | [`posterior(model)`](#draw-directly-from-a-posterior)                        | The distribution of the draws             |
| Integrate out selected parameters          | [`marginalize(model, :θ)`](#integrate-out-part-of-a-model)                   | The parameter vector and the density      |

The last two calls require a [supported relationship](#which-relationships-can-wrenopt-use) between the prior and the observations.

## One likelihood, two ways

To try the package from the repository root, activate a temporary environment and develop the local packages.

```julia
using Pkg
Pkg.activate(; temp=true)
Pkg.develop([Pkg.PackageSpec(path=p) for p in ("WrenCore", "WrenDists", "Wren", "WrenOpt")])

using Random, Wren, Wren.Dists, WrenOpt

@wren function measurements(y)
    μ ~ Normal()
    σ ~ Exponential()
    @observe @iid y ~ Normal(μ, σ)
end

model = measurements(randn(Xoshiro(42), 100_000))
fast = optimize_model(model)
point = VarNamedTuple(μ=0.25, σ=1.5)
@assert loglikelihood(fast, point) ≈ loglikelihood(model, point)
@bmodel model
@bmodel fast
```

Suppose the readings are 2, 4 and 6. At each new mean `μ`, a loop computes three squared distances.
The readings have mean 4 and their squared distances from 4 sum to 8. We can reuse that work.

```math
(2-\mu)^2 + (4-\mu)^2 + (6-\mu)^2 = 8 + 3(4-\mu)^2.
```

In general, the cross term vanishes because the deviations from the sample mean sum to zero.
For any number of readings, the count, mean and centered sum of squares suffice.

```math
\sum_i (y_i - \mu)^2 = \sum_i (y_i - \bar y)^2 + n(\bar y - \mu)^2.
```

WrenOpt computes the quantities on the right that depend only on `y` once.
It centers the data relative to the first reading to retain small differences between large values.
The score still includes the full Normal normalization, including `-n * log(σ)`.

Why keep the data-dependent constants too? A likelihood for the sample mean and the sum of squares
can give the same posterior while assigning a different log density to the summaries.
Callers of `loglikelihood(fast, point)` expect the density of the original readings.

## When only density ratios matter

```julia
kernel = optimize_model(model; aggressive=true)
full = optimize_model(kernel)
```

At the same **named parameter values**, the log density of `kernel` can differ from the original by an additive constant.
That constant must be independent of **every** parameter. The sampler can also use [different coordinates](#noncentered-group-effects).
Use the default for absolute scores, model comparison and evidence. Keep one mode throughout a run.

For the readings above, suppose the scale is fixed at 2. The Normal log likelihood becomes

```math
-3\log(2\sqrt{2\pi}) - 8/8 - 3(4-\mu)^2/8.
```

Only the last term changes with `μ`. WrenOpt can skip the entire pass that computes the residual sum of squares.
In `measurements` above, the model samples `σ`. Both the residual term and the normalization then depend on `σ` and must stay.

The same distinction applies to counts. A binomial coefficient with fixed trials and observed successes can disappear.
A negative binomial coefficient with sampled dispersion must stay.
Even a literal `@addloglikelihood 1.0` can matter if an earlier return depends on a parameter.
WrenOpt keeps constants when control flow can skip a term or copying conditioned arrays can select the original statements.
An impossible observation, such as a positive count at zero exposure, still has zero probability.

Aggressive mode also reorders arithmetic in explicit likelihood terms. For positive fixed `x` and a positive scalar `s`,
`sum(log.(x .* s))` becomes `sum(log, x) + length(x) * log(s)`.
If a parameter multiplies that expression, even the first sum matters.
For nonzero fixed entries, `sum(abs2, x ./ s)` can use `abs2(norm(x) / s)`.
These rewrites change where rounding, underflow and overflow occur. They can save a pass over the data per proposal.
Dropping a coefficient that the default already precomputes mainly saves setup time.

Both `posterior` and `marginalize` read the original statements and retain the normalizers required for exact inference.

### Noncentered group effects

Suppose a model samples a positive scale `τ` and a vector of effects.

```julia
μ ~ Normal()
τ ~ Exponential()
@iid a ~ Normal(μ, τ) size=J
```

In the original coordinates, a small `τ` forces all `a[j]` close to `μ`.
In aggressive mode, [the coordinate map](src/coordinates.jl) can give the sampler
`z[j] = (a[j] - μ) / τ`. Each `z[j]` has a standard Normal prior.
The model still sees `a[j] = μ + τ * z[j]`.

The inverse map adds `J * log(τ)` to the log density. This cancels the scale
term in the prior. Forgetting this Jacobian would change the posterior for `τ`.
The gradient now differentiates with respect to `z`, including the effects of
`μ` and `τ` on every observation.

**Do not reuse a raw vector across modes.** Transfer a point through its named values.

```julia
original = VecModel(model, nothing)
optimized = VecModel(optimize_model(model; aggressive=true), nothing)
point = parameters(original, original.sample)
z = vector_parameters(optimized, point)
restored = parameters(optimized, z)
```

The rule needs an unobserved, one-dimensional group and a sampled scalar scale
with known positive support. Fixed scales and already standardized groups keep
their coordinates. Conditioning on arrays also disables the coordinate change.
Weak observations can favor noncentering. Strong observations can favor the
original coordinates. Compare effective samples per second on your model.

### Indexed Normal draws

The same change of variables applies when the mean is the previous state.

```julia
h = zeros(n)
h[1] ~ Normal(0.0, σ)
for i in 2:n
    h[i] ~ Normal(h[i-1], σ)
end
```

By default, the sampler still sees `h`. For native score and gradient calls,
WrenOpt checks that Wren maps these sites to consecutive scalar entries in the
parameter vector. It can then read one block, restore the states and compute
the common Normal normalization once. The same rule works for a shared mean.
It does not depend on the observation model.

With `aggressive=true` and a sampled positive scale, the sampler sees
`z[1] = h[1] / σ` and `z[i] = (h[i] - h[i-1]) / σ`. Restoring each state
only needs the preceding state and the current increment. The Jacobian is
triangular with diagonal `σ`, so its log determinant is `n * log(σ)`.
This gives the same target as independent standard Normal increments and
`h = cumsum(σ .* z)`. The model still records and returns `h` in its original units.

The block calculation requires a local `Vector{Float64}`, a unit range and
one draw per iteration. Other layouts and Reactant use the scalar sites.
They use the same coordinate map when noncentering applies.

## Which calculations can disappear?

A model can convert fixed observations before scoring them.

```julia
to_celsius(x) = (x - 32) * (5 / 9)

@wren function thermometer(f)
    μ ~ Normal(666.0, 5.0)
    σ ~ Exponential()
    y = to_celsius.(f)
    for i in eachindex(y)
        @observe y[i] ~ Normal(μ, σ)
    end
end

raw = thermometer([1227.2, 1227.2, 1232.6])
fast = optimize_model(raw)
point = VarNamedTuple(μ=665.0, σ=1.0)
@assert loglikelihood(fast, point) ≈ loglikelihood(raw, point)
```

The loop only needs `y` to score the observations. WrenOpt converts the readings during setup,
computes the same Normal summary and removes the conversion from repeated scoring.
This works for ordinary elementwise functions on fixed numeric arrays when Julia can establish
that the scalar call is deterministic, has no side effects and cannot throw.
A calibration that depends on a sampled parameter must run at every proposal.

The model's return value matters. Replacing the loop with a final `@observe @iid y ~ Normal(μ, σ)`
also **returns the converted array**. WrenOpt can summarize the likelihood, but it keeps the
conversion to produce a fresh array. If the intended result is `nothing`, write `return nothing`
after the observation. The optimizer can then remove the conversion too.

## How the rewrite works

 1. [Analysis](src/analysis.jl) records assignments and reads before resolving names. A local variable named `Normal` can hide the distribution constructor.
 2. [Matching](src/rewrite.jl) checks which observations a loop visits and which distribution parameters it shares. A loop over a subset needs its own calculation.
 3. [Summarization](src/statistics.jl) separates data preparation from the score at a new parameter value. [Pruning](src/simplify.jl) removes work only when its result is unused and its removal is safe.
 4. [Evaluation](src/WrenOpt.jl) lets WrenCore generate its usual evaluator. A custom accumulator can request individual observations. The evaluator keeps the original statements for that case and for changes in conditioning.

The optimized model keeps the arguments, sites, tracked quantities and return values.
The default also keeps the sampler coordinates and absolute scores.
The private evaluator type can change. Floating-point reductions can differ in their last digits.
The [model tests](test/runtests.jl) compare values and gradients at matching points.
For noncentered effects, they differentiate the original model composed with the inverse map and its Jacobian.

A model that passes the initial scan needs no separate graph traversal.
Otherwise WrenOpt connects statements that share a binding or potentially aliased data.
It follows those edges from unsupported statements and optimizes the independent regions.
For example, a model
can return a string label and call a helper on a sampled mean. Neither prevents
WrenOpt from summarizing a separate vector of readings. If the helper receives
the vector itself, it might change those readings. WrenOpt leaves that calculation
and its aliases alone. A macro with hidden dependencies can still prevent the
whole rewrite. Exact inference requires all factors to be accounted for.

### Can WrenOpt see inside a custom likelihood?

The model graph contains a call to a distribution constructor. The arithmetic
can live in a separate `logdensityof` method. For example, a density for a
vector of LogNormal observations might contain the following sum.

```julia
sum(@. -0.5 * abs2((log(y) - μ) / σ) - log(y) - log(σ) - 0.9189385332046727)
```

With fixed observations, `log(y)` depends only on the data. A scalar
`log(σ)` changes once per proposal. The squared residual changes on every row.
The [tracer](src/trace.jl) separates those three costs. The native evaluator
can accumulate the terms directly and skip allocating a vector of scores.

At setup WrenOpt reads Julia's lowered code for a single method. It follows
field reads, arithmetic and a short list of functions through a broadcast
and a final sum. A scalar comparison can choose between two such returns.
An early `return -Inf` can guard the support. The test stays live at each
proposal. Unknown calls, ambiguous dispatch and branches that rejoin in
the middle of a calculation keep the original method.

This rule covers direct observations and conditioned arrays inside nested
`@wren` submodels. For example, a model can sample a panel that samples a
sensor model with a conditioned vector of readings. WrenOpt follows the
conditioning through both calls. It stops at recursive calls and skips
observations that may share storage. The constructors still run. A submodel
uses the prepared code only when its evaluator matches the inspected definition.

The density rule requires dense `Float64` data and distribution fields that
are scalars or arrays of the same shape. Reactant uses the original density,
so that method must already support device tracing. After editing a method,
call `optimize_model` on the original model again.

### How does WrenOpt choose a calculation?

WrenOpt rewrites a likelihood sum until no local rule applies. For example,
the following steps all happen during one call to `optimize_model`.

```julia
sum(abs, abs2.(abs.(y .- μ)))
sum(abs2, abs.(y .- μ))
sum(abs2, y .- μ)
```

A square is nonnegative, and squaring a real difference removes its sign.
The last line needs only the count, mean and centered sum of squares of `y`.
Two successive squares would give a fourth power, so that rule stops.

A fixed input can expose another rule too. In `sum(exp.(abs.(log.(x)) .- t))`,
folding the logarithms exposes the absolute values, then the common shift.
Only one exponential remains per proposal. Each step removes an operation.
WrenOpt leaves unrelated statements and their summaries alone. It never needs
to build a graph of all equivalent expressions.

A fixed Boolean argument can also guard a regression, as in `if !prior_only`.
WrenOpt keeps the condition and optimizes the active branch. A skipped branch
can contain data that would fail a dimension check.

When a proposal decides the branch, WrenOpt can prepare both likelihoods.
For example, consider observations with a scale that depends on the sign of a latent mean.

```julia
if μ > 0
    @observe @iid y ~ Normal(μ, 2.0)
else
    @observe @iid y ~ Normal(μ, 0.5)
end
return μ
```

The same count, mean and residual sum of squares work on either side of zero.
The [branch rule](src/rewrite.jl) can select the scale with `ifelse` and score
one summary. This also lets Reactant trace the comparison. The rule requires
two fixed scalar alternatives and a shared likelihood whose return value is unused.

For distinct observation blocks, the native evaluator keeps the `if` and runs
only the selected block. The two paths can have different normalizing constants.
Dropping those constants would change the posterior odds across the threshold.
WrenOpt keeps them even with `aggressive=true`. The branch rule leaves changes
to the set of latent variables alone.

For small binary regressions, a [fixed-size dot product](src/predictors.jl)
avoids allocating both the predictor and its reverse-mode derivative.
For larger designs, matrix multiplication usually makes better use of contiguous data.
When most entries are zero, WrenOpt can store the signed design in sparse
columns. This also reduces the work in the transpose product during differentiation.
Building the sparse copy costs time at setup.
For [Gaussian regression](src/regression.jl), the size **after QR** matters.
Even a large data set can leave a small triangular product.
Reactant uses array operations in both cases. These rules use dimensions known
at setup. They never time user code.

For a categorical likelihood that reads column `j` of `A * B`, only the entry
for the observed outcome matters. WrenOpt counts how often each entry occurs.
When the inner dimension is small, it groups these counts by column. The native
loop can then reuse one column of `B` across several dot products.

### What if every observation has a different scale?

Suppose a regression predicts a different log scale for every measurement.
The [log-scale rules](src/log_scales.jl) recognize both `exp(h[i])` inside a
loop and a single-use vector `σ = exp.(h)` immediately before it. For a fixed
location, WrenOpt can subtract the location once. At each proposal it scores
the standardized residuals and subtracts the log scales.

A stochastic volatility model can use a Student's t likelihood with a fixed
location `μ`, shared degrees of freedom `ν` and daily scales `exp.(h)`.
The states can come from individual draws or from `cumsum(s .* steps)`.
Each day contributes a term involving

```math
\log\left(1+\frac{(y_i-\mu)^2}{\nu\exp(2h_i)}\right)
=\operatorname{softplus}\left(2\log|y_i-\mu|-\log\nu-2h_i\right).
```

WrenOpt stores the log residuals once. A zero residual contributes zero to this term.
The score still includes the scale term `-sum(h)` and the normalization that depends on `ν`.
After a range check, the native evaluator can accumulate the steps and score
each day in one loop. It keeps the original sample sites. A caller that returns
the scales still gets the full vector. The native rule uses `Float64` and keeps
the original calculation for extreme scales. Reactant uses Wren's batched
density or broadcasts the scalar density for an inline scale.

Binary logistic regression uses the same softplus function. In both cases the
native loop can share one logarithm across 32 observations. It separates the
positive part of each argument so every factor in the product lies between 1 and 2.

Gamma and InverseGamma use a related rule. With positive observations and
a shared shape `α`, let `r = log(y[i]) - h[i]` for Gamma. Reverse the sign
for InverseGamma. Each row contributes `α * r - exp(r) - loggamma(α) - log(y[i])`.
The data logarithms are fixed and the normalizer is common to all rows.
Keeping the subtraction inside each row helps preserve small score differences
when the shape is large.

### What runs once?

Consider a Poisson model with log rate `exp(t) * log(x[i])`, where `x` contains
fixed positive predictors and `t` is sampled.

  - During setup WrenOpt computes the logarithms of the predictors.
  - At each proposal it computes `exp(t)` once.
  - Each row still needs a multiplication and a Poisson log density.

The native loop reads the predictor one element at a time. Reactant can broadcast
the computation. The same split works inside a fused broadcast such as
`tanh.(log.(x) .+ exp.(t .+ 0.5))`. The outer expression still creates a fresh array.
An invalid logarithm stays in the model so that setup does not raise an error early.

With multiple Julia threads WrenOpt can prepare large independent summaries in
parallel. Workers read fixed observations and write separate results. The order
of each reduction and of the model statements stays the same. Use
`optimize_model(model; threaded=false)` to run setup serially. Neither choice
adds threads to model evaluation.

The [native evaluator](src/evaluator.jl) takes the summaries as a private input.
Each live model definition keeps its last evaluator for each mode. New data can
reuse that code when the generated statements match. For example, changing
`variance` in `Normal(μ, sqrt(variance))` supplies a new scale to the same code.
WrenOpt computes fresh summaries from the original model. A different rewrite
can require new code.

**Treat input data as read-only.** Rebuild from the original model after changing data, conditioning or a conversion function.
The optimized model retains its inputs. Setup can allocate temporary arrays and new data can trigger compilation.

Time setup separately from repeated calls. If setup costs 5 ms and each gradient saves 10 µs,
it takes 500 calls to recover the setup cost. Benchmark the backend and data sizes you use.
Enzyme and Reactant see the same model rewrite. Device transfers and other parts of the model
can still dominate the time for a gradient.

## Supported likelihoods

| Fixed observations                                        | Work done once                                               |
|:--------------------------------------------------------- |:------------------------------------------------------------ |
| Normal, HalfNormal, LogNormal                             | Centered moments and the log transform term where needed     |
| Bernoulli, Binomial, their logit forms, Geometric         | Successes, failures and any binomial coefficients            |
| Poisson, PoissonLog                                       | Total count and log likelihood at the empirical rate         |
| NegativeBinomial with fixed dispersion                    | Total count and log beta terms                               |
| NegativeBinomial with unknown dispersion                  | Counts at or above each threshold or a histogram             |
| Gamma, InverseGamma, NegativeBinomial with row shapes     | Total shape, data or reciprocal sum and row constants        |
| Exponential, Gamma, InverseGamma, fixed-shape Weibull     | For scales `θ * e[i]`, summarize `y ./ e` and its Jacobian   |
| Weibull with fixed shape                                  | Sum of logs and scaled powers                                |
| Laplace                                                   | Sum of distances for a fixed center, sorted data otherwise   |
| Categorical, HalfCauchy, HalfTDist                        | Frequencies of repeated values                               |
| Cauchy, Logistic, TDist                                   | Frequencies of values or distances from a fixed center       |
| Exponential, Gamma, InverseGamma, Beta, Uniform           | Sums, log sums, reciprocal sums or bounds                    |
| Flat, PositiveFlat, TruncatedFlat                         | Endpoints of the sample                                      |
| Dirichlet, Multinomial                                    | Log sums or counts per category and constant terms           |
| MvNormalScale                                             | QR factor of the centered observations and a constant column |
| Repeated group labels such as `μ[group[i]]`               | Separate summaries for the distinct labels                   |
| Repeated means, logits and log rates                      | One summary per distinct combination of fixed inputs         |
| Normal means with known observation scales                | Sum of log scales                                            |
| Shared Normal mean with unequal known errors              | Precision-weighted mean and residual                         |
| Poisson rates with exposures or log offsets               | Total exposure, count and score at the fitted rate per group |
| Shared binomial probability or logit                      | Success and failure totals with each original coefficient    |
| Binomial counts and varying log rates                     | Binomial coefficients and Poisson corrections                |
| Binary logistic regression                                | Sign each design row using its observed outcome              |
| Categorical probabilities from a matrix product           | Count observed pairs and group them by column                |
| Absolute and squared residual sums in `@addloglikelihood` | Sorted distances or centered moments                         |
| Gaussian regression with a fixed tall matrix              | Centered QR factorization when there is an intercept         |
| Grouped Gaussian lines or shared slopes                   | Group means and a projection of the centered data            |
| Balanced crossed Gaussian effects                         | Row and column means and the remaining residual norm         |

For varying log scales, WrenOpt uses the following rules.

| Likelihood                                                          | Work done once                               |
|:------------------------------------------------------------------- |:-------------------------------------------- |
| TDist, Cauchy and zero-centered HalfCauchy                          | Log absolute residuals at a fixed location   |
| Normal, Laplace, Logistic, Exponential and zero-centered HalfNormal | Residuals at a fixed location                |
| LogNormal                                                           | Log observations, residuals and log Jacobian |
| Gamma and InverseGamma with a shared shape                          | Log observations                             |

### Custom exponential families

For independent observations with a shared parameter, an exponential family has log likelihood

```math
\sum_i \log h(y_i) + \eta(\theta)^\top \sum_i T(y_i) - n A(\theta).
```

WrenOpt can compute both sums once. Each evaluation then needs only the natural parameters
`η` and the log normalizer `A`. The default keeps the first sum to recover the log density of the original data.
Aggressive mode can omit it after checking support.

For example, a Rayleigh distribution with positive scale `s` has density
`x * exp(-x² / (2s²)) / s²` for positive `x`. Given a distribution type
`Rayleigh` with a `scale` field, define one method.

```julia
function WrenOpt.exponential_family(::Type{<:Rayleigh})
    return (;
        statistics=x -> x > 0 ? (log(x), abs2(x)) : nothing,
        canonical=d -> (2 * log(d.scale), -inv(2 * abs2(d.scale))),
    )
end
```

`statistics(x)` returns `(logh, T₁, …)`. Return `nothing` for a row that needs the original likelihood.
`canonical(d)` returns `(A, η₁, …)` in the same order. See the [complete example](test/runtests.jl).
Use pure functions and a distribution whose support stays fixed as its parameters change.
Choose floating-point statistics that preserve the result type and stay accurate after summation.
For example, a raw sum of squares can lose small differences between large readings.
The built-in Normal rule uses centered moments for that reason.

Some rows can also share just one parameter. For `Gamma(r[i], θ)`, the part that depends on
`θ` is `-sum(r) * log(θ) - sum(y) / θ`. WrenOpt keeps each row's log gamma term.
For a known positive scale multiplier `e[i]`, it scores `y[i] / e[i]` at the common scale
and subtracts `sum(log, e)` for the Jacobian.

Division reverses both operations. For example, an Exponential waiting time with rate
`r * e[i]` has scale `inv(r * e[i])`. The joint log likelihood is

```math
n \log r - r \sum_i e_i y_i + \sum_i \log e_i.
```

Only the total time at risk and the log exposure sum depend on the data.
For a Gamma prior on `r`, the total time at risk adds to the prior rate.
The same calculation works for an InverseGamma prior on `t` with scale `t / e[i]`.

## Supported model forms

WrenOpt reads Wren's model statements. It recognizes WrenDists observations in
`@iid`, explicit `iid` calls and single-site loops over all rows, including `@batch`.
It also precomputes simple reductions such as `maximum(group)` over fixed inputs.
It leaves calls with unknown effects and possible mutations alone.

Wren evaluates an `@batch` one site at a time. When the body contains only simple
indexed observations, each site can use its own rule. For example, a Poisson site
can share a rate while a Binomial site has a different trial count on every row.
The original batch stays available to accumulators that need the individual observations.

The fallback can affect Julia's type inference. A comprehension for a scale such
as `e[i] * s` can capture the sampled `s` in a box shared with the optimized branch.
WrenOpt binds the sample locally in the fallback so Julia can infer the score type.

Even when every row needs a separate score, a loop can share work.
In `Normal(μ[i], exp(t) * sqrt(sum(abs2, offsets)))`, WrenOpt sums the squared offsets
at setup and computes the scale once per evaluation. For simple loops with one observation
and directly indexed vectors, Reactant can broadcast the scalar density across rows.
This keeps the scalar distribution's rules for numeric types and support.

### Counts with different probabilities

For `NegativeBinomial(r, p[i])`, each row can have its own probability.
The count `k` contributes the following term when it is positive.

```math
\log\Gamma(k+r) - \log\Gamma(r) - \log\Gamma(k+1)
+ r \log p_i + k \log(1-p_i).
```

WrenOpt stores the log factorials and evaluates `loggamma(r)` once per proposal.
For a zero count only `r * log(p[i])` remains, even if `p[i] == 1`.
Keeping that cancellation local prevents a long series of zeros from accumulating rounding error.

A loop can read `p` directly or compute it from a mean vector with
`p = r ./ (r .+ μ)`. A single conditioned `independent(NegativeBinomial.(r, p))`
can also use the native rule. Large shapes or counts retain WrenDists' log-beta
calculation. For Reactant use the `@batch` form, which avoids allocating an array
of distribution objects.

### Gaussian regression and groups

The regression rule recognizes `Normal(a + b*x[i], σ)` and the corresponding broadcast predictor.
It can also compute a fixed column such as `log.(x)` or `sqrt.(x)` before factoring the design.
It also recognizes `μ = X * β` with an optional scalar broadcast intercept.
The next loop must use `μ[i]` as the Normal mean with a shared scale.
Returning `μ` keeps the full predictor. A tracked predictor can wait until the caller requests it.
Float32 designs keep the original product
because rounding the triangular factor can overwhelm a small residual.
With integer covariates, WrenOpt checks the slope precision at evaluation time.
It preserves the original arithmetic for Float32 slopes.
With an intercept, WrenOpt centers the design and response before QR and adjusts the
intercept inside the likelihood. The caller still supplies the original coefficients.

A conditional Gaussian AR(p) model fits this rule. In the following loop
the first `p` observations supply the history. Only later rows contribute to the score.

```julia
for t in (p+1):length(y)
    μ = a
    for k in 1:p
        μ += β[k] * y[t-k]
    end
    @observe y[t] ~ Normal(μ, σ)
end
```

WrenOpt builds the lag matrix once when there are enough rows to justify QR.
Differencing a fixed series first gives the same opportunity for the AR part of an ARIMA model.

A fitted moving-average coefficient changes the past innovations at each proposal.
For recurrences such as `x[t] = a + b * (y[t-1] - x[t-1])`, WrenOpt can instead
score each row as it computes the new state. This also works for a changing scale, as in GARCH.
The rule needs a local vector, one initial value, a single previous state and a single observation loop.
Returning the path or reading a second lag keeps the vector.

Known measurement errors can vary by row. For standard deviations `σ * e[i]`,
WrenOpt divides each centered design row, intercept column and response by `e[i]`
before QR. This gives the squared residuals their inverse variance weights.
The score also subtracts `sum(log, e)` for the Normal normalization.
For LogNormal regression, WrenOpt fits the log observations and subtracts
`sum(log, y)` to retain the density of the original observations.

For `μ = a[group] .+ b[group] .* x`, WrenOpt centers both variables within each group
and projects the centered response onto the centered covariate. Each group contributes
three squared residuals for the mean, slope and remaining variation. Either coefficient
can be shared. Constant covariates contribute no slope residual. The same rule applies
to `Normal(a[g[i]] + b[g[i]] * x[i], σ)` inside a loop.

For an intercept per group, WrenOpt combines the within-group residuals into
one norm when all groups share the same noise scale. A native score can read
a tracked effect such as `a = μ .+ τ .* z` one element at a time.
Requesting the tracked quantity still returns the full array.

With several shared slopes, write `μ = a[g] .+ X * β` or
`μ = a[g] .+ β[1] .* x .+ β[2] .* z`. Subtracting each group's means removes
its intercept from the deviations. One QR factor of the centered columns and
response then serves every group. Only the group means still need the intercepts.

```math
\sum_i (y_i - a_{g_i} - x_i^\top\beta)^2
= \left\|R[\beta;-1]\right\|^2
+ \sum_g n_g (\bar y_g - a_g - \bar x_g^\top\beta)^2.
```

This rule uses a tall design with consecutive group labels starting at 1.
It requires at least twice as many rows as groups.
It preserves the original parameters in both centered and noncentered models.

For `μ = a[g] .+ b[h]`, WrenOpt checks the number of observations in every pair of groups.
If all pairs occur equally often, the centered effects are orthogonal.
The score then needs one sum over each set of effects and the fixed residual norm.
The public parameters and their priors stay in the original coordinates.

### Count models

For `Poisson(λ[g[i]] * e[i])`, each group needs just the total count and total exposure
to compute the terms that depend on its rate. WrenOpt also keeps the log likelihood at
the fitted rate. This preserves the probability of the individual counts given their sum.
With `PoissonLog(η[g[i]] + offset[i])`, the total exposure is a sum of exponentials.
Subtracting the largest offset before exponentiation avoids overflow.

For `NegativeBinomial(r, p)` with unknown `r`, the coefficient for a count `k` is
the product of `1 + (r - 1) / j` for `j = 1:k`. Each factor occurs once per count
at least as large as `j`. For counts 0, 2 and 3, the first two factors each occur twice
and the third occurs once. WrenOpt stores those frequencies. It computes the first
log factor as `log(r)` to retain small values of `r`. Sparse counts can use a histogram
so one large observation does not determine the size of the summary.

### Vector observations and repeated predictors

For vector observations, give `@iid` the dimensions of the batch.
For example, `@observe @iid Y ~ Dirichlet(α) size=size(Y, 2)` uses one draw per column.
WrenOpt checks each column before forming the summaries. It keeps the original
Multinomial score for Float32 probabilities to preserve rounding of log factorials.

For `η = a[g] .+ b .* x`, two rows share a predictor whenever both `g` and `x` agree.
WrenOpt can evaluate one Normal mean, Bernoulli or binomial logit, or Poisson log rate
per distinct pair. For `η = X * β`, it compares whole rows of the fixed Float64 design.
For logits and log rates, the same grouping works with `a[g[i]] + b*x[i]` inside the loop.
It keeps the full predictor when another calculation needs it.

For example, suppose two rows with the same logit record 1 success in 2 trials
and 2 in 4. Their joint mass is `12p³(1-p)³`. Pooling the trials into one binomial
would give `20p³(1-p)³`. WrenOpt sums the successes and failures but keeps the
original coefficients, so the log likelihood includes the correct constant.

Grouping requires at least twice as many rows as distinct predictors.
For logits and log rates with more than 128 rows, WrenOpt skips the search if
the first 128 inputs are distinct. This saves setup time for continuous covariates
but can miss repeats later in the data. The ordinary row scores still apply.

For `P = A * B` followed by `Categorical(P[:, group[i]])`, each observation selects one
entry of `P`. WrenOpt computes one dot product per distinct entry and weights its log
by the number of occurrences. This avoids building the full probability matrix.
The rule needs known matrix sizes and valid indices.

In a topic model, this groups repeated word and document pairs while the topic
probabilities remain free to change. A different rule applies to a growing partition.
For `Categorical(vcat(counts[1:k], α) ./ total)`, WrenOpt can read the chosen
weight directly from a local count vector. A draw can still visit all the categories.
The next observation sees the updated counts. No partition survives across evaluations.
Keep this expression visible in the model for the rule to match.

With a different Poisson log rate `η` for every row, the total count no longer suffices.
Each observation `k` contributes `k * η - exp(η) - log(k!)`. Only the last term depends
on the count alone. WrenOpt can compute it once and keep the original predictor for tracking.
Near the mode of a large count, two large terms nearly cancel. WrenOpt uses the direct formula
only for Float64 when the rounding error from that subtraction stays small.
Otherwise it keeps WrenDists' calculation around the mode.

For `BernoulliLogit`, a zero contributes `-log1pexp(η)` and a one contributes
`-log1pexp(-η)`. WrenOpt folds these signs into a fixed Float64 design and applies
the same signs to an optional scalar intercept.

### Small Gaussian factors

Probabilistic PCA often predicts a matrix with `fit = W * Z .+ μ`.
When only a Normal likelihood reads the prediction, the native score can use each
entry as soon as it computes it. It reuses one column of `Z` at a time.
The rule handles one or two factors. Larger products keep matrix multiplication,
which was faster in the measured reverse pass despite allocating the prediction.

A linear kernel can give a covariance `V = X' * X + d * I`.
Suppose `X` has `k` rows and `n` columns, with `k` much smaller than `n`.
When an iid `MvNormalScale` observation alone uses `cholesky(Symmetric(V)).L`,
WrenOpt can factor a `k × k` matrix. Write the covariance inside `Symmetric` so the product is visible.
Set `A = X / sqrt(d)` and `R = (Y .- μ) / sqrt(d)`. Then

```math
F = I + AA^\top, \qquad B = F^{-1}AR, \qquad
\log|V| = n\log d + \log|F|.
```

The squared distance is `sum(abs2, R - A' * B) + sum(abs2, B)`.
Computing the residual directly avoids subtracting two large squared norms.
The native rule needs a fixed positive shift large enough to resolve in Float64.
On Reactant, up to eight factors can use the equivalent least squares problem.
Stack the identity below `A'` and zeros below `R`. Project each column out of
the remaining columns and responses. The squared column lengths supply the
determinant factors. This avoids differentiating a Cholesky factorization.

### Fixed selection matrices

Suppose column `j` of `C` has a single one in row `i`. Column `j` of `A * C`
then copies column `i` of `A`. With a fixed selection matrix, the native
evaluator can gather columns directly. This also covers a row of normalized
weights such as `(w ./ sum(w))' * C`. A small dense product can still be faster.

If a submodel uses `C` only for its dimensions and one such product, WrenOpt
stores one index per column. Zero denotes an empty column. For example,
`@iid effects ~ Normal() size=(2, size(C, 1))` gives two effects per group.
The product `effects * C` can read them directly from the sampler vector.
Repeated columns contribute to the same gradient entry.

The public model still takes the original matrix. If a custom multiplication
method needs a dense matrix, WrenOpt reconstructs it from the indices.

For `cumsum(steps * C; dims=2)`, an empty column means that the level stays
the same. If each step occurs once in order, WrenOpt computes the cumulative
levels on the short sequence and indexes them by time. It keeps the initial
zero and all repeated levels. A weighted event or a different step order
keeps the original accumulation.

### Delays and recurrences

Suppose a report arrives zero, one or two days after an event with
probabilities `[0.2, 0.3, 0.4]`. The remaining probability falls outside
the modeled window. For events on the last three days, the shares visible
by the end are `[0.9, 0.5, 0.2]`. The last day includes only same-day reports.

With ComposableRecurrences loaded, the [recurrence rules](ext/WrenOptRecurrencesExt.jl)
recognize `Convolution(p)'(ones(rows, days))` and compute those shares from
one cumulative sum. They retain the order of the additions and the missing
tail mass. For a single independent stratum, `growth` can solve the scalar
equation and return its rate in the original one-element vector.

With CensoredDistributions and Distributions loaded, the [delay rule](ext/WrenOptDelaysExt.jl)
uses each shared boundary once in `delay_masses(d, n)`. It keeps the uniform
offset within a day and the original binning. It applies to `Float64` Gamma,
LogNormal, Weibull and Exponential delays with the default unit width.
When EpiAwareADTools loads, the [Gamma rule](ext/WrenOptGammaExt.jl) also
reuses the partial first moment at each boundary.

These packages are optional. The rules apply automatically to native Julia
evaluations. Reactant traces the original operators. Each [extension test](test/extensions)
runs on its own CI runner with a fresh Julia environment.

### Symmetry

Suppose two teams play two series. The first team wins one game out of three at home.
The other team wins one out of five when their roles reverse. With a logit
`θ[home[i]] - θ[away[i]]`, reversing the teams negates the logit.
Both rows can use the same probability if we also swap wins and losses.
The first team then has five wins and three losses. The coefficient remains
`binomial(3, 1) * binomial(5, 1) = 15`, since each row records a separate result.
For Normal differences, reversing the pair instead negates the observed difference.
An added home advantage would break the symmetry.

Cauchy, Logistic and Student's t densities also have reflection symmetry.
For a fixed center of 2, the observations −1 and 5 can share one density evaluation.
WrenOpt uses an actual observation from each group. When the center can move,
it groups only identical observations.

### Explicit likelihood terms and repeated calculations

The same centered identity simplifies `@addloglikelihood -sum(abs2, y .- μ) / 2`.
An expression such as `sum(abs2, y .- X * β)` can use the same QR factor as a Normal regression.
For absolute deviations, two binary searches locate the observations below, at and above
the current location. Ties use the original absolute value. Traced arrays use a direct reduction.
These rules apply directly to likelihood arithmetic. A rounded sum used as a bound or
converted to an integer could change the model's support.

When a fixed array contains repeated values, a transform such as `exp.(-0.5 .* distances ./ ρ^2)`
can evaluate each distinct distance once. WrenOpt restores the original shape and order.
For a sum that contributes directly to the likelihood, it can instead weight each result by its frequency.

Even distinct inputs can share work in `sum(exp.(x .+ a))`. With fixed `x` and scalar `a`,
WrenOpt stores `m = maximum(x)` and `sum(exp.(x .- m))`. Each evaluation multiplies
that sum by `exp(m + a)`. Subtracting the maximum keeps the fixed terms bounded by one.

With `aggressive=true`, a chain of scalar shifts can share this calculation.
For `sum(exp.(a .- (x .+ b)))`, subtracting the array reverses its order.
WrenOpt starts at the minimum of `x` and computes `sum(exp.(minimum(x) .- x))` once.
The remaining factor is `exp(a - (minimum(x) + b))`.

A sum or sum of squares can also absorb scalar products and division by a
fixed nonzero scalar. For example, take `sum(abs2, (y .- μ .- bias) ./ 2.0)`.
The shifts change the mean. Division halves both the mean and the norm of
the centered observations. The new sum of squares is the squared norm plus
the count times the squared mean. A reciprocal such as `a ./ (y .+ b)`
does not have this property. WrenOpt keeps the original calculation.

For deterministic assignments, WrenOpt checks the input shapes and counts references.
It removes unused calculations in reverse order and shares repeated scalar expressions.
It retains separate arrays, every sampling site and the final implicit return value.

For example, the following calculations can use the same QR reduction as an inline penalty.

```julia
fit = X * β
prediction = a .+ fit
residual = y .- prediction
ss = sum(abs2, residual)
@addloglikelihood -ss / 2
```

Each intermediate has one reader. Once the reduction succeeds, no intermediate
array needs to survive. Returning the prediction or using it in a second calculation
keeps that dependency. An unused calculation that can throw also stays in the model.

Copying conditioned arrays, including a device transfer, can also select the original statements.
Backend limits still apply to other operations, including transformations of constrained parameters.

## Exact inference

Two optional calls use the relationship between a prior and its likelihood.
Use a model with fixed data. Both calls also accept the result of `optimize_model`.
Rebuild from the original model when the data or conditioning change.

### Draw directly from a posterior

```julia
using Random, Wren, Wren.Dists, WrenOpt

@wren function two_groups(first_count, second_count)
    p ~ Uniform(0.0, 1.0)
    @observe first_count ~ Binomial(10, p)
    @observe second_count ~ Binomial(10, p)
    return p
end

model = two_groups(5, 7)
post = posterior(model)
draw = parameters(post, Xoshiro(42))
```

The two groups have 12 successes and 8 failures. A uniform prior contributes one to each Beta shape.
The returned Wren model draws `p` from `Beta(13, 9)`. Each draw is independent.
`logprior(post, draw)` is the normalized log posterior and `loglikelihood(post, draw)` is zero.
Use `simulate(model, draw)` for the original prior and likelihood scores.

`optimize_model(model)` keeps the uniform prior. It combines the two counts only when scoring the likelihood.
It keeps both binomial coefficients. Pooling the counts into a single binomial distribution would change that constant.

### Integrate out part of a model

```julia
@wren function schools(y, s)
    μ ~ Normal(0.0, 5.0)
    τ ~ HalfCauchy(0.0, 5.0)
    @iid θ ~ Normal(μ, τ) size=length(y)
    @batch for i in eachindex(y)
        @observe y[i] ~ Normal(θ[i], s[i])
    end
    return θ
end

model = schools([2.0, 4.0, 6.0], [1.0, 1.5, 2.0])
small, reconstruct = marginalize(model, :θ)
```

The measurement error and the variation between schools are independent. Their variances add.
Each observation now has mean `μ` and standard deviation `hypot(τ, s[i])`.
Only `μ` and `τ` remain in the parameter vector.
The marginal likelihood includes the normalization that depends on `τ`.

Use `small` for inference. For each draw in model coordinates, restore the effects conditionally.

```julia
rng = Xoshiro(42)
# A single example point. Supply a posterior draw here when sampling.
point = VarNamedTuple(μ=3.0, τ=1.5)
full = reconstruct(rng, point)
result = simulate(model, full)
```

`reconstruct` returns the full set of parameters. It draws the omitted sites given both the retained parameters and the data.
Reusing the original model recovers the tracked quantities and return value.
Omit the site names in `marginalize(model)` to select all supported blocks.
A fully integrated model with proper priors scores the log probability or density of the data.

### Which relationships can WrenOpt use?

| Prior                                          | Observations or parameterization                                                           |
|:---------------------------------------------- |:------------------------------------------------------------------------------------------ |
| Beta or Uniform(0, 1)                          | Bernoulli, Binomial, Geometric and NegativeBinomial with fixed dispersion                  |
| Dirichlet                                      | Categorical or Multinomial with a fixed concentration vector for the prior                 |
| Gamma or Exponential                           | Poisson with optional fixed exposures, a precision, or a reciprocal scale                  |
| InverseGamma                                   | A Normal or LogNormal variance, or an Exponential or Gamma scale                           |
| Normal                                         | A Normal mean or LogNormal log-location, including unequal known errors                    |
| Normal conditional on an InverseGamma variance | A shared unknown mean and variance with prior variance `v / k` on the mean                 |
| Independent Normal effects                     | Centered and standardized effects, grouped intercepts and slopes, and fixed matrix designs |
| Independent Beta or Uniform(0, 1) draws        | Bernoulli, Binomial, Geometric or NegativeBinomial with known dispersion per group         |
| Independent Gamma or Exponential rates         | Poisson observations per group with optional fixed exposures                               |
| Flat regression coefficients                   | A full-rank, tall design with a common noise scale                                         |

WrenDists uses **scale** for the second Gamma argument.
For `λ ~ Gamma(a, θ)` and `y[i] ~ Poisson(λ * e[i])`, the posterior has shape `a + sum(y)` and scale `inv(inv(θ) + sum(e))`.

Suppose `@iid p ~ Beta(a, b) size=k` and each row uses `Binomial(n[i], p[g[i]])`.
`optimize_model` keeps all `k` probabilities. Calling `marginalize(model, :p)` instead
integrates each probability using its group's successes and failures.
Groups with equal totals share a beta function ratio even when `a` and `b` change.
Each row keeps its own binomial coefficient. Reconstruction draws a separate probability
for every group and uses the prior for groups with no data.

Several observation sites can update the same group. WrenOpt collects all their
contributions before it integrates the group's parameter. A group with zero events
and zero exposure contributes exactly zero to the log marginal likelihood.
Zero events over **positive** exposure still give information about the rate.

A flat coefficient prior needs a full-rank design. QR separates the fitted coefficients from the residual.
With a flat prior on the positive standard deviation, the posterior variance is inverse gamma.
The shape is `(n - p - 1) / 2` for `n` rows and `p` coefficients. The scale is half the residual sum of squares.
Both must be positive. The posterior draws the standard deviation before the coefficients and accounts for the square-root transformation.
An improper prior leaves the marginal score defined only up to the prior's arbitrary constant.

For a grouped line, the mean and the projection on the centered covariate give two scalar observations per group.
The projection informs the slope. The mean informs the intercept and slope together.
For repeated designs WrenOpt summarizes these pairs across groups. Reconstruction keeps each group's own data.

With shared slopes and independent `Normal(μ, τ)` intercepts, only the group means
depend on the intercepts. Calling `marginalize(model, :a)` changes each mean's variance
from `σ² / n_g` to `σ² / n_g + τ²`. The score includes the new normalization.
The same QR factor still describes the deviations within groups.
After integration, counties with the same number of observations also share the
same variance for their means. When enough group sizes repeat, a second QR
factorization compresses the means for each size. The normalizer counts every
county. Reconstruction still uses each county's own data.

These are structural rules. WrenOpt checks the whole use of each site, including other likelihood terms.
`posterior` throws `ArgumentError` when it cannot account for every factor.
`marginalize` throws when it cannot eliminate a requested site or finds no complete block.
A smaller parameter vector can still cost more per evaluation. Measure both the cost per gradient and sampling efficiency.

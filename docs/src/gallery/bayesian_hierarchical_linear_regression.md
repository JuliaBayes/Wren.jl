# [Bayesian Hierarchical Linear Regression](@id bayesian-hierarchical-linear-regression)

!!! note "Attribution"

    The explanatory text in this example is reproduced, largely verbatim, from the
    [Bayesian Hierarchical Linear Regression](https://examples.rxinfer.com/categories/basic_examples/bayesian_linear_regression/)
    example in the [RxInfer.jl](https://rxinfer.com/) examples repository, which in turn
    reproduces the [NumPyro tutorial](https://num.pyro.ai/en/latest/tutorials/bayesian_hierarchical_linear_regression.html)
    of the same name. The original author of the NumPyro tutorial was Carlos Souza, with
    updates from Chris Stoafer. The code in this tutorial has been rewritten to use Wren.

Probabilistic Machine Learning models can not only make predictions about future data, but
also **model uncertainty**. In areas such as **personalized medicine**, there might be a
large amount of data, but there is still a relatively **small amount of data for each
patient**. To customize predictions for each person it becomes necessary to **build a model
for each person** — with its inherent **uncertainties** — and to couple these models
together in a **hierarchy** so that information can be borrowed from other **similar
people** [1].

The purpose of this tutorial is to demonstrate how to **implement a Bayesian Hierarchical
Linear Regression model using [Wren.jl](https://github.com/JuliaBayes/Wren.jl)**. To
motivate the tutorial, we will use the [OSIC Pulmonary Fibrosis Progression](https://www.kaggle.com/c/osic-pulmonary-fibrosis-progression)
competition, hosted at Kaggle.

## Understanding the Task

Pulmonary fibrosis is a disorder with no known cause and no known cure, created by scarring
of the lungs. In this competition, participants were asked to predict a patient’s severity
of decline in lung function. Lung function is assessed based on output from a spirometer,
which measures the forced vital capacity (FVC), i.e. the volume of air exhaled.

In medical applications, it is useful to **evaluate a model's confidence in its
decisions**. Accordingly, the metric used to rank the teams was designed to reflect **both
the accuracy and certainty of each prediction**. It's a modified version of the Laplace Log
Likelihood (more details on that later).

Let's explore the data and see what that's all about:

```@example hbr
using CSV, DataFrames

dataset = CSV.read("../assets/osic_pulmonary_fibrosis.csv", DataFrame);
describe(dataset)
```

```@example hbr
first(dataset, 5)
```

In the dataset, participants were provided with a baseline chest CT scan and associated
clinical information for a set of patients. A patient has an image acquired at time Week =
0 and has numerous follow up visits over the course of approximately 1-2 years, at which
time their FVC is measured. For this tutorial, we will use only the Patient ID, the weeks
and the FVC measurements, discarding all the rest. Using only these columns enabled the
original authors to achieve a competitive score, which shows the power of Bayesian
hierarchical linear regression models especially when gauging uncertainty is an important
part of the problem.

Since this is real medical data, the relative timing of FVC measurements varies widely, as shown in the 3 sample patients below:

```@example hbr
patientinfo(dataset, patient_id) = filter(:Patient => ==(patient_id), dataset)
```

```@example hbr
using CairoMakie

function patientchart!(gridpos, dataset, patient_id; line_kws=true)
    info = patientinfo(dataset, patient_id)
    x = info.Weeks
    y = info.FVC
    colors = Makie.wong_colors()

    ax = Axis(
        gridpos;
        title=patient_id,
        xlabel="Weeks",
        ylabel="FVC (ml)",
        xminorticksvisible=true,
        yminorticksvisible=true,
        xminorticks=IntervalsBetween(5),
        yminorticks=IntervalsBetween(5),
    )
    scatter!(ax, x, y; color=colors[1], markersize=10)

    if line_kws
        # Ordinary least squares fit of FVC ~ Weeks
        intercept, slope = [ones(length(x)) x] \ y
        xs = collect(extrema(x))
        lines!(ax, xs, intercept .+ slope .* xs; color=colors[6], linewidth=3)
    end

    return ax
end
```

```@example hbr
patient_ids =
    ["ID00007637202177411956430", "ID00009637202177434476278", "ID00010637202177584971671"]

fig = Figure(; size=(1200, 400), fontsize=20)
for (i, id) in enumerate(patient_ids)
    patientchart!(fig[1, i], dataset, id)
end

fig
```

On average, each of the 176 provided patients made 9 visits, when FVC was measured. The
visits happened in specific weeks in the $[-5, 133]$ interval. The decline in lung capacity
is very clear. We see, though, they are very different from patient to patient.

```@example hbr
(
    n_patients=length(unique(dataset.Patient)),
    n_measurements=nrow(dataset),
    weeks=extrema(dataset.Weeks),
)
```

Participants were asked to predict every patient's FVC measurement for every possible week
in the $[-12, 133]$ interval, and the confidence for each prediction. In other words:
participants were asked to fill a matrix like the one below, and provide a confidence score
for each prediction:

![Matrix of FVC measurements per patient and week](../assets/hierarchical_linear_regression_matrix.png)

_Figure from the [NumPyro tutorial](https://num.pyro.ai/en/latest/tutorials/bayesian_hierarchical_linear_regression.html)._

The task was perfect to apply Bayesian inference. However, the vast majority of solutions
shared by the Kaggle community used discriminative machine learning models, disregarding
the fact that most discriminative methods are very poor at providing realistic uncertainty
estimates. Because they are typically trained in a manner that optimizes the parameters to
minimize some loss criterion (e.g. the predictive error), they do not, in general, encode
any uncertainty in either their parameters or the subsequent predictions. Though many
methods can produce uncertainty estimates either as a by-product or from a post-processing
step, these are typically heuristic based, rather than stemming naturally from a
statistically principled estimate of the target uncertainty distribution [2].

## Modelling: Bayesian Hierarchical Linear Regression with Partial Pooling

The simplest possible linear regression, not hierarchical, would assume all FVC decline
curves have the same $\alpha$ and $\beta$. That's the **pooled model**. In the other
extreme, we could assume a model where each patient has a personalized FVC decline curve,
and **these curves are completely unrelated**. That's the **unpooled model**, where each
patient has completely separate regressions.

Here, we'll use the middle ground: **Partial pooling**. Specifically, we'll assume that
while $\alpha$'s and $\beta$'s are different for each patient as in the unpooled case,
**the coefficients all share similarity**. We can model this by assuming that each
individual coefficient comes from a common group distribution. The image below represents
this model graphically:

![Plate diagram of the partially pooled model](../assets/hierarchical_linear_regression_plate.png)

_Figure from the [NumPyro tutorial](https://num.pyro.ai/en/latest/tutorials/bayesian_hierarchical_linear_regression.html)._

With only a handful of measurements per patient, the unpooled model is free to overfit, and
it has no way of saying anything about a patient that has few or no measurements. With
partial pooling, patients borrow strength from each other: an individual line is pulled
towards the population average, and more strongly so when that patient's data are sparse
or noisy.

Mathematically, the model is described by the following equations:

```math
\begin{aligned}
\mu_\alpha &\sim \mathcal{N}(0, 500) & \sigma_\alpha &\sim \mathcal{N}^+(0, 100) \\
\mu_\beta &\sim \mathcal{N}(0, 3) & \sigma_\beta &\sim \mathcal{N}^+(0, 3) \\
\alpha_i &\sim \mathcal{N}(\mu_\alpha, \sigma_\alpha) & \beta_i &\sim \mathcal{N}(\mu_\beta, \sigma_\beta) \\
\sigma &\sim \mathcal{N}^+(0, 100) & \mathrm{FVC}_{ij} &\sim \mathcal{N}(\alpha_i + t_{ij} \beta_i, \sigma)
\end{aligned}
```

where $t_{ij}$ is the time in weeks. Those are very uninformative priors, but that's ok:
our model will converge! Here, the second argument of $\mathcal{N}$ is the standard
deviation, and $\mathcal{N}^+$ is the half-normal distribution.

!!! note "Differences from the RxInfer.jl example"

    RxInfer.jl performs variational message passing, and therefore puts conjugate `Gamma`
    priors on _precisions_ instead of half-normal priors on standard deviations. Wren uses
    Hamiltonian Monte Carlo, which places no such restrictions on the model, so here we can
    use the priors of the original NumPyro tutorial directly.

Before writing the model, we map each patient ID to an integer code, so that we can use it
to index into the vectors of intercepts and slopes:

```@example hbr
using StatsBase: denserank, mean, std

transform!(dataset, :Patient => denserank => :PatientCode)
n_patients = maximum(dataset.PatientCode)
first(dataset[!, [:Patient, :PatientCode, :Weeks, :FVC]], 5)
```

Hierarchical models like this one often have a posterior geometry that is difficult for
Hamiltonian Monte Carlo to explore (Neal's funnel): when a group-level scale such as
$\sigma_\alpha$ is small, all the $\alpha_i$ are squeezed together, and vice versa. The
standard remedy is a _non-centred parameterisation_. Instead of sampling the $\alpha_i$
directly, we sample standardised offsets $z_{\alpha,i} \sim \mathcal{N}(0, 1)$ and compute
$\alpha_i = \mu_\alpha + \sigma_\alpha z_{\alpha,i}$. This describes exactly the same
model, but it is much easier to sample from.

We use [`@iid`](@ref batched) to draw the offsets, and [`@track`](@ref track) to store the
resulting intercepts and slopes in the chain, so that we can inspect them later. As in the
[Bayesian workflow tutorial](@ref workflow), we first compute the mean FVC for each
measurement and then use a [`@batch`](@ref batched) loop for the likelihood:

```@example hbr
using Wren
using WrenDists: Normal, HalfNormal

@wren function partially_pooled(patient, weeks, fvc, n_patients)
    # Population-level priors
    μ_α ~ Normal(0, 500)
    σ_α ~ HalfNormal(0, 100)
    μ_β ~ Normal(0, 3)
    σ_β ~ HalfNormal(0, 3)

    # Patient-level intercepts and slopes (non-centred)
    @iid z_α ~ Normal() size=n_patients
    @iid z_β ~ Normal() size=n_patients
    @track α = μ_α .+ σ_α .* z_α
    @track β = μ_β .+ σ_β .* z_β

    # Likelihood
    σ ~ HalfNormal(0, 100)
    μ = α[patient] .+ β[patient] .* weeks
    @batch for i in eachindex(fvc)
        fvc[i] ~ Normal(μ[i], σ)
    end
end

weeks = Float64.(dataset.Weeks)
fvc = Float64.(dataset.FVC)
model = partially_pooled(dataset.PatientCode, weeks, similar(fvc), n_patients)
nothing # hide
```

Note that we did not mark `fvc` with `@observe`. That way, the same model can be used both
to fit the data (by conditioning on `fvc`), and to make predictions (by leaving it
unconditioned), as we will see below.

## Inference in the model

We condition the model on the observed FVC values and draw 1000 samples from each of four
chains with the [No-U-Turn sampler](@ref nuts). Wren's default automatic differentiation
backend is Enzyme (see [Working with Enzyme](@ref enzyme)), so we load that first:

```@example hbr
import Enzyme
using Random: Xoshiro

model_cond = model | (; fvc=fvc)
chain = nuts(Xoshiro(468), model_cond, 1000, 4; progress=false)
nothing # hide
```

## Checking the model

First, we check that sampling went well. There should be no divergent transitions, and
the $\hat{R}$ values of the population-level parameters should be close to 1:

```@example hbr
using FlexiChains

population_params = [@vn(μ_α), @vn(σ_α), @vn(μ_β), @vn(σ_β), @vn(σ)]
summarystats(chain[population_params])
```

```@example hbr
n_divergent = sum(chain[:is_divergent])
```

### Inspecting the learned parameters

Next, we plot the posterior distributions of the population-level means $\mu_\alpha$ and
$\mu_\beta$, and of each patient's intercept $\alpha_i$ and slope $\beta_i$:

```@example hbr
colors = Makie.wong_colors()

"""
Plot the posterior densities of the population-level parameter `global_vn`, and of every
element of the patient-level parameter `patient_vn`, in row `row` of `fig`.
"""
function posteriorrow!(fig, row, chain, global_vn, patient_vn)
    ax1 = Axis(
        fig[row, 1];
        title="$(global_vn)",
        yticksvisible=false,
        yticklabelsvisible=false,
    )
    density!(
        ax1,
        vec(chain[global_vn]);
        color=(colors[1], 0.3),
        strokecolor=colors[1],
        strokewidth=2,
    )

    ax2 = Axis(
        fig[row, 2];
        title="$(patient_vn)ᵢ",
        yticksvisible=false,
        yticklabelsvisible=false,
    )
    draws = stack(vec(chain[patient_vn]))  # n_patients × n_draws
    for samples in eachrow(draws)
        density!(
            ax2,
            samples;
            color=:transparent,
            strokecolor=(colors[1], 0.4),
            strokewidth=1,
        )
    end
    colgap!(fig.layout, 40)
    return fig
end

fig = Figure(; size=(1200, 700), fontsize=20)
posteriorrow!(fig, 1, chain, @vn(μ_α), @vn(α))
posteriorrow!(fig, 2, chain, @vn(μ_β), @vn(β))
fig
```

The model has learned a personalised intercept and slope for each patient. The spread of the
individual slopes shows that the patients' lung function declines at quite different
rates, while the population-level mean slope $\mu_\beta$ is clearly negative.

## Visualizing FVC decline curves for some patients

Now, let's look at the predictions of the model for the three patients from before.

Because `fvc` is an ordinary parameter of our model, we can draw from the _posterior
predictive distribution_ simply by constructing the model for the patient and weeks we're
interested in, and calling [`simulate`](@ref) with our chain. This draws a new value of
`fvc` for each posterior sample of the other parameters:

```@example hbr
"""
Return an `n_measurements × n_draws` matrix of posterior predictive draws of `fvc`
for `model`.
"""
function posterior_predictive(model, chain)
    return stack(vec(simulate(model, chain)[@vn(fvc)]))
end

"""
Plot the data, the least-squares fit and the Bayesian predictions (mean ± one standard
deviation) for a single patient.
"""
function patientchart_bayesian!(gridpos, dataset, chain, make_model, patient_id)
    ax = patientchart!(gridpos, dataset, patient_id)

    code = first(patientinfo(dataset, patient_id).PatientCode)
    pred_weeks = collect(-12.0:134.0)
    draws =
        posterior_predictive(make_model(fill(code, length(pred_weeks)), pred_weeks), chain)
    pred_mean = vec(mean(draws; dims=2))
    pred_std = vec(std(draws; dims=2))

    b = band!(
        ax,
        pred_weeks,
        pred_mean .- pred_std,
        pred_mean .+ pred_std;
        color=(colors[3], 0.3),
    )
    translate!(b, 0, 0, -1)  # draw the band behind the data
    lines!(ax, pred_weeks, pred_mean; color=colors[3], linewidth=3)
    return ax
end

make_model(patient, weeks) = partially_pooled(patient, weeks, similar(weeks), n_patients)

function patientcharts_bayesian(dataset, chain, make_model, patient_ids)
    fig = Figure(; size=(1200, 450), fontsize=20)
    for (i, id) in enumerate(patient_ids)
        patientchart_bayesian!(fig[1, i], dataset, chain, make_model, id)
    end
    Legend(
        fig[2, :],
        [
            MarkerElement(; color=colors[1], marker=:circle, markersize=10),
            LineElement(; color=colors[6], linewidth=3),
            [
                PolyElement(; color=(colors[3], 0.3)),
                LineElement(; color=colors[3], linewidth=3),
            ],
        ],
        ["Data", "Least squares", "Bayesian prediction (mean ± 1 std)"];
        orientation=:horizontal,
        framevisible=false,
    )
    return fig
end

patient_ids =
    ["ID00007637202177411956430", "ID00009637202177434476278", "ID00011637202177653955184"]
patientcharts_bayesian(dataset, chain, make_model, patient_ids)
```

The results are exactly what we expected to see! Highlight observations:

  - The model adequately learned Bayesian Linear Regressions! The green line (learned
    predicted FVC mean) is very in line with the red line (deterministic linear regression).
    But most important: it learned to predict uncertainty, shown in the light green region
    (one sigma above and below the mean FVC line).
  - The model predicts a higher uncertainty where the data points are more dispersed (1st
    and 3rd patients). Conversely, where the points are closely grouped together (2nd
    patient), the model predicts a higher confidence (narrower light green region).
  - Finally, in all patients, we can see that the uncertainty grows as we look further
    into the future: the light green region widens as the number of weeks grows!
  - Where a patient's slope is not well constrained by their own measurements, it is shrunk
    towards the population mean slope. This is the partial pooling at work.
  - Close to the data, the width of the band is dominated by the measurement noise
    $\sigma$, which is shared between all patients.
  - The small wiggles in the mean are Monte Carlo noise from the finite number of posterior
    predictive draws.

## Computing the modified Laplace Log Likelihood and RMSE

As mentioned earlier, the competition was evaluated on a modified version of the Laplace
Log Likelihood. In medical applications, it is useful to evaluate a model's confidence in
its decisions. Accordingly, the metric is designed to reflect both the accuracy and
certainty of each prediction.

For each true FVC measurement, we predicted both an FVC and a confidence measure (standard
deviation $\sigma$). The metric was computed as:

```math
\begin{aligned}
\sigma_{\text{clipped}} &= \max(\sigma, 70) \\
\Delta &= \min(|\mathrm{FVC}_{\text{true}} - \mathrm{FVC}_{\text{predicted}}|, 1000) \\
\text{metric} &= -\frac{\sqrt{2}\,\Delta}{\sigma_{\text{clipped}}} - \ln\left(\sqrt{2}\,\sigma_{\text{clipped}}\right)
\end{aligned}
```

The error was thresholded at 1000 ml to avoid large errors adversely penalizing results,
while the confidence values were clipped at 70 ml to reflect the approximate measurement
uncertainty in FVC. The final score was calculated by averaging the metric across all
(Patient, Week) pairs. Note that metric values will be negative and higher is better.

Next, we calculate the metric and RMSE. We compute the predictions for all measurements in the dataset with the same
`posterior_predictive` function as before, and use their mean and standard deviation as the
predicted FVC and confidence, respectively:

```@example hbr
function compute_rmse(draws, fvc)
    return sqrt(mean(abs2, fvc .- vec(mean(draws; dims=2))))
end

function compute_laplace_log_likelihood(draws, fvc)
    σ_clipped = max.(vec(std(draws; dims=2)), 70)
    Δ = min.(abs.(fvc .- vec(mean(draws; dims=2))), 1000)
    return mean(@. -sqrt(2) * Δ / σ_clipped - log(sqrt(2) * σ_clipped))
end

draws = posterior_predictive(make_model(dataset.PatientCode, weeks), chain)
(
    rmse=compute_rmse(draws, fvc),
    laplace_log_likelihood=compute_laplace_log_likelihood(draws, fvc),
)
```

What do these numbers mean? It means if you adopted this approach, you would **outperform
most of the public solutions** in the competition. Curiously, the vast majority of public
solutions adopt a standard deterministic Neural Network, modelling uncertainty through a
quantile loss. **Most of the people still adopt a frequentist approach**. (Of course, we
are evaluating on the data we trained on here, whereas the competition evaluated on
held-out measurements.)

## Add layer to model hierarchy: Smoking Status

We can extend the model by including the column `SmokingStatus` as a pooling level, where
model parameters will be partially pooled by the groups "Never smoked", "Ex-smoker", and
"Currently smokes". To do this, we need to:

 1. Encode the `SmokingStatus` column
 2. Map patient encoding to smoking status encodings
 3. Refine and retrain the model with the additional hierarchy

Each patient's intercept and slope are then drawn around the means of their smoking group:

```math
\begin{aligned}
\mu_{\alpha,s} &\sim \mathcal{N}(\mu_\alpha, \sigma_\alpha) & \mu_{\beta,s} &\sim \mathcal{N}(\mu_\beta, \sigma_\beta) \\
\alpha_i &\sim \mathcal{N}(\mu_{\alpha,s(i)}, \sigma_\alpha) & \beta_i &\sim \mathcal{N}(\mu_{\beta,s(i)}, \sigma_\beta)
\end{aligned}
```

where $s(i)$ is the smoking status of patient $i$, and the priors on $\mu_\alpha$,
$\sigma_\alpha$, $\mu_\beta$, $\sigma_\beta$ and $\sigma$ are the same as before. Let's
first look at how many measurements there are for each smoking status:

```@example hbr
combine(groupby(dataset, :SmokingStatus), nrow)
```

Next, we encode the smoking status of each patient as an integer, ordered by patient code:

```@example hbr
patients = sort(unique(dataset, :PatientCode), :PatientCode)
smoking_statuses = sort(unique(patients.SmokingStatus))
patient_smoking = denserank(patients.SmokingStatus)
smoking_statuses
```

The model looks very similar to the first one; we only have to add the group-level means,
again in a non-centred parameterisation:

```@example hbr
@wren function partially_pooled_with_smoking(patient, weeks, fvc, patient_smoking)
    # Population-level priors
    μ_α ~ Normal(0, 500)
    σ_α ~ HalfNormal(0, 100)
    μ_β ~ Normal(0, 3)
    σ_β ~ HalfNormal(0, 3)

    # Smoking status-level means (non-centred)
    n_smoking_statuses = maximum(patient_smoking)
    @iid z_α_smoking ~ Normal() size=n_smoking_statuses
    @iid z_β_smoking ~ Normal() size=n_smoking_statuses
    @track μ_α_smoking = μ_α .+ σ_α .* z_α_smoking
    @track μ_β_smoking = μ_β .+ σ_β .* z_β_smoking

    # Patient-level intercepts and slopes (non-centred)
    n_patients = length(patient_smoking)
    @iid z_α ~ Normal() size=n_patients
    @iid z_β ~ Normal() size=n_patients
    @track α = μ_α_smoking[patient_smoking] .+ σ_α .* z_α
    @track β = μ_β_smoking[patient_smoking] .+ σ_β .* z_β

    # Likelihood
    σ ~ HalfNormal(0, 100)
    μ = α[patient] .+ β[patient] .* weeks
    @batch for i in eachindex(fvc)
        fvc[i] ~ Normal(μ[i], σ)
    end
end

make_model_smoking(patient, weeks) =
    partially_pooled_with_smoking(patient, weeks, similar(weeks), patient_smoking)

model_smoking = make_model_smoking(dataset.PatientCode, weeks)
chain_smoking = nuts(Xoshiro(468), model_smoking | (; fvc=fvc), 1000, 4; progress=false)
summarystats(chain_smoking[[population_params; @vn(μ_α_smoking); @vn(μ_β_smoking)]])
```

```@example hbr
n_divergent = sum(chain_smoking[:is_divergent])
```

### Inspect the learned parameters

The population-level means are now accompanied by one mean per smoking status:

```@example hbr
fig = Figure(; size=(1200, 700), fontsize=20)
posteriorrow!(fig, 1, chain_smoking, @vn(μ_α), @vn(μ_α_smoking))
posteriorrow!(fig, 2, chain_smoking, @vn(μ_β), @vn(μ_β_smoking))
fig
```

### Interpret smoking status model parameters

The model parameters for each smoking status show interesting results, especially for
trend, `μ_β_smoking`. In the density plots above and table below the trend for current
smokers, `μ_β_smoking[1]`, has a positive mean, whereas the trend for patients that are
ex-smokers and those that have never smoked are negative, `μ_β_smoking[2]` and
`μ_β_smoking[3]`.

```@example hbr
DataFrame(
    SmokingStatus=smoking_statuses,
    mean_slope=vec(mean(stack(vec(chain_smoking[@vn(μ_β_smoking)])); dims=2)),
)
```

Before drawing conclusions from that, it is worth remembering that the group of current
smokers is very small: it contains only a handful of patients, which is also why the
posterior of its mean slope is much wider than those of the other two groups.

Let's look at these curves for individual patients to help interpret these model results.

### Review patients that currently smoke

Let's plot the predictions for each patient that currently smokes, using the same colours
as before:

```@example hbr
current_smokers = patients.Patient[patients.SmokingStatus .== "Currently smokes"]
fig = Figure(; size=(1200, 400 * cld(length(current_smokers), 3)), fontsize=16)
for (k, id) in enumerate(current_smokers)
    patientchart_bayesian!(
        fig[fldmod1(k, 3)...],
        dataset,
        chain_smoking,
        make_model_smoking,
        id,
    )
end
fig
```

By plotting each patient with the smoking status "Currently smokes", we see some patients
with a clear positive trend and others without a clear trend or negative trend. The trend
lines are less overfit than the unpooled trend lines and show relatively large uncertainty
in the slope and intercept. Depending on the model use case, we could proceed in different
ways:

  - If we just wanted to get an understanding of different attributes as they relate to
    patient's FVC over time, we could stop here with an understanding that current smokers
    might have an increase in FVC over time when being monitored for Pulmonary Fibrosis. We
    might hypothesize causes for this observation to design a new experiment to test that
    hypothesis.
  - If we wanted to develop a model that generates predictions used to treat patients, then
    we will want to make sure we are not overfitting so that we can trust the model with
    new patients. We might adjust model parameters to shrink the "Currently smokes" group
    model parameters to be closer to global parameters or even combine the group with
    "Ex-smokers". We could look into collecting more data for current smokers to help
    ensure the model is not overfitting.

### Modified Laplace Log Likelihood and RMSE for model with Smoking Status Level

We calculate the metrics for the updated model and compare to the original model.

```@example hbr
draws_smoking =
    posterior_predictive(make_model_smoking(dataset.PatientCode, weeks), chain_smoking)
(
    rmse=compute_rmse(draws_smoking, fvc),
    laplace_log_likelihood=compute_laplace_log_likelihood(draws_smoking, fvc),
)
```

Both the Laplace Log Likelihood and RMSE show slightly worse performance for the smoking
status model. We've learned that adding this hierarchy level as-is did not improve model
performance, but we did find some interesting results from the smoking status level that
might be worth investigating. In addition, we might try to adjust priors or try a different
level (e.g. gender) to improve model performance. Since every patient already has their
own intercept and slope, which are informed by their own measurements, the extra group
level has little left to explain.

## References

[1] Ghahramani, Z. Probabilistic machine learning and artificial intelligence. Nature 521, 452–459 (2015). https://doi.org/10.1038/nature14541

[2] Rainforth, Thomas William Gamlen. Automating Inference, Learning, and Design Using Probabilistic Programming. University of Oxford, 2017.

# [Bayesian Hierarchical Linear Regression](@id bayesian-hierarchical-linear-regression)

The below tutorial is adapted from the [Bayesian Hierarchical Linear Regression](https://examples.rxinfer.com/categories/basic_examples/bayesian_linear_regression/) example from the [RxInfer.jl](https://rxinfer.com/) 
examples repository, which is in turn based on the similar [tutorial](
https://num.pyro.ai/en/latest/tutorials/bayesian_hierarchical_linear_regression.html)
from the NumPyro documentation. The original author was Carlos Souza, with updates from
Chris Stoafer.

Probabilistic Machine Learning models can not only make predictions about future data 
but also model uncertainty. In areas such as personalized medicine, there might be a 
large amount of data, but there is still a relatively small amount available for each 
patient. To customize predictions for each person, it becomes necessary to build a model 
for each individual — considering its inherent uncertainties — and then couple these 
models together in a hierarchy so that information can be borrowed from other similar 
individuals [1].

The purpose of this tutorial is to demonstrate how to implement a Bayesian Hierarchical 
Linear Regression model using [Wren.jl](https://github.com/JuliaBayes/Wren.jl). To 
provide motivation for the tutorial, we will use the https://www.kaggle.com/c/osic-pulmonary-fibrosis-progression, hosted on Kaggle.

## Understanding the Task

Pulmonary fibrosis is a disorder characterized by scarring of the lungs, and its cause 
and cure are currently unknown. In this competition, the objective was to predict the 
severity of decline in lung function for patients. Lung function is assessed based on 
the output from a spirometer, which measures the forced vital capacity (FVC), 
representing the volume of air exhaled.

In medical applications, it is valuable to evaluate a model's confidence in its 
decisions. As a result, the metric used to rank the teams was designed to reflect both 
the accuracy and certainty of each prediction. This metric is a modified version of the 
Laplace Log Likelihood (further details will be provided later).

Now, let's explore the data and dig deeper into the problem involved.

```@example hbr
using CSV, DataFrames

dataset = CSV.read("../assets/osic_pulmonary_fibrosis.csv", DataFrame);
describe(dataset)
```

```@example hbr
first(dataset, 5)
```

The dataset provided us with a baseline chest CT scan and relevant clinical information 
for a group of patients. Each patient has an image taken at Week = 0, and they undergo 
numerous follow-up visits over approximately 1-2 years, during which their Forced Vital 
Capacity (FVC) is measured. For the purpose of this tutorial, we will only consider the 
Patient ID, the weeks, and the FVC measurements, discarding all other information. 
Restricting our analysis to these specific columns allowed our team to achieve a 
competitive score, highlighting the effectiveness of Bayesian hierarchical linear 
regression models, especially when dealing with uncertainty, which is a crucial aspect 
of the problem.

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
patient_ids = [
    "ID00007637202177411956430", "ID00009637202177434476278", "ID00010637202177584971671"
]

fig = Figure(; size=(1200, 400), fontsize=20)
for (i, id) in enumerate(patient_ids)
    patientchart!(fig[1, i], dataset, id)
end

fig
```     


## References

[1] Ghahramani, Z. Probabilistic machine learning and artificial intelligence. Nature 521, 452–459 (2015). https://doi.org/10.1038/nature14541

[2] Rainforth, Thomas William Gamlen. Automating Inference, Learning, and Design Using Probabilistic Programming. University of Oxford, 2017.
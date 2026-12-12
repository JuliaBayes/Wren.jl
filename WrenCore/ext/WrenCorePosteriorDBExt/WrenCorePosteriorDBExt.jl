module WrenCorePosteriorDBExt

using WrenCore: WrenCore

include("models/ark.jl")
include("models/bones.jl")
include("models/butterfly.jl")
include("models/capture.jl")
include("models/dogs.jl")
include("models/earnings.jl")
include("models/eight_schools.jl")
include("models/election88.jl")
include("models/glm_binomial.jl")
include("models/glm_poisson.jl")
include("models/glmm1.jl")
include("models/glmm_poisson.jl")
include("models/gp_regr.jl")
include("models/irt.jl")
include("models/kidscore.jl")
include("models/kilpisjarvi.jl")
include("models/lda.jl")
include("models/mesquite.jl")
include("models/mh.jl")
include("models/mnist.jl")
include("models/nes.jl")
include("models/nes_logit.jl")
include("models/pilots.jl")
include("models/radon.jl")
include("models/rates.jl")
include("models/rats_model.jl")
include("models/sblri_blr.jl")
include("models/survey.jl")
include("models/wells.jl")

# Maps PosteriorDB posterior names to the Wren models.
const MODELS = Dict(
    "arK-arK" => ArK.model,
    "bones_data-bones_model" => Bones.model,
    "butterfly-multi_occupancy" => Butterfly.model,
    "M0_data-M0_model" => Capture.m0,
    "Mb_data-Mb_model" => Capture.mb,
    "Mt_data-Mt_model" => Capture.mt,
    "Mth_data-Mth_model" => Capture.mth,
    "Mtbh_data-Mtbh_model" => Capture.mtbh,
    "dogs-dogs" => Dogs.dogs,
    "dogs-dogs_hierarchical" => Dogs.dogs_hierarchical,
    "dogs-dogs_log" => Dogs.dogs_log,
    "earnings-earn_height" => Earnings.earn_height,
    "earnings-log10earn_height" => Earnings.log10earn_height,
    "earnings-logearn_height" => Earnings.logearn_height,
    "earnings-logearn_height_male" => Earnings.logearn_height_male,
    "earnings-logearn_interaction" => Earnings.logearn_interaction,
    "earnings-logearn_interaction_z" => Earnings.logearn_interaction_z,
    "earnings-logearn_logheight_male" => Earnings.logearn_logheight_male,
    "eight_schools-eight_schools_centered" => EightSchools.centered,
    "eight_schools-eight_schools_noncentered" => EightSchools.noncentered,
    "election88-election88_full" => Election88.model,
    "GLM_Binomial_data-GLM_Binomial_model" => GLMBinomial.model,
    "GLM_Poisson_Data-GLM_Poisson_model" => GLMPoisson.model,
    "GLMM_data-GLMM1_model" => GLMM1.model,
    "GLMM_Poisson_data-GLMM_Poisson_model" => GLMMPoisson.model,
    "gp_pois_regr-gp_regr" => GPRegr.model,
    "irt_2pl-irt_2pl" => IRT.irt_2pl,
    "lsat_data-lsat_model" => IRT.lsat,
    "kidiq-kidscore_interaction" => Kidscore.interaction,
    "kidiq-kidscore_momhs" => Kidscore.momhs,
    "kidiq-kidscore_momhsiq" => Kidscore.momhsiq,
    "kidiq-kidscore_momiq" => Kidscore.momiq,
    "kidiq_with_mom_work-kidscore_interaction_c" => Kidscore.interaction_c,
    "kidiq_with_mom_work-kidscore_interaction_c2" => Kidscore.interaction_c2,
    "kidiq_with_mom_work-kidscore_interaction_z" => Kidscore.interaction_z,
    "kidiq_with_mom_work-kidscore_mom_work" => Kidscore.mom_work,
    "kilpisjarvi_mod-kilpisjarvi" => Kilpisjarvi.model,
    "prideprejudice_chapter-ldaK5" => LDA.prideprejudice_chapter,
    "prideprejudice_paragraph-ldaK5" => LDA.prideprejudice_paragraph,
    "three_docs1200-ldaK2" => LDA.three_docs1200,
    "three_men1-ldaK2" => LDA.three_men1,
    "three_men2-ldaK2" => LDA.three_men2,
    "three_men3-ldaK2" => LDA.three_men3,
    "mesquite-logmesquite" => Mesquite.logmesquite,
    "mesquite-logmesquite_logva" => Mesquite.logmesquite_logva,
    "mesquite-logmesquite_logvas" => Mesquite.logmesquite_logvas,
    "mesquite-logmesquite_logvash" => Mesquite.logmesquite_logvash,
    "mesquite-logmesquite_logvolume" => Mesquite.logmesquite_logvolume,
    "mesquite-mesquite" => Mesquite.mesquite,
    "Mh_data-Mh_model" => Mh.model,
    "mnist_100-nn_rbm1bJ10" => MNIST.model,
    "nes1972-nes" => NES.nes1972,
    "nes1976-nes" => NES.nes1976,
    "nes1980-nes" => NES.nes1980,
    "nes1984-nes" => NES.nes1984,
    "nes1988-nes" => NES.nes1988,
    "nes1992-nes" => NES.nes1992,
    "nes1996-nes" => NES.nes1996,
    "nes2000-nes" => NES.nes2000,
    "nes_logit_data-nes_logit_model" => NESLogit.model,
    "pilots-pilots" => Pilots.model,
    "radon_all-radon_county_intercept" => Radon.All.county_intercept,
    "radon_all-radon_hierarchical_intercept_centered" =>
        Radon.All.hierarchical_intercept_centered,
    "radon_all-radon_hierarchical_intercept_noncentered" =>
        Radon.All.hierarchical_intercept_noncentered,
    "radon_all-radon_partially_pooled_centered" => Radon.All.partially_pooled_centered,
    "radon_all-radon_partially_pooled_noncentered" =>
        Radon.All.partially_pooled_noncentered,
    "radon_all-radon_pooled" => Radon.All.pooled,
    "radon_all-radon_variable_intercept_centered" =>
        Radon.All.variable_intercept_centered,
    "radon_all-radon_variable_intercept_noncentered" =>
        Radon.All.variable_intercept_noncentered,
    "radon_all-radon_variable_intercept_slope_centered" =>
        Radon.All.variable_intercept_slope_centered,
    "radon_all-radon_variable_intercept_slope_noncentered" =>
        Radon.All.variable_intercept_slope_noncentered,
    "radon_all-radon_variable_slope_centered" => Radon.All.variable_slope_centered,
    "radon_all-radon_variable_slope_noncentered" =>
        Radon.All.variable_slope_noncentered,
    "radon_mn-radon_county_intercept" => Radon.MN.county_intercept,
    "radon_mn-radon_hierarchical_intercept_centered" =>
        Radon.MN.hierarchical_intercept_centered,
    "radon_mn-radon_hierarchical_intercept_noncentered" =>
        Radon.MN.hierarchical_intercept_noncentered,
    "radon_mn-radon_partially_pooled_centered" => Radon.MN.partially_pooled_centered,
    "radon_mn-radon_partially_pooled_noncentered" =>
        Radon.MN.partially_pooled_noncentered,
    "radon_mn-radon_pooled" => Radon.MN.pooled,
    "radon_mn-radon_variable_intercept_centered" =>
        Radon.MN.variable_intercept_centered,
    "radon_mn-radon_variable_intercept_noncentered" =>
        Radon.MN.variable_intercept_noncentered,
    "radon_mn-radon_variable_intercept_slope_centered" =>
        Radon.MN.variable_intercept_slope_centered,
    "radon_mn-radon_variable_intercept_slope_noncentered" =>
        Radon.MN.variable_intercept_slope_noncentered,
    "radon_mn-radon_variable_slope_centered" => Radon.MN.variable_slope_centered,
    "radon_mn-radon_variable_slope_noncentered" => Radon.MN.variable_slope_noncentered,
    "radon_mod-radon_county" => Radon.county_mod,
    "Rate_1_data-Rate_1_model" => Rates.rate1,
    "Rate_2_data-Rate_2_model" => Rates.rate2,
    "Rate_3_data-Rate_3_model" => Rates.rate3,
    "Rate_4_data-Rate_4_model" => Rates.rate4,
    "Rate_5_data-Rate_5_model" => Rates.rate5,
    "rats_data-rats_model" => RatsModel.model,
    "sblri-blr" => SblriBLR.model,
    "Survey_data-Survey_model" => Survey.model,
    "wells_data-wells_daae_c_model" => Wells.daae_c_model,
    "wells_data-wells_dae_c_model" => Wells.dae_c_model,
    "wells_data-wells_dae_inter_model" => Wells.dae_inter_model,
    "wells_data-wells_dae_model" => Wells.dae_model,
    "wells_data-wells_dist" => Wells.wells_dist,
    "wells_data-wells_dist100_model" => Wells.dist100_model,
    "wells_data-wells_dist100ars_model" => Wells.dist100ars_model,
    "wells_data-wells_interaction_c_model" => Wells.interaction_c_model,
    "wells_data-wells_interaction_model" => Wells.interaction_model,
)
const MODEL_NAMES = sort!(collect(keys(MODELS)))

"""
    posteriordb_model(name::AbstractString) -> WrenCore.Model

Return a Wren model for the PosteriorDB posterior called `name`, e.g. `"arK-arK"`, using the
data from PosteriorDB.

This requires PosteriorDB.jl and WrenDists.jl to be loaded. Only some posteriors are
available; an error is thrown for any others, which lists the available ones.
"""
function WrenCore.posteriordb_model(name::AbstractString)
    haskey(MODELS, name) || throw(
        ArgumentError(
            "no Wren model for the PosteriorDB posterior \"$name\". Available posteriors " *
            "are: " *
            join(MODEL_NAMES, ", "),
        ),
    )
    return MODELS[name]
end

"""
    available_posteriordb_models() -> Vector{String}

Return a vector of PosteriorDB model names which WrenCore has implementations for.
"""
WrenCore.available_posteriordb_models() = MODEL_NAMES

end # module

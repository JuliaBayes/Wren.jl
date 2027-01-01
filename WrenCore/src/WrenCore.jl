module WrenCore

using DensityInterface: DensityInterface, logdensityof
import DifferentiationInterface as DI
using DocStringExtensions: TYPEDFIELDS
using FillArrays: FillArrays
using LogDensityProblems: LogDensityProblems
using Plaice: Plaice
using Random: AbstractRNG, default_rng
using VarNames: VarNames, varname, VarName, VarNamedTuple, vnt_pretty_print
using StatsAPI: StatsAPI

function _docs_link(str)
    return "https://juliabayes.org/Wren.jl/$str"
end

function _source_location(source::LineNumberNode)
    source.file === nothing && return "unknown location"
    file = String(source.file)
    pkgdir = dirname(@__DIR__)
    if startswith(file, pkgdir)
        file = joinpath("WrenCore", relpath(file, pkgdir))
    end
    return string(replace(file, '\\' => '/'), ":", source.line)
end

"""
    @_issue_error msg

Throw an internal Wren error, including the source location
and a request to report the issue.
"""
macro _issue_error(msg)
    location = _source_location(__source__)
    return :($_throw_issue_error($(esc(msg)), $location))
end

@noinline function _throw_issue_error(msg, location)
    error(
        "$msg.\n\nThis is an internal error in Wren (from $location). " *
        "Please report this issue at " *
        "https://github.com/JuliaBayes/Wren.jl/issues. Thank you!\n",
    )
end

# Parameter spaces
include("space.jl")

# Latent sources
include("latents/latents.jl")
include("latents/void.jl")
include("latents/prior.jl")
include("latents/values.jl")
include("latents/interval.jl")

# Accumulators
include("accs/accs.jl")
include("accs/logp.jl")
include("accs/vnt.jl")
include("accs/params.jl")
include("accs/sitename_tracker.jl")
include("accs/tq.jl")
include("accs/accessors.jl")

# Model definition
include("model/expr.jl")
using .Expressions:
    AbstractWrenExpr,
    AddLogLikelihood,
    TrackedQuantity,
    IID,
    Observe,
    OtherStatement,
    Batch,
    ReturnStatement,
    Sample,
    WrenExpr,
    WrenStmts,
    _show_wren_exprs,
    _wren_expr_to_display_expr,
    get_top_level_symbol,
    to_wren_exprs

include("model/dataflow.jl")
include("model/model.jl")
include("model/copy.jl")
include("model/submodel.jl")
include("model/emit.jl")

# Vectorisation
include("latents/vector.jl")
include("accs/vectorised_params.jl")
include("accs/vec_sample.jl")
include("vecmodel/lp.jl")
include("vecmodel/lp_and_grad.jl")
include("vecmodel/vecmodel.jl")
include("vecmodel/logdensityproblems.jl")
include("initialization.jl")

# User-facing interface
include("evaluate.jl")
include("condition.jl")
include("test_ad.jl")
include("test_utils.jl")
include("optimization.jl")

# Overloaded in extensions
function to_flexichain end
function posteriordb_model end
function available_posteriordb_models end

export @wren,
    @addloglikelihood,
    @iid,
    @sample,
    @observe,
    @batch,
    @track,
    Model,
    AbstractLatentSource,
    AbstractTransform,
    AbstractParameterSpace,
    AbstractADCorrectnessTestSetting,
    AbstractAccumulator,
    AccumulatorTuple,
    LogPriorAccumulator,
    LogLikelihoodAccumulator,
    LogJacobianAccumulator,
    ParamsAccumulator,
    TrackedQuantityAccumulator,
    AsUnconstrainedVec,
    AsVec,
    ADIncorrectException,
    ADTestResult,
    BenchmarkResult,
    FromValues,
    FromPrior,
    FromUnconstrainedInterval,
    FromVector,
    UnconstrainedSpace,
    AsOriginal,
    TransformedValue,
    VecModel,
    DEFAULT_AD,
    REACTANT_AD,
    WithReactant,
    VectorisedParamsAccumulator,
    vector_parameters,
    WithBackend,
    WithExpectedResult,
    OriginalSpace,
    apply_parameter_space,
    condition,
    conditioned,
    decondition,
    iid,
    independent,
    simulate,
    ModelResult,
    return_value,
    tracked_quantities,
    TrackedQuantitySpec,
    AllQuantities,
    SomeQuantities,
    NoQuantities,
    evaluate,
    EvalContext,
    get_latent,
    logjac,
    logjoint,
    logjoint_transformed,
    logprior,
    internal_values_as_vector,
    lp,
    lp_and_grad,
    lp_and_grad!,
    @bmodel,
    benchmark_model,
    test_ad,
    target_transform,
    # Initialisation
    AbstractInitialization,
    FindFiniteDensity,
    # Optimisation
    optimize,
    MAP,
    MLE,
    PointEstimate,
    # FlexiChains
    to_flexichain,
    # PosteriorDB
    posteriordb_model,
    available_posteriordb_models

# Reexports
using VarNames: @vn, @vnt, VarNamedTuple, VarName, parameters
export @vn, @vnt, VarNamedTuple, VarName, parameters

using DensityInterface: logdensityof
export logdensityof

using StatsAPI: loglikelihood
export loglikelihood

using DifferentiationInterface: AutoForwardDiff, AutoReverseDiff, AutoMooncake, AutoEnzyme
using ADTypes: AutoReactant
export AutoForwardDiff, AutoReverseDiff, AutoMooncake, AutoEnzyme, AutoReactant

using EnzymeCore: Forward, Reverse
export Forward, Reverse

using LinearAlgebra: I, Diagonal, Symmetric
export I, Diagonal, Symmetric

end # module WrenCore

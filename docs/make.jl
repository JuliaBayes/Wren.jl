# Accept PalmerPenguins download
ENV["DATADEPS_ALWAYS_ACCEPT"] = "true"

using Wren
using WrenCore
using WrenDists
using Documenter
using DocumenterCodeBlocks
using DocumenterInterLinks
using DocumenterMermaid
using DocumenterSnippets

# To get docstrings from extensions / dependencies, we need to load them
using MCMCProgress
import Pathfinder
import PosteriorDB
using ParallelMCMC: ParallelMCMC, ParallelMALASampler
# For the signature of `ParallelMCMC.sample` in the API reference.
import Random

links = InterLinks(
    "DynamicHMC" => "https://www.tamaspapp.eu/DynamicHMC.jl/dev/",
    "FlexiChains" => "https://juliabayes.org/FlexiChains.jl/stable/",
    "MCMCProgress" => "https://juliabayes.org/MCMCProgress.jl/stable/",
    "Pathfinder" => "https://mlcolab.github.io/Pathfinder.jl/stable/",
    "Plaice" => "https://juliabayes.org/Plaice.jl/stable/",
    "VarNames" => "https://juliabayes.org/VarNames.jl/stable/",
)
snippets = Snippets(; gallery="../gallery/src")

MAX_HTML_SIZE = 400 * 1024 # 400 KB

# We don't want to show every gallery page in the sidebar as it'll get quite cramped.
# Only show it if it's the index, or one that we're on.
hidden_gallery_pages = Documenter.hide.([
    "gallery/$f" for f in readdir(joinpath(@__DIR__, "src", "gallery")) if
    endswith(f, ".md") && f != "index.md"
])

makedocs(;
    sitename="Wren.jl",
    # Explicitly pass an empty `inventory_version` to silence warnings when building docs.
    # This has no effect on deployed docs (i.e. on GitHub Pages) since Documenter will
    # automatically detect the inventory version from the git tag. See
    # https://github.com/JuliaDocs/Documenter.jl/pull/2449
    format=Documenter.HTML(;
        inventory_version="",
        assets=["assets/custom.css"],
        size_threshold=MAX_HTML_SIZE,
        size_threshold_warn=MAX_HTML_SIZE,
    ),
    modules=[
        Wren,
        WrenCore,
        WrenDists,
        Base.get_extension(Wren, :WrenParallelMCMCExt),
        Base.get_extension(Wren, :WrenPathfinderExt),
        Base.get_extension(WrenCore, :WrenCoreFlexiChainsExt),
        Base.get_extension(WrenCore, :WrenCorePosteriorDBExt),
        MCMCProgress,
    ],
    checkdocs_ignored_modules=[MCMCProgress],
    pages=[
        "index.md",
        "Tutorials" => [
            "tutorials/beginner.md",
            "tutorials/defining_models.md",
            "tutorials/using_models.md",
            "tutorials/distributions.md",
            "tutorials/submodels.md",
            "tutorials/mcmc.md",
            "tutorials/workflow.md",
            "tutorials/bayesian-cnn.md",
        ],
        "How-tos" => [
            "howtos/vecmodel.md",
            "howtos/benchmarking.md",
            "howtos/tracked-quantities.md",
            "howtos/mcmcprogress.md",
            "howtos/optimization.md",
            "howtos/pathfinder.md",
            "howtos/parallelmcmc.md",
            "howtos/posteriordb.md",
            "howtos/custom-distributions.md",
        ],
        "Gallery" => ["gallery/index.md", hidden_gallery_pages...],
        "Explanations" => [
            "explanations/enzyme.md",
            "explanations/reactant.md",
            "explanations/batch.md",
            "explanations/compilation.md",
        ],
        "Contributing" => [
            "contributing/contribute.md",
            "contributing/ai.md",
            "contributing/testing.md",
            "contributing/maintainers.md",
        ],
        "Reference" =>
            ["reference/syntax.md", "reference/distributions.md", "reference/api.md"],
    ],
    checkdocs=:exports,
    warnonly=false,
    doctest=false,
    plugins=[CodeBlocks(), links, snippets],
)

Documenter.deploydocs(;
    repo="github.com/JuliaBayes/Wren.jl",
    target="build",
    push_preview=true,
    # The docs cover all three packages but are versioned by Wren's releases, which are
    # tagged by TagBot as e.g. `Wren-v0.1.0`. Documenter strips the prefix, so the docs
    # for that tag go into the `v0.1.0` folder.
    tag_prefix="Wren-",
)

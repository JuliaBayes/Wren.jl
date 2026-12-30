import ForwardDiff, Enzyme, Mooncake
using LinearAlgebra: BLAS
using Printf: @sprintf
using StableRNGs: StableRNG
using Test: @test, @testset
using WrenCore

const ADTYPES = (; Enzyme=AutoEnzyme(; mode=Reverse), Mooncake=AutoMooncake())

function select_models(matching)
    matching === nothing && return MODELS
    selected = filter(MODELS) do (name, model)
        occursin(matching, name)
    end
    isempty(selected) && throw(ArgumentError("no gallery models match $matching"))
    return selected
end

function test(; matching=nothing)
    selected = select_models(matching)
    @testset verbose=true "gallery" begin
        @testset "$name" for (name, model) in selected
            @testset "$adname" for (adname, adtype) in pairs(ADTYPES)
                @test test_ad(
                    model,
                    adtype;
                    latent_source=FromPrior(StableRNG(468)),
                    verbose=false,
                ) isa ADTestResult
            end
        end
    end
end

function format_time(t)
    value, unit = if t < 1e-6
        (t * 1e9, "ns")
    elseif t < 1e-3
        (t * 1e6, "μs")
    elseif t < 1
        (t * 1e3, "ms")
    else
        (t, "s")
    end
    digits = value < 10 ? 2 : value < 100 ? 1 : 0
    return @sprintf("%.*f %s", digits, value, unit)
end
shorten(s, width) = textwidth(s) <= width ? s : first(s, width - 1) * "…"
const MAX_MODEL_WIDTH = 40

function bench(; matching=nothing)
    BLAS.set_num_threads(1) # for reliability.
    selected = select_models(matching)

    header = ["", "Model", "Parameters", "Primal", map(string, keys(ADTYPES))...]
    names = first.(selected)
    widths = [
        ndigits(length(names));
        min(MAX_MODEL_WIDTH, maximum(textwidth, [header[2]; names]));
        [max(textwidth(h), 7) for h in header[3:end]]
    ]

    function print_row(row)
        cells = [
            i == 2 ? rpad(shorten(cell, widths[i]), widths[i]) : lpad(cell, widths[i])
            for (i, cell) in enumerate(row)
        ]
        println(join(cells, "  "))
        flush(stdout)
    end

    n = length(selected)
    println("benchmarking $n model$(n == 1 ? "" : "s")\n")
    print_row(header)
    for (i, (name, model)) in enumerate(selected)
        results = [benchmark_model(model; lp_and_grad=adtype) for adtype in ADTYPES]
        print_row([
            string(i),
            name,
            string(first(results).vecmodel.dimension),
            format_time(first(results).lp_bench.time),
            map(r -> format_time(r.lp_and_grad_bench.time), results)...,
        ])
    end
    return nothing
end

const USAGE = "usage: julia --project=gallery -m WrenGallery (--test | --bench) [--matching REGEX]"
function (@main)(args)
    runner = nothing
    matching = nothing
    i = 1
    while i <= length(args)
        arg = args[i]
        if arg in ("--test", "--bench") && runner === nothing
            runner = arg == "--test" ? test : bench
        elseif arg == "--matching" && matching === nothing && i < length(args)
            matching = Regex(args[i+1])
            i += 1
        else
            throw(ArgumentError(USAGE))
        end
        i += 1
    end
    runner === nothing && throw(ArgumentError(USAGE))
    runner(; matching)
    return nothing
end

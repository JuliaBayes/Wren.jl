using ParallelTestRunner
using WrenDists

# Each `.jl` file in this directory (and its subdirectories) is run as a separate test, in
# its own worker process. Run with `--help` to see the available options; for example,
# `Pkg.test("WrenDists"; test_args=["univariate/normal"])` runs a single file.
runtests(WrenDists, ARGS; testsuite=find_tests(@__DIR__))

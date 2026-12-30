using ParallelTestRunner
using WrenCore

# Each `.jl` file in this directory (and its subdirectories) is run as a separate test, in
# its own worker process. Run with `--help` to see the available options; for example,
# `Pkg.test("WrenCore"; test_args=["batch/normal"])` runs a single file.
runtests(WrenCore, ARGS; testsuite=find_tests(@__DIR__))

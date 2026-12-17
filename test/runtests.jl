using ITensorNetworksNext: ITensorNetworksNext
using ParallelTestRunner: find_tests, parse_args, runtests

# `--devices=cpu,cuda` selects the array types the tests run on (see `setup.jl`). Workers start
# with empty `ARGS`, so it reaches them through the environment.
args = parse_args(ARGS; custom = ["devices"])
devices = args.custom["devices"]
env = if isnothing(devices)
    Pair{String, String}[]
else
    ["ITENSORNETWORKSNEXT_TEST_DEVICES" => something(devices)]
end

testsuite = filter(find_tests(@__DIR__)) do (name, _)
    return startswith(name, "test_") && !contains(name, "setup")
end
examplesdir = joinpath(@__DIR__, "..", "examples")
for file in readdir(examplesdir)
    (endswith(file, ".jl") && !endswith(file, "_notest.jl")) || continue
    testsuite["examples/$(chopsuffix(file, ".jl"))"] =
        :(include($(joinpath(examplesdir, file))))
end

runtests(ITensorNetworksNext, args; testsuite, env)

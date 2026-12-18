using Adapt: adapt

# Array types the device tests loop over: `test_devices` if `runtests.jl` defined it from
# `--devices`, otherwise "cpu". "cpu" gives `Array` and `JLArray` and "cuda" gives `CuArray`, so
# `test_args = ["--devices=cuda"]` runs those tests on the GPU only.
const devices = let names = @isdefined(test_devices) ? test_devices : ["cpu"]
    unknown = setdiff(names, ["cpu", "cuda"])
    isempty(unknown) ||
        error("unknown test devices $unknown; expected \"cpu\" or \"cuda\"")
    names
end

const arraytypes = Any[]
if "cpu" in devices
    push!(arraytypes, Array)
    using JLArrays: JLArray
    push!(arraytypes, JLArray)
end
if "cuda" in devices
    using CUDA: CUDA, CuArray
    CUDA.functional() || error("test device \"cuda\" requested, but CUDA is not functional")
    push!(arraytypes, CuArray)
end

module ITensorNetworksNext

if VERSION >= v"1.11.0-DEV.469"
    eval(
        Meta.parse(
            "public apply_operator, apply_operators, apply_operators!"
        )
    )
end

include("utils.jl")
include("select_algorithm.jl")
include("AlgorithmsInterfaceExtensions/AlgorithmsInterfaceExtensions.jl")
include("abstracttensornetwork.jl")
include("tensornetwork.jl")
include("itensornetworkoperator.jl")
include("bilinearforms/abstractquadraticformnetwork.jl")
include("bilinearforms/normnetwork.jl")
include("bilinearforms/quadraticformnetwork.jl")
include("ITensorNetworkGenerators/ITensorNetworkGenerators.jl")
include("contraction_tree.jl")
include("prod_tensors.jl")

include("beliefpropagation/messagecache.jl")
include("beliefpropagation/beliefpropagation.jl")

include("apply/apply_operators.jl")

end

using DataGraphs: DataGraphs, get_vertex_data, is_vertex_assigned
using Dictionaries: Dictionaries, Dictionary
using Graphs: Graphs, AbstractGraph, edges, vertices
using ITensorBase: ITensorBase, NamedTensorOperator, inputnames, names, nametype, operator,
    outputnames, state
using NamedGraphs: NamedGraphs, decoded_vertex, encoded_graph, encoded_vertex

"""
    struct ITensorNetworkOperator{T, V, I, P} <: AbstractITensorNetwork{T, V}

The network equivalent of `ITensorBase.ITensorOperator`: a tensor network of type
`P <: AbstractITensorNetwork{T, V}` together with a pairing of its dangling index names,
stored as a map from each output name to its input name. Applying the operator contracts over
the input names and leaves the output names.

The output and input of each pair must sit on the same vertex. Indexing returns the vertex
tensor wrapped as an `ITensorOperator` carrying the pairs at that vertex.
"""
struct ITensorNetworkOperator{T, V, I, P <: AbstractITensorNetwork{T, V}} <:
    AbstractITensorNetwork{T, V}
    parent::P
    pairing::Dictionary{I, I}
    function ITensorNetworkOperator(
            parent::AbstractITensorNetwork{T, V}, outputnames, inputnames
        ) where {T, V}
        I = nametype(T)
        outputnames = collect(I, outputnames)
        inputnames = collect(I, inputnames)
        check_input(ITensorNetworkOperator, parent, outputnames, inputnames)
        pairing = Dictionary(outputnames, inputnames)
        return new{T, V, I, typeof(parent)}(parent, pairing)
    end
end

function check_input(::Type{<:ITensorNetworkOperator}, parent, outputnames, inputnames)
    if length(outputnames) != length(inputnames)
        throw(
            ArgumentError(
                "Operator `outputnames` and `inputnames` must have equal length " *
                    "(positional pairing), got $(length(outputnames)) and " *
                    "$(length(inputnames))."
            )
        )
    end
    seen = sizehint!(Set{eltype(outputnames)}(), length(outputnames) + length(inputnames))
    for opname in Iterators.flatten((outputnames, inputnames))
        if opname ∈ seen
            throw(
                ArgumentError("each operator output and input name must appear only once.")
            )
        end
        push!(seen, opname)
    end
    for (output, input) in zip(outputnames, inputnames)
        outputvertices = dimnamevertices(parent, output)
        inputvertices = dimnamevertices(parent, input)
        for (opname, opvertices) in ((output, outputvertices), (input, inputvertices))
            nvertices = length(opvertices)
            if nvertices != 1
                throw(
                    ArgumentError(
                        "operator dim name $opname is associated with $nvertices vertices " *
                            "in the tensor network; an operator leg must be a dangling index."
                    )
                )
            end
        end
        if only(outputvertices) != only(inputvertices)
            throw(
                ArgumentError(
                    "operator output $output and its paired input $input must sit on " *
                        "the same vertex."
                )
            )
        end
    end
    return nothing
end

function ITensorBase.operator(tn::AbstractITensorNetwork, outputnames, inputnames)
    return ITensorNetworkOperator(tn, outputnames, inputnames)
end

function Base.eltype(::Type{<:ITensorNetworkOperator{T, V, I}}) where {T, V, I}
    return NamedTensorOperator{I, T}
end

# ====================================== Graphs.jl ======================================= #

Graphs.edges(op::ITensorNetworkOperator) = edges(state(op))
Graphs.vertices(op::ITensorNetworkOperator) = vertices(state(op))

# ==================================== NamedGraphs.jl ==================================== #

function NamedGraphs.encoded_vertex(op::ITensorNetworkOperator, vertex)
    return encoded_vertex(state(op), vertex)
end
function NamedGraphs.decoded_vertex(op::ITensorNetworkOperator, code::Integer)
    return decoded_vertex(state(op), code)
end
NamedGraphs.encoded_graph(op::ITensorNetworkOperator) = encoded_graph(state(op))

# ==================================== DataGraphs.jl ===================================== #

# Both names of a pair sit on one vertex, so the pairs whose output is on `vertex` are its pairing.
function DataGraphs.get_vertex_data(op::ITensorNetworkOperator, vertex)
    tensor = state(op)[vertex]
    outputs = filter(name -> haskey(op.pairing, name), names(tensor))
    return operator(tensor, outputs, [op.pairing[output] for output in outputs])
end

function DataGraphs.is_vertex_assigned(op::ITensorNetworkOperator, vertex)
    return is_vertex_assigned(state(op), vertex)
end

# =================================== Dictionaries.jl ==================================== #

Dictionaries.issettable(::ITensorNetworkOperator) = false
Dictionaries.isinsertable(::ITensorNetworkOperator) = false

# ====================================== interface ======================================= #

ITensorBase.state(op::ITensorNetworkOperator) = op.parent
Base.parent(op::ITensorNetworkOperator) = state(op)
ITensorBase.outputnames(op::ITensorNetworkOperator) = collect(keys(op.pairing))
ITensorBase.inputnames(op::ITensorNetworkOperator) = collect(op.pairing)

function operator_support(tn::AbstractGraph, op::ITensorNetworkOperator)
    return operator_support_names(tn, inputnames(op))
end

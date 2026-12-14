using DataGraphs: DataGraphs, get_vertex_data, is_vertex_assigned
using Dictionaries: Dictionaries, Indices, isinsertable, issettable
using Graphs: Graphs, edges, vertices
using ITensorBase: ITensorBase, conj, inds, nametype, rename
using NamedGraphs: NamedGraphs, decoded_vertex, encoded_graph, encoded_vertex

"""
    abstract type AbstractQuadraticFormNetwork{T, V, I} <: AbstractITensorNetwork{T, V}

Supertype of the lazy multi-layer networks built from a ket layer of type
`ITensorNetwork{T, V, I}` and a ket→bra index name mapping.

A subtype implements [`ketnetwork`](@ref) and [`branamemap`](@ref), from which the graph
structure, [`braname`](@ref), [`kettensor`](@ref) and [`bratensor`](@ref) are defined, and,
where it has an operator layer, [`operatornetwork`](@ref) and [`operatortensor`](@ref). The layers as whole networks are returned by [`ketnetwork`](@ref),
[`branetwork`](@ref) and [`operatornetwork`](@ref).
"""
abstract type AbstractQuadraticFormNetwork{T, V, I} <: AbstractITensorNetwork{T, V} end

# The checks on a ket→bra name map shared by the quadratic-form constructors; `layers` are the
# networks other than `ket` whose index names a bra name must not reuse.
function check_branamemap(ket, braname, layers...)
    # avoid `issubset`, as copies `keys(braname)::Indices` into a `Set`
    if !all(in(keys(braname)), eachinternalname(ket))
        error("every internal name of the ket layer must have a bra name.")
    end
    return check_branames(ket, braname, layers...)
end

function check_branames(ket, braname, layers...)
    # avoid `allunique`, as grows a `Set` from empty
    seen = Indices{eltype(braname)}(; sizehint = length(braname))
    for name in braname
        if name ∈ seen
            error("the bra names of a quadratic-form network must be distinct.")
        end
        insert!(seen, name)
        if hasname(ket, name) || any(layer -> hasname(layer, name), layers)
            error("bra name $name is already an index name of another layer.")
        end
    end
    return nothing
end

# ====================================== Graphs.jl ======================================= #

Graphs.edges(qf::AbstractQuadraticFormNetwork) = edges(ketnetwork(qf))
Graphs.vertices(qf::AbstractQuadraticFormNetwork) = vertices(ketnetwork(qf))

# ==================================== NamedGraphs.jl ==================================== #

function NamedGraphs.encoded_vertex(qf::AbstractQuadraticFormNetwork, vertex)
    return encoded_vertex(ketnetwork(qf), vertex)
end
function NamedGraphs.decoded_vertex(qf::AbstractQuadraticFormNetwork, code::Integer)
    return decoded_vertex(ketnetwork(qf), code)
end
NamedGraphs.encoded_graph(qf::AbstractQuadraticFormNetwork) = encoded_graph(ketnetwork(qf))

# ==================================== DataGraphs.jl ===================================== #

function DataGraphs.is_vertex_assigned(qf::AbstractQuadraticFormNetwork, vertex)
    return isassigned(ketnetwork(qf), vertex)
end

# =================================== Dictionaries.jl ==================================== #

Dictionaries.issettable(::AbstractQuadraticFormNetwork) = false
Dictionaries.isinsertable(::AbstractQuadraticFormNetwork) = false

# ====================================== interface ======================================= #

# The name type of the indices, the same as the ket network's.
function ITensorBase.nametype(
        ::Type{<:AbstractQuadraticFormNetwork{T, V, I}}
    ) where {T, V, I}
    return I
end
ITensorBase.nametype(qf::AbstractQuadraticFormNetwork) = nametype(typeof(qf))

"""
    braname(qf::AbstractQuadraticFormNetwork, name)

The bra-layer index name corresponding to the ket-layer index name `name`.
"""
function braname(qf::AbstractQuadraticFormNetwork, name)
    if !hasname(ketnetwork(qf), name)
        error("index name $name not found underlying tensor network.")
    end
    # A name absent from the map has no separate bra copy and maps to itself: an external index of a
    # norm network, or an external index a quadratic form's operator does not act on.
    return get(branamemap(qf), name, name)
end

"""
    branamemap(qf::AbstractQuadraticFormNetwork)

The ket→bra name map, holding a bra name for each ket index name that has a separate bra copy.
"""
function branamemap end

"""
    kettensor(qf::AbstractQuadraticFormNetwork, vertex)

The ket-layer tensor at `vertex`.
"""
kettensor(qf::AbstractQuadraticFormNetwork, vertex) = ketnetwork(qf)[vertex]

"""
    operatortensor(qf::AbstractQuadraticFormNetwork, vertex)

The operator-layer tensor at `vertex`, with its index names renamed so that its input legs
meet the ket layer and its output legs meet the bra layer.
"""
function operatortensor end

function conj_bratensor(qf::AbstractQuadraticFormNetwork, vertex)
    return rename(n -> braname(qf, n), kettensor(qf, vertex))
end

"""
    bratensor(qf::AbstractQuadraticFormNetwork, vertex)

The bra-layer tensor at `vertex`.
"""
bratensor(qf::AbstractQuadraticFormNetwork, vertex) = conj(conj_bratensor(qf, vertex))

"""
    ketnetwork(qf::AbstractQuadraticFormNetwork)

The ket-layer network of `qf`.
"""
function ketnetwork end

"""
    operatornetwork(qf::AbstractQuadraticFormNetwork)

The operator-layer network of `qf`, for a subtype that has an operator layer.
"""
function operatornetwork end

"""
    branetwork(qf::AbstractQuadraticFormNetwork)

The bra-layer network of `qf`. Unless a subtype stores its bra layer as a network, this is a
`BraView`, whose tensors are built by [`bratensor`](@ref) when accessed.
"""
branetwork(qf::AbstractQuadraticFormNetwork) = BraView(qf)

"""
    struct BraView{T, V, I, P <: AbstractQuadraticFormNetwork{T, V, I}} <: AbstractITensorNetwork{T, V}

The bra layer of the quadratic-form network `parent(view)`, with each vertex tensor built by
[`bratensor`](@ref) when accessed. Its graph structure and mutability are those of the parent.
"""
struct BraView{T, V, I, P <: AbstractQuadraticFormNetwork{T, V, I}} <:
    AbstractITensorNetwork{T, V}
    parent::P
    function BraView(parent::AbstractQuadraticFormNetwork{T, V, I}) where {T, V, I}
        return new{T, V, I, typeof(parent)}(parent)
    end
end

Base.parent(nnv::BraView) = nnv.parent

# ==================================== DataGraphs.jl ===================================== #

DataGraphs.get_vertex_data(nnv::BraView, vertex) = bratensor(parent(nnv), vertex)
function DataGraphs.is_vertex_assigned(nnv::BraView, vertex)
    return is_vertex_assigned(parent(nnv), vertex)
end

# ==================================== ITensorBase.jl ==================================== #

function ITensorBase.inds(nnv::BraView, vertex)
    return conj.(inds(conj_bratensor(parent(nnv), vertex)))
end

function ITensorBase.names(nnv::BraView, vertex)
    nn = parent(nnv)
    return map(Base.Fix1(braname, nn), names(ketnetwork(nn), vertex))
end

# ====================================== Graphs.jl ======================================= #

Graphs.edges(nnv::BraView) = edges(parent(nnv))
Graphs.vertices(nnv::BraView) = vertices(parent(nnv))

# ==================================== NamedGraphs.jl ==================================== #

function NamedGraphs.encoded_vertex(nnv::BraView, vertex)
    return encoded_vertex(parent(nnv), vertex)
end
function NamedGraphs.decoded_vertex(nnv::BraView, code::Integer)
    return decoded_vertex(parent(nnv), code)
end
NamedGraphs.encoded_graph(nnv::BraView) = encoded_graph(parent(nnv))

# =================================== Dictionaries.jl ==================================== #

Dictionaries.issettable(nnv::BraView) = issettable(parent(nnv))
Dictionaries.isinsertable(nnv::BraView) = isinsertable(parent(nnv))

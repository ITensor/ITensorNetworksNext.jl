using DataGraphs: DataGraphs, AbstractDataGraph, AbstractVertexDataGraph, edge_data,
    set_vertex_data!, underlying_graph, underlying_graph_type, vertex_data
using Graphs: Graphs, AbstractEdge, AbstractGraph, add_edge!, add_vertex!, dst, edges,
    edgetype, ne, neighbors, nv, rem_edge!, src, vertices
using ITensorBase: ITensorBase, ITensorOperator, NamedUnitRange, inds, inputnames, name,
    names, nametype, prime, uniquename, unnamedtype
using LinearAlgebra: LinearAlgebra
using MacroTools: @capture
using NamedGraphs:
    NamedGraphs, NamedGraph, add_edges!, not_implemented, similar_graph, vertextype
using TensorAlgebra: trivialrange

abstract type AbstractITensorNetwork{T, V} <: AbstractVertexDataGraph{T, V} end

# ====================================== Graphs.jl ======================================= #

# Need to be careful about removing edges from tensor networks in case there is a bond
Graphs.rem_edge!(::AbstractITensorNetwork, _edge) = not_implemented()

# Overload if needed
Graphs.is_directed(::Type{<:AbstractITensorNetwork}) = false

# ==================================== NamedGraphs.jl ==================================== #

function NamedGraphs.similar_graph(::AbstractITensorNetwork, VD::Type, vertices)
    return ITensorNetwork{VD}(undef, collect(vertices))
end

# ==================================== DataGraphs.jl ===================================== #

function DataGraphs.underlying_graph(tn::AbstractITensorNetwork)
    ug = NamedGraph(vertices(tn))
    add_edges!(ug, edges(tn))
    return ug
end

# ====================================== interface ======================================= #

ITensorBase.inds(tn::AbstractITensorNetwork, v) = inds(tn[v])
Base.axes(tn::AbstractITensorNetwork, v) = axes(tn[v])
ITensorBase.names(tn::AbstractITensorNetwork, v) = names(tn[v])

internalinds(tn::AbstractGraph, edge::Pair) = internalinds(tn, edgetype(tn)(edge))
# Pick the internal indices from the `src` side, identified by name match with `dst`.
# A range-strict intersection (`inds(src) ∩ inds(dst)`) would drop graded internal indices
# whose two endpoints carry dual-related ranges.
function internalinds(tn::AbstractGraph, edge::AbstractEdge)
    ln = internalnames(tn, edge)
    return [i for i in inds(tn, src(edge)) if name(i) in ln]
end

function internalaxes(tn::AbstractGraph, edge::Pair)
    return internalaxes(tn, edgetype(tn)(edge))
end
function internalaxes(tn::AbstractGraph, edge::AbstractEdge)
    ln = internalnames(tn, edge)
    return Tuple(ax for ax in axes(tn, src(edge)) if name(ax) in ln)
end
function internalnames(tn::AbstractGraph, edge::Pair)
    return internalnames(tn, edgetype(tn)(edge))
end
function internalnames(tn::AbstractGraph, edge::AbstractEdge)
    dstnames = names(tn, dst(edge))
    return [n for n in names(tn, src(edge)) if n in dstnames]
end
function eachinternalname(tn::AbstractGraph)
    return Iterators.flatten(internalnames(tn, e) for e in edges(tn))
end

function externalinds(tn::AbstractGraph, v)
    s = inds(tn, v)
    for v′ in neighbors(tn, v)
        s = setdiff(s, inds(tn, v′))
    end
    return s
end
function externalaxes(tn::AbstractGraph, v)
    s = axes(tn, v)
    for v′ in neighbors(tn, v)
        s = setdiff(s, axes(tn, v′))
    end
    return Tuple(s)
end
function externalnames(tn::AbstractGraph, v)
    s = names(tn, v)
    for v′ in neighbors(tn, v)
        s = setdiff(s, names(tn, v′))
    end
    return s
end

# Return the vertices whose tensors carry the index name `name`
function namevertices(tn::AbstractGraph, name)
    return Indices(filter(v -> name ∈ names(tn, v), vertices(tn)))
end

function hasname(tn::AbstractGraph, name)
    for v in vertices(tn)
        if name ∈ names(tn, v)
            return true
        end
    end
    return false
end

hasind(tn::AbstractGraph, ind) = hasname(tn, name(ind))

function insert_edge_ind!(tn::AbstractGraph, e::AbstractEdge)
    T = eltype(inds(tn, src(e)))
    internalind = NamedUnitRange(trivialrange(unnamedtype(T)), uniquename(nametype(T)))
    insert_edge_ind!(tn, e, internalind)
    return tn
end
function insert_edge_ind!(tn::AbstractGraph, e::AbstractEdge, internalind)
    x = similar(tn[src(e)], (internalind,))
    fill!(x, true)

    tn[src(e)] *= x
    tn[dst(e)] *= conj(x)

    return tn
end

function operator_support(tn::AbstractGraph, op::ITensorOperator)
    return names_support(tn, inputnames(op))
end

# Shared with the `ITensorNetworkOperator` method, which is defined alongside that type
# because it is not yet known at this point in the include order.
function names_support(tn::AbstractGraph, opnames)
    support = Indices{vertextype(tn)}()

    for name in opnames
        vertices = namevertices(tn, name)

        if length(vertices) > 1
            throw(
                ArgumentError(
                    "operator index name $name associated with multiple vertices in tensor network."
                )
            )
        end

        union!(support, vertices)
    end

    return support
end

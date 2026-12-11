using Dictionaries: Dictionary, Indices
using ITensorBase: inputnames, outputnames, rename, state
using ITensorNetworksNext

"""
    struct QuadraticFormNetwork{T, V, I, O} <: AbstractQuadraticFormNetwork{T, V, I}

Lazy wrapper representing the quadratic form `⟨tn|op|tn⟩` of `tn::ITensorNetwork{T, V, I}`
sandwiched around the operator layer `op::ITensorNetworkOperator`, together with a per-index
ket→bra name mapping that, for each index in the ket layer, defines the name of the
corresponding index in the bra layer.

The operator layer must be defined on every vertex of `tn`. Its input names are ket index
names, and each paired output name is renamed to the bra layer, so the operator's remaining
index names must be distinct from every index name of `tn`.
"""
struct QuadraticFormNetwork{T, V, I, O <: ITensorNetworkOperator} <:
    AbstractQuadraticFormNetwork{T, V, I}
    ket::ITensorNetwork{T, V, I}
    operator::O
    braname::Dictionary{I, I}
    function QuadraticFormNetwork(
            operator::ITensorNetworkOperator,
            ket::ITensorNetwork{T, V, I},
            map::Dictionary{I, I}
        ) where {T, V, I}
        check_input(QuadraticFormNetwork, ket, operator, map)
        return new{T, V, I, typeof(operator)}(ket, operator, map)
    end
    global function _QuadraticFormNetwork(
            operator::ITensorNetworkOperator,
            ket::ITensorNetwork{T, V, I},
            map::Dictionary{I, I}
        ) where {T, V, I}
        return new{T, V, I, typeof(operator)}(ket, operator, map)
    end
end

function check_input(::Type{<:QuadraticFormNetwork}, ket, operator, braname)
    check_operator(ket, operator)
    if !all(in(keys(braname)), eachinputname(operator))
        error("every operator input name must have a bra name.")
    end
    return check_branamemap(ket, braname, state(operator))
end

function check_operator(ket, operator)
    # avoid `issetequal`, as copies both `Indices` into `Set`s
    opvertices, ketvertices = vertices(operator), vertices(ket)
    if length(opvertices) != length(ketvertices) || !all(in(ketvertices), opvertices)
        error("the operator layer must be defined on every vertex of the ket layer.")
    end
    inputs = Indices{nametype(ket)}(eachinputname(operator))
    for input in inputs
        if !has_dimname(ket, input)
            error("operator input name $input is not an index name of the ket layer.")
        end
        # An operator input sits on exactly one vertex, so `==` needs no set comparison.
        if dimnamevertices(ket, input) != dimnamevertices(state(operator), input)
            error("operator input name $input must be a ket site index on the same vertex.")
        end
    end
    for vertex in vertices(operator), name in names(state(operator), vertex)
        if has_dimname(ket, name) && name ∉ inputs
            error("operator index name $name is not an input but is a ket index name.")
        end
    end
    return nothing
end

function Base.eltype(::Type{<:QuadraticFormNetwork})
    return error(
        "`eltype` of a `QuadraticFormNetwork` is not defined, since the triple-layer tensor \
        at a vertex has no representation of its own. Use `kettensor`, `operatortensor` and \
        `bratensor` to reach the individual layers."
    )
end

# ==================================== DataGraphs.jl ===================================== #

function DataGraphs.get_vertex_data(qf::QuadraticFormNetwork, vertex)
    return error(
        "Indexing a `QuadraticFormNetwork` is not defined, since the triple-layer tensor at \
        a vertex has no representation of its own. Use `kettensor`, `operatortensor` and \
        `bratensor` to reach the individual layers."
    )
end

function DataGraphs.is_vertex_assigned(qf::QuadraticFormNetwork, vertex)
    return isassigned(ketnetwork(qf), vertex) && isassigned(operatornetwork(qf), vertex)
end

# ====================================== interface ======================================= #

ketnetwork(qf::QuadraticFormNetwork) = qf.ket
branamemap(qf::QuadraticFormNetwork) = qf.braname
operatornetwork(qf::QuadraticFormNetwork) = qf.operator

# Each output name is renamed to the bra name of the input it is paired with, so the output legs
# meet the bra layer and the input legs meet the ket layer.
function operatortensor(qf::QuadraticFormNetwork, vertex)
    op = operatornetwork(qf)[vertex]
    replacements = [
        output => braname(qf, input) for
            (output, input) in zip(outputnames(op), inputnames(op))
    ]
    return rename(state(op), replacements...)
end

"""
    quadraticformnetwork([f::Base.Callable], op::ITensorNetworkOperator, tn::ITensorNetwork, [dangling])

Build the triple-layer network `⟨tn|op|tn⟩`, represented lazily as a `QuadraticFormNetwork`
object. Each ket index name in `union(eachlinkname(tn), eachinputname(op), dangling)` gets the bra
name `f(name)`, where `f` defaults to `derive_braname`, which primes the name, and `dangling`
is empty by default. An error is thrown if `op` does not fit `tn`, two bra names coincide or a
bra name is already an index name of `tn` or `op`.
To pass the ket→bra name map `braname` directly, use the constructor
`QuadraticFormNetwork(op, tn, braname)`, which also checks that `braname` includes every link
name of `tn` and every input name of `op`.
"""
function quadraticformnetwork(
        f::Base.Callable, op::ITensorNetworkOperator, tn::ITensorNetwork,
        dangling = nametype(tn)[]
    )
    check_operator(tn, op)
    names =
        union!(union!(Indices{nametype(tn)}(eachlinkname(tn)), eachinputname(op)), dangling)
    braname = narrow_map(f, names)
    # Every link and input name is a key by construction, so only the bra names need checking.
    check_branames(tn, braname, state(op))
    return _QuadraticFormNetwork(op, tn, braname)
end
function quadraticformnetwork(
        op::ITensorNetworkOperator, tn::ITensorNetwork, dangling = nametype(tn)[]
    )
    return quadraticformnetwork(derive_braname, op, tn, dangling)
end

module ITensorNetworksNextAdaptExt

using Adapt: Adapt, adapt
using Dictionaries: Indices
using Graphs: vertices
using ITensorNetworksNext:
    AbstractITensorNetwork, BraView, KetView, MessageCache, NormNetwork
using NamedGraphs: similar_graph

function Adapt.adapt_structure(to, tn::AbstractITensorNetwork)
    tensors = map(v -> adapt(to, tn[v]), Indices(vertices(tn)))
    tn_dst = similar_graph(tn, valtype(tensors), vertices(tn))
    copyto!(tn_dst, tensors)
    return tn_dst
end

function Adapt.adapt_structure(to, nn::NormNetwork)
    return NormNetwork(adapt(to, nn.ket), nn.braname)
end
Adapt.adapt_structure(to, nnv::KetView) = KetView(adapt(to, nnv.parent))
Adapt.adapt_structure(to, nnv::BraView) = BraView(adapt(to, nnv.parent))

Adapt.adapt_structure(to, cache::MessageCache) = map(adapt(to), cache)

end

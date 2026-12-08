module ITensorNetworksNextAdaptExt

using Adapt: Adapt, adapt
using Graphs: vertices
using ITensorNetworksNext: BraView, ITensorNetwork, KetView, MessageCache, NormNetwork
using NamedGraphs: vertextype

function Adapt.adapt_structure(to, tn::ITensorNetwork)
    tensors = map(adapt(to), tn.tensors)
    tn_dst = ITensorNetwork{valtype(tensors), vertextype(tn)}(undef, vertices(tn))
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

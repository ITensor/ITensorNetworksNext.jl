module ITensorNetworksNextAdaptExt

using Adapt: Adapt, adapt
using Graphs: vertices
using ITensorNetworksNext:
    AbstractITensorNetwork, BraView, KetView, MessageCache, NormNetwork
using NamedGraphs: similar_graph

function Adapt.adapt_structure(to, tn::AbstractITensorNetwork)
    T = Base.promote_op(adapt, typeof(to), valtype(tn))
    tn_dst = similar_graph(tn, T, vertices(tn))
    for v in vertices(tn)
        tn_dst[v] = adapt(to, tn[v])
    end
    return tn_dst
end

function Adapt.adapt_structure(to, nn::NormNetwork)
    return NormNetwork(adapt(to, nn.ket), nn.braname)
end
Adapt.adapt_structure(to, nnv::KetView) = KetView(adapt(to, nnv.parent))
Adapt.adapt_structure(to, nnv::BraView) = BraView(adapt(to, nnv.parent))

Adapt.adapt_structure(to, cache::MessageCache) = map(adapt(to), cache)

end

using Graphs: edges, vertices
using ITensorBase: Index, unnamed
using ITensorNetworksNext: BraView, ITensorNetwork, KetView, MessageCache, NormNetwork,
    messagecache, normnetwork, tensornetwork
using NamedGraphs: named_grid
using Test: @test, @testset

include("setup.jl")

@testset "Adapt (arraytype=$arrayt)" for arrayt in arraytypes
    dev = adapt(arrayt)
    g = named_grid((2, 2))
    tn = tensornetwork(v -> randn(Index(2)), vertices(g))

    tn_dev = dev(tn)
    @test tn_dev isa ITensorNetwork
    @test vertices(tn_dev) == vertices(tn)
    @test issetequal(edges(tn_dev), edges(tn))
    for v in vertices(tn)
        @test unnamed(tn_dev[v]) isa arrayt
        @test Array(unnamed(tn_dev[v])) == unnamed(tn[v])
    end

    nn = normnetwork(tn)
    nn_dev = dev(nn)
    @test nn_dev isa NormNetwork
    @test nn_dev.braname == nn.braname
    @test all(v -> unnamed(nn_dev.ket[v]) isa arrayt, vertices(nn))
    for View in (KetView, BraView)
        view_dev = dev(View(nn))
        @test view_dev isa View
        @test all(v -> unnamed(view_dev[v]) isa arrayt, vertices(nn))
    end

    cache = messagecache(e => randn(Index(2)) for e in edges(g))
    cache_dev = dev(cache)
    @test cache_dev isa MessageCache
    @test issetequal(edges(cache_dev), edges(cache))
    @test all(e -> unnamed(cache_dev[e]) isa arrayt, edges(cache))
end

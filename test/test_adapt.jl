using Adapt: adapt
using Graphs: edges, vertices
using ITensorBase: Index, unnamed
using ITensorNetworksNext: BraView, ITensorNetwork, KetView, MessageCache, NormNetwork,
    messagecache, normnetwork, tensornetwork
using JLArrays: JLArray
using NamedGraphs: named_grid
using Test: @test, @testset

@testset "Adapt" begin
    g = named_grid((2, 2))
    tn = tensornetwork(v -> randn(Index(2)), vertices(g))

    tn_jl = adapt(JLArray, tn)
    @test tn_jl isa ITensorNetwork
    @test vertices(tn_jl) == vertices(tn)
    @test issetequal(edges(tn_jl), edges(tn))
    for v in vertices(tn)
        @test unnamed(tn_jl[v]) isa JLArray
        @test Array(unnamed(tn_jl[v])) == unnamed(tn[v])
    end

    nn = normnetwork(tn)
    nn_jl = adapt(JLArray, nn)
    @test nn_jl isa NormNetwork
    @test nn_jl.braname == nn.braname
    @test all(v -> unnamed(nn_jl.ket[v]) isa JLArray, vertices(nn))
    for View in (KetView, BraView)
        view_jl = adapt(JLArray, View(nn))
        @test view_jl isa View
        @test all(v -> unnamed(view_jl[v]) isa JLArray, vertices(nn))
    end

    cache = messagecache(e => randn(Index(2)) for e in edges(g))
    cache_jl = adapt(JLArray, cache)
    @test cache_jl isa MessageCache
    @test issetequal(edges(cache_jl), edges(cache))
    @test all(e -> unnamed(cache_jl[e]) isa JLArray, edges(cache))
end

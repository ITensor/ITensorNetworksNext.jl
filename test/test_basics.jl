using Dictionaries: Indices
using Graphs: dst, edges, has_edge, ne, nv, src, vertices
using ITensorBase: Index
using ITensorNetworksNext: ITensorNetwork, externalinds, internalinds, tensornetwork
using NamedGraphs: arranged_edges, incident_edges, named_grid
using Test: @test, @testset

@testset "ITensorNetworksNext" begin
    @testset "Construct ITensorNetwork product state" begin
        dims = (3, 3)
        g = named_grid(dims)
        s = Dict(v => Index(2) for v in vertices(g))
        tn = tensornetwork(vertices(g)) do v
            return randn(s[v])
        end
        @test nv(tn) == 9
        @test ne(tn) == 0 # zero internal indices
        @test issetequal(vertices(tn), vertices(g))
        for v in vertices(tn)
            @test issetequal(externalinds(tn, v), [s[v]])
            @test axes(tn, v) == (s[v],)
        end
    end
    @testset "Construct ITensorNetwork partition function" begin
        dims = (3, 3)
        g = named_grid(dims)
        l = Dict(e => Index(2) for e in edges(g))
        l = merge(l, Dict(reverse(e) => l[e] for e in edges(g)))
        tn = tensornetwork(vertices(g)) do v
            is = map(e -> l[e], incident_edges(g, v))
            return randn(Tuple(is))
        end
        @test nv(tn) == 9
        @test ne(tn) == ne(g)
        @test issetequal(vertices(tn), vertices(g))
        @test issetequal(arranged_edges(tn), arranged_edges(g))
        for v in vertices(tn)
            @test isempty(externalinds(tn, v))
            @test axes(tn, v) == axes(tn[v])
            @test issetequal(axes(tn, v), [l[e] for e in incident_edges(g, v)])
        end
        for v1 in vertices(tn)
            for v2 in vertices(tn)
                v1 == v2 && continue
                haslink = !isempty(internalinds(tn, v1 => v2))
                @test haslink == has_edge(tn, v1 => v2)
            end
        end
        for e in edges(tn)
            @test only(internalinds(tn, e)) == l[e]
        end
    end
end

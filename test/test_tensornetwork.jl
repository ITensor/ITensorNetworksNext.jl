using DataGraphs:
    DataGraph, assigned_edge_data, assigned_vertex_data, underlying_graph, vertex_data
using Graphs: add_edge!, add_vertex!, dst, edges, edgetype, has_edge, has_vertex,
    is_directed, ne, nv, rem_edge!, rem_vertex!, src, vertices
using ITensorBase: Index, inds, name, operator
using ITensorNetworksNext: ITensorNetwork, eachinternalname, externalaxes, externalinds,
    externalnames, hasind, internalaxes, internalinds, internalnames, names_support,
    operator_support, tensornetwork
using NamedGraphs: convert_vertextype, incident_edges, named_grid, named_path_graph,
    similar_graph, subgraph, vertextype
using Test: @test, @test_throws, @testset

@testset "`ITensorNetwork`" begin
    @testset "Basics" begin
        g = named_grid((2, 2))
        tn = tensornetwork(vertices(g)) do _
            return randn(Index(2))
        end

        # `iterate` works (delegates to `vertex_data`).
        @test !isempty(collect(tn))
        # `keys` returns vertices.
        @test issetequal(keys(tn), vertices(tn))
        # `eltype` matches the eltype of the vertex data.
        @test eltype(tn) === eltype(vertex_data(tn))
        # `is_directed` is `false` for AbstractITensorNetwork.
        @test !is_directed(typeof(tn))

        # `show` MIME and default both succeed and mention vertices/edges.
        s_plain = sprint(show, MIME"text/plain"(), tn)
        @test occursin("vertices", s_plain)
        @test occursin("edge", s_plain)
        s_default = sprint(show, tn)
        @test occursin("vertices", s_default)

        # No internal indices so should have no edges
        @test ne(tn) == 0

        j = Index(2)
        tn[1, 1] = randn(j)
        tn[2, 1] = randn(j)

        # No internal indices so should have no edges
        @test ne(tn) == 1
        @test has_edge(tn, (1, 1) => (2, 1))

        # `setindex!` for edges is intentionally unimplemented.
        e = first(edges(tn))
        @test_throws MethodError tn[e] = randn(2, 2)
        @test_throws MethodError tn[src(e) => dst(e)] = randn(2, 2)

        # `rem_edge!` and `add_edge!` are intentionally unimplemented; they return
        # `false` without modifying the network.
        @test rem_edge!(tn, (1, 1) => (2, 1)) == false
        @test has_edge(tn, (1, 1) => (2, 1))
        @test ne(tn) == 1
        @test add_edge!(tn, (2, 1) => (2, 2)) == false
        @test !has_edge(tn, (2, 1) => (2, 2))
        @test ne(tn) == 1

        tn[1, 1] = randn(Index(2))
        tn[2, 1] = randn(Index(2))

        @test !has_edge(tn, (1, 1) => (2, 1))
        @test ne(tn) == 0

        @test rem_vertex!(tn, (2, 2))
        @test !has_vertex(tn, (2, 2))
        @test !rem_vertex!(tn, (2, 2))
        insert!(tn, (2, 2), randn(Index(2)))
        @test has_vertex(tn, (2, 2))
        @test isassigned(tn, (2, 2))

        links = DataGraph(named_path_graph(4))
        i = Index(2)
        j = Index(3)
        k = Index(4)
        links[1 => 2] = i
        links[2 => 3] = j
        links[3 => 4] = k

        tn = tensornetwork(vertices(links)) do v
            indices = map(e -> getindex(links, e), incident_edges(links, v))
            return randn(Tuple(indices))
        end

        @test hasind(tn, i)
        @test hasind(tn, j)
        @test hasind(tn, k)

        ip = Index(2)

        tn[1] = tn[1] * randn((i, ip))
        @test hasind(tn, ip)
        @test hasind(tn, j)
        @test hasind(tn, k)

        @test issetequal(inds(tn[1]), (ip,))
        @test issetequal(inds(tn[2]), (i, j))
        @test issetequal(inds(tn[3]), (j, k))
        @test issetequal(inds(tn[4]), (k,))
    end

    @testset "link and site functions" begin
        g = named_path_graph(3)
        l = Dict(e => Index(2) for e in edges(g))
        l = merge(l, Dict(reverse(e) => l[e] for e in edges(g)))
        s = Dict(v => Index(2) for v in vertices(g))
        tn = tensornetwork(vertices(g)) do v
            is = map(e -> l[e], incident_edges(g, v))
            return randn((s[v], is...))
        end

        E = edgetype(tn)
        @test internalinds(tn, 1 => 2) == [l[E(1 => 2)]]
        @test internalinds(tn, E(1 => 2)) == [l[E(1 => 2)]]

        @test internalaxes(tn, 1 => 2) == (l[E(1 => 2)],)
        @test internalaxes(tn, E(1 => 2)) == (l[E(1 => 2)],)

        @test internalnames(tn, 1 => 2) == [name(l[E(1 => 2)])]
        @test internalnames(tn, E(1 => 2)) == [name(l[E(1 => 2)])]
        @test issetequal(eachinternalname(tn), [name(l[e]) for e in edges(g)])

        @test externalinds(tn, 1) == [s[1]]
        @test externalaxes(tn, 2) == (s[2],)
        @test externalnames(tn, 3) == [name(s[3])]
    end

    @testset "`names_support` and `operator_support`" begin
        g = named_path_graph(3)
        l = Dict(e => Index(2) for e in edges(g))
        l = merge(l, Dict(reverse(e) => l[e] for e in edges(g)))
        s = Dict(v => Index(2) for v in vertices(g))
        tn = tensornetwork(vertices(g)) do v
            is = map(e -> l[e], incident_edges(g, v))
            return randn((s[v], is...))
        end

        @test issetequal(names_support(tn, [name(s[2])]), Set([2]))
        @test issetequal(names_support(tn, [name(s[1]), name(s[2])]), Set([1, 2]))
        @test isempty(names_support(tn, []))

        # A name that no tensor in the network carries contributes no vertex.
        @test isempty(names_support(tn, [name(Index(2))]))
        @test issetequal(names_support(tn, [name(s[3]), name(Index(2))]), Set([3]))

        # A internal index is carried by both endpoints of its edge.
        @test_throws ArgumentError names_support(tn, [name(l[first(edges(g))])])

        o12 = operator(randn(2, 2, 2, 2), (Index(2), Index(2)), (s[1], s[2]))
        @test issetequal(operator_support(tn, o12), Set([1, 2]))

        # Only the input names determine the support of an operator.
        o21 = operator(randn(2, 2), (s[1],), (s[2],))
        @test issetequal(operator_support(tn, o21), Set([2]))

        o_link = operator(randn(2, 2), (Index(2),), (l[first(edges(g))],))
        @test_throws ArgumentError operator_support(tn, o_link)
    end

    @testset "`subgraph`" begin
        g = named_grid((3,))

        l = Dict(e => Index(2) for e in edges(g))
        l = merge(l, Dict(reverse(e) => l[e] for e in edges(g)))

        tn = tensornetwork(vertices(g)) do v
            is = map(e -> l[e], incident_edges(g, v))
            return randn(Tuple(is))
        end

        sub_vs = [(1,), (2,)]
        subtn = subgraph(tn, sub_vs)
        @test subtn isa ITensorNetwork
        @test issetequal(vertices(subtn), sub_vs)
        @test has_edge(subtn, (1,) => (2,))
    end

    @testset "DataGraphs/NamedGraphs interface" begin
        dims = (3, 3)
        g = named_grid(dims)
        s = Dict(v => Index(2) for v in vertices(g))
        tn = tensornetwork(vertices(g)) do v
            return randn(s[v])
        end

        stn = similar_graph(tn)
        @test stn isa ITensorNetwork
        @test vertices(stn) == vertices(tn)
        @test edges(stn) == edges(tn)
        @test isempty(assigned_vertex_data(stn))
        @test isempty(assigned_edge_data(stn))

        stn = similar_graph(tn, vertices(tn))
        @test vertices(stn) == vertices(tn)
        @test ne(stn) == 0
        @test isempty(assigned_vertex_data(stn))
        @test isempty(assigned_edge_data(stn))

        stn = similar_graph(typeof(tn))
        @test nv(stn) == 0
        @test stn isa typeof(tn)

        stn = similar_graph(typeof(tn), vertices(tn))
        @test nv(stn) == nv(tn)
        @test ne(stn) == 0
        @test stn isa typeof(tn)

        ctn = convert_vertextype(Tuple{Float64, Float64}, tn)
        @test ctn isa ITensorNetwork
        @test vertextype(ctn) == Tuple{Float64, Float64}
        @test collect(vertex_data(ctn)) == collect(vertex_data(tn))
    end
end

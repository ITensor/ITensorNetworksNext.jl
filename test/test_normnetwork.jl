using DataGraphs: is_vertex_assigned
using Dictionaries: Dictionary, Indices, isinsertable, issettable
using Graphs: dst, edges, has_edge, neighbors, src, vertices
using ITensorBase: ITensor, Index, IndexName, inds, inputnames, name, names, nametype,
    outputnames, prime, setname, uniquename
using ITensorNetworksNext: BraView, Greedy, ITensorNetwork, NormNetwork,
    braket_internalnames, braname, branetwork, bratensor, conj_bratensor, contraction_tree,
    eachinternalname, externalnames, flatten_network, hasname, internalnames, ketnetwork,
    kettensor, namevertices, normnetwork, prod_tensors, similar_message_environment,
    tensornetwork
using LinearAlgebra: norm
using NamedGraphs: NamedEdge, incident_edges, named_grid, named_path_graph
using Test: @test, @test_throws, @testset

# Build a random `ITensorNetwork` state on the graph `g` with site dimension `d` and
# bond dimension `χ`.
function random_state(::Type{T}, g; d = 2, χ = 2) where {T}
    l = Dict(e => Index(χ) for e in edges(g))
    l = merge(l, Dict(reverse(e) => l[e] for e in edges(g)))
    s = Dict(v => Index(d) for v in vertices(g))
    tn = tensornetwork(vertices(g)) do v
        is = map(e -> l[e], incident_edges(g, v))
        return randn(T, (s[v], is...))
    end
    return tn, l, s
end

# A norm network carries no tensor at a vertex, so contracting it goes through the flattened
# network, whose two layers are separate operands.
contract_norm(nn) = prod_tensors(flatten_network(nn), Greedy())[]

@testset "`NormNetwork`" begin
    @testset "Basics" begin
        g = named_path_graph(3)
        tn, l, s = random_state(Float64, g)
        nn = normnetwork(tn)
        @test nn isa NormNetwork

        # The norm network shares the graph structure of the underlying network.
        @test issetequal(vertices(nn), vertices(tn))
        @test issetequal(edges(nn), edges(tn))

        # The double-layer tensor at a vertex has no representation, so neither indexing nor
        # `eltype` is defined.
        @test_throws ErrorException nn[1]
        @test_throws ErrorException eltype(nn)
        @test nametype(nn) === nametype(tn) === IndexName

        # Vertex data is assigned wherever the underlying network is.
        @test is_vertex_assigned(nn, 1)

        # The norm network is neither settable nor insertable (it is a lazy view).
        @test !issettable(nn)
        @test !isinsertable(nn)
    end

    @testset "kettensor / bratensor / conj_bratensor and the name map" begin
        g = named_path_graph(3)
        tn, l, s = random_state(Float64, g)
        nn = normnetwork(tn)

        # `kettensor` returns the underlying tensor untouched.
        @test kettensor(nn, 2) === tn[2]

        # External indices appear in a single tensor, so they are *not* renamed: the ket and
        # bra layers share them (they get contracted, forming the physical overlap).
        sname = name(s[2])
        @test braname(nn, sname) == sname
        @test sname in name.(inds(kettensor(nn, 2)))
        @test sname in name.(inds(conj_bratensor(nn, 2)))

        # Internal indices are shared by two tensors, so they *are* renamed in the bra layer
        # to keep the two layers' bonds distinct.
        lname = name(l[NamedEdge(1 => 2)])
        @test braname(nn, lname) != lname
        @test lname in name.(inds(kettensor(nn, 2)))
        @test !(lname in name.(inds(conj_bratensor(nn, 2))))
        @test braname(nn, lname) in name.(inds(conj_bratensor(nn, 2)))

        # `bra` is the elementwise conjugate of `conj_bratensor` and carries the same indices.
        @test inds(bratensor(nn, 2)) == inds(conj_bratensor(nn, 2))

        # Querying the name map with an index name absent from the network errors.
        @test_throws ErrorException braname(nn, name(Index(2)))
    end

    @testset "custom name map" begin
        g = named_path_graph(3)
        tn, l, s = random_state(Float64, g)

        # A user-supplied map dictates the bra-layer name for each internal index.
        custom = map(uniquename, Indices(eachinternalname(tn)))
        nn = NormNetwork(tn, custom)

        lname = name(l[NamedEdge(1 => 2)])
        @test braname(nn, lname) == custom[lname]
        @test braname(nn, lname) in name.(inds(conj_bratensor(nn, 2)))
    end

    @testset "default and function name maps" begin
        g = named_path_graph(3)
        tn, l, s = random_state(Float64, g)
        lname = name(l[NamedEdge(1 => 2)])

        # Two independently constructed norm networks agree on every bra name.
        @test braname(normnetwork(tn), lname) == prime(lname)
        @test braname(normnetwork(tn), lname) == braname(normnetwork(tn), lname)
        @test braname(normnetwork(prime ∘ prime, tn), lname) == prime(prime(lname))

        # A bra name that is already an index name of the network is rejected.
        taken = setname(Index(2), prime(lname))
        tn[1] = tn[1] * ITensor(ones(2), (taken,))
        @test_throws ErrorException normnetwork(tn)
    end

    @testset "rejected name maps" begin
        g = named_path_graph(3)
        tn, l, s = random_state(Float64, g)
        l12 = name(l[NamedEdge(1 => 2)])
        l23 = name(l[NamedEdge(2 => 3)])

        # A map missing the bra name of the link 2 => 3 is rejected.
        @test_throws ErrorException NormNetwork(tn, Dictionary([l12], [uniquename(l12)]))

        # A map giving two links the same bra name is rejected.
        shared = uniquename(l12)
        @test_throws ErrorException NormNetwork(
            tn,
            Dictionary([l12, l23], [shared, shared])
        )
    end

    @testset "bond to a vertex outside the network" begin
        g = named_path_graph(3)
        tn, l, s = random_state(Float64, g)

        # The part of `tn` on vertices 1 and 2, as one rank of a distributed network holds it.
        part = ITensorNetwork(Dict(v => tn[v] for v in (1, 2)))
        nn = NormNetwork(part, map(uniquename, Indices(eachinternalname(tn))))

        # The bond to vertex 3 is not a link of `part`, but it is in the map, so it gets its
        # own bra name and the two layers at vertex 2 share only the external index.
        lname = name(l[NamedEdge(2 => 3)])
        @test braname(nn, lname) != lname
        shared =
            intersect(name.(inds(kettensor(nn, 2))), name.(inds(conj_bratensor(nn, 2))))
        @test issetequal(shared, [name(s[2])])
    end

    @testset "`ketnetwork` / `branetwork`" begin
        g = named_path_graph(3)
        tn, l, s = random_state(Float64, g)
        nn = normnetwork(tn)

        # The ket layer is the network the norm network was built from.
        @test ketnetwork(nn) === tn

        # The bra layer is not stored, so it is a view sharing the ket layer's graph structure.
        bv = branetwork(nn)
        @test bv isa BraView
        @test issetequal(vertices(bv), vertices(tn))
        @test issetequal(edges(bv), edges(tn))
        for v in vertices(tn)
            @test inds(bv[v]) == inds(bratensor(nn, v))
        end
        @test is_vertex_assigned(bv, 1)

        # The view inherits the (non-)mutability of its parent norm network.
        @test !issettable(bv)
        @test !isinsertable(bv)
    end

    @testset "`BraView` index lookups" begin
        g = named_path_graph(3)
        tn, l, s = random_state(Float64, g)
        nn = normnetwork(tn)
        bv = branetwork(nn)
        lname = name(l[NamedEdge(1 => 2)])
        bname = braname(nn, lname)

        # The bra layer has the bra internal names and the same external names as the ket layer.
        @test inds(bv, 2) == inds(bv[2])
        @test names(bv, 2) == names(bv[2])
        @test issetequal(namevertices(bv, bname), [1, 2])
        @test issetequal(namevertices(bv, name(s[2])), [2])
        @test isempty(namevertices(bv, lname))
        @test hasname(bv, bname)
        @test !hasname(bv, lname)
        @test issetequal(eachinternalname(bv), [braname(nn, name(l[e])) for e in edges(g)])
        @test externalnames(bv, 2) == [name(s[2])]
    end

    @testset "`braket_internalnames`" begin
        # Two internal indices per edge, so a misaligned ket/bra pairing changes the result.
        g = named_grid((2, 3))
        l = Dict(e => [Index(2), Index(3)] for e in edges(g))
        l = merge(l, Dict(reverse(e) => l[e] for e in edges(g)))
        s = Dict(v => Index(2) for v in vertices(g))
        tn = tensornetwork(vertices(g)) do v
            return randn((s[v], reduce(vcat, (l[e] for e in incident_edges(g, v)))...))
        end
        nn = normnetwork(tn)
        env = similar_message_environment(nn)

        for e in [collect(edges(g)); reverse.(edges(g))]
            branames, ketnames = braket_internalnames(nn, e)
            @test ketnames == internalnames(tn, e)
            @test branames == [braname(nn, n) for n in ketnames]
            # Read from the bra tensors themselves, not through the `BraView` name lookup.
            bra_src, bra_dst = names(bratensor(nn, src(e))), names(bratensor(nn, dst(e)))
            @test branames == [n for n in bra_src if n in bra_dst]
            @test braket_internalnames(nn, e) ==
                (internalnames(branetwork(nn), e), internalnames(tn, e))

            # The initial message pairs each bra leg with the ket leg of the same bond.
            @test outputnames(env[e]) == branames
            @test inputnames(env[e]) == ketnames
        end
    end

    @testset "graph structure on a grid" begin
        g = named_grid((2, 3))
        tn, l, s = random_state(Float64, g)
        nn = normnetwork(tn)
        bv = branetwork(nn)

        # The norm network and its bra layer have the same neighbors and edges as the grid.
        for v in vertices(g)
            @test issetequal(neighbors(nn, v), neighbors(g, v))
            @test issetequal(neighbors(bv, v), neighbors(g, v))
        end
        @test has_edge(nn, (1, 1) => (1, 2))
        @test has_edge(bv, (1, 1) => (1, 2))
        @test !has_edge(nn, (1, 1) => (2, 2))
    end

    @testset "`flatten_network`" begin
        g = named_path_graph(3)
        tn, l, s = random_state(Float64, g)
        nn = normnetwork(tn)
        flat = flatten_network(nn)

        # One vertex per layer, so the vertex count doubles and each carries its layer's tensor.
        @test length(vertices(flat)) == 2 * length(vertices(nn))
        # Each vertex's two layers stay adjacent, in ket-then-bra order.
        @test collect(vertices(flat)) ==
            collect(Iterators.flatten(((v, :ket), (v, :bra)) for v in vertices(nn)))
        @test flat[(2, :ket)] === kettensor(nn, 2)
        @test flat[(2, :bra)] == bratensor(nn, 2)

        # A norm network carries no tensor at a vertex, so it has to be flattened first.
        @test_throws ErrorException prod_tensors(nn, Greedy())

        # A tree is keyed by the vertices of the network it was built over, so one built over
        # the flattened network replays against it.
        tree = contraction_tree(flat)
        @test prod_tensors(flat, tree)[] ≈ prod_tensors(flat, Greedy())[]
    end

    @testset "contraction / physics" begin
        @testset "single normalized tensor contracts to 1" begin
            s = Index(3)
            v = randn(s)
            v = v / norm(v)
            tn = ITensorNetwork(Dict(1 => v))
            nn = normnetwork(tn)

            # ⟨ψ|ψ⟩ for a single normalized site tensor is 1.
            @test contract_norm(nn) ≈ 1
        end

        @testset "$T" for T in (Float64, ComplexF64)
            g = named_grid((2, 2))
            tn, l, s = random_state(T, g)

            # The norm network contracts to ⟨tn|tn⟩ = ‖prod(tn)‖², a real nonnegative number.
            z = contract_norm(normnetwork(tn))
            @test z ≈ norm(prod(tn))^2
            @test imag(z) ≈ 0 atol = 1.0e-12 * abs(z)
            @test real(z) > 0

            # Rescaling a single tensor by 1/√z normalizes the state, so ⟨tn|tn⟩ = 1.
            tn[first(vertices(tn))] = tn[first(vertices(tn))] / sqrt(real(z))
            @test contract_norm(normnetwork(tn)) ≈ 1

            # The contracted norm does not depend on the chosen bra-layer name map.
            custom = map(uniquename, Indices(eachinternalname(tn)))
            @test contract_norm(NormNetwork(tn, custom)) ≈ contract_norm(normnetwork(tn))
        end
    end
end

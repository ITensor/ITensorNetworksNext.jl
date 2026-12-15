using DataGraphs: is_vertex_assigned
using Dictionaries: Indices, isinsertable, issettable
using Graphs: edges, vertices
using ITensorBase: ITensor, Index, IndexName, conj, inds, name, names, nametype, operator,
    outputnames, prime, rename, setname, state, uniquename
using ITensorNetworksNext: BraView, Greedy, ITensorNetwork, QuadraticFormNetwork,
    beliefpropagation, bethe_free_entropy, braname, branetwork, bratensor, conj_bratensor,
    eachinputname, eachinternalname, externalnames, factor_tensors, hasname, internalinds,
    ketnetwork, kettensor, namevertices, normnetwork, operatornetwork, operatortensor,
    prod_tensors, quadraticformnetwork, tensornetwork
using LinearAlgebra: I, norm
using NamedGraphs:
    NamedEdge, all_edges, incident_edges, named_comb_tree, named_grid, named_path_graph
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

# Build a bondless operator layer on the vertices of `g`, with `f(v)` supplying the matrix
# acting on the external index `s[v]`.
function product_operator(f, g, s; d = 2)
    out = Dict(v => Index(d) for v in vertices(g))
    tn = tensornetwork(vertices(g)) do v
        return ITensor(f(v), (out[v], s[v]))
    end
    vs = collect(vertices(g))
    return operator(tn, [name(out[v]) for v in vs], [name(s[v]) for v in vs])
end

identity_operator(g, s; d = 2) = product_operator(v -> Matrix(1.0I, d, d), g, s; d)

# Build a random operator layer on `g` with virtual bonds of dimension `χ` on every edge.
function random_tno(::Type{T}, g, s; d = 2, χ = 3) where {T}
    b = Dict(e => Index(χ) for e in edges(g))
    b = merge(b, Dict(reverse(e) => b[e] for e in edges(g)))
    out = Dict(v => Index(d) for v in vertices(g))
    tn = tensornetwork(vertices(g)) do v
        return randn(T, (out[v], s[v], map(e -> b[e], incident_edges(g, v))...))
    end
    vs = collect(vertices(g))
    return operator(tn, [name(out[v]) for v in vs], [name(s[v]) for v in vs])
end

function contract(qf)
    return prod_tensors(reduce(vcat, factor_tensors(qf, v) for v in vertices(qf)), Greedy())
end

@testset "`QuadraticFormNetwork`" begin
    @testset "Basics" begin
        g = named_path_graph(3)
        tn, l, s = random_state(Float64, g)
        op = identity_operator(g, s)
        qf = quadraticformnetwork(op, tn)
        @test qf isa QuadraticFormNetwork
        @test nametype(qf) === nametype(tn) === IndexName

        # The quadratic form shares the graph structure of the ket layer.
        @test issetequal(vertices(qf), vertices(tn))
        @test issetequal(edges(qf), edges(tn))

        # The triple-layer tensor at a vertex has no representation, so neither indexing nor
        # `eltype` is defined.
        @test_throws ErrorException qf[1]
        @test_throws ErrorException eltype(qf)

        # Vertex data is assigned wherever both layers are.
        @test is_vertex_assigned(qf, 1)

        # The quadratic form is neither settable nor insertable (it is a lazy view).
        @test !issettable(qf)
        @test !isinsertable(qf)

        # The operator layer must cover every vertex of the ket layer.
        g4 = named_path_graph(4)
        _, _, s4 = random_state(Float64, g4)
        @test_throws ErrorException quadraticformnetwork(identity_operator(g4, s4), tn)
    end

    @testset "operator input outside the ket network" begin
        g = named_path_graph(2)
        tn, l, s = random_state(Float64, g)
        stray = Index(2)
        out1, out2 = Index(2), Index(2)
        optn = ITensorNetwork(Dict(1 => randn((out1, stray)), 2 => randn((out2, s[2]))))
        op = operator(optn, [name(out1), name(out2)], [name(stray), name(s[2])])
        @test_throws ErrorException quadraticformnetwork(op, tn)
    end

    @testset "operator input on a different vertex of the ket network" begin
        g = named_path_graph(2)
        tn, l, s = random_state(Float64, g)
        out1, out2 = Index(2), Index(2)
        optn = ITensorNetwork(Dict(1 => randn((out1, s[2])), 2 => randn((out2, s[1]))))
        op = operator(optn, [name(out1), name(out2)], [name(s[2]), name(s[1])])
        @test_throws ErrorException quadraticformnetwork(op, tn)
    end

    @testset "operator input equal to a ket internal name" begin
        g = named_path_graph(2)
        tn, l, s = random_state(Float64, g)
        e = only(edges(g))
        out1, out2 = Index(2), Index(2)
        optn = ITensorNetwork(Dict(1 => randn((out1, l[e])), 2 => randn((out2, s[2]))))
        op = operator(optn, [name(out1), name(out2)], [name(l[e]), name(s[2])])
        @test_throws ErrorException quadraticformnetwork(op, tn)
    end

    @testset "operator internal name equal to a ket internal name" begin
        g = named_path_graph(2)
        tn, l, s = random_state(Float64, g)
        e = only(edges(g))
        out1, out2 = Index(2), Index(2)
        optn = ITensorNetwork(
            Dict(1 => randn((out1, s[1], l[e])), 2 => randn((out2, s[2], l[e])))
        )
        op = operator(optn, [name(out1), name(out2)], [name(s[1]), name(s[2])])
        @test_throws ErrorException quadraticformnetwork(op, tn)
    end

    @testset "a default bra name equal to an operator name" begin
        g = named_path_graph(3)
        tn, l, s = random_state(Float64, g)

        # Each operator output takes the name the default map would derive for its input.
        out = Dict(v => setname(Index(2), prime(name(s[v]))) for v in vertices(g))
        optn = tensornetwork(v -> ITensor(Matrix(1.0I, 2, 2), (out[v], s[v])), vertices(g))
        vs = collect(vertices(g))
        op = operator(optn, [name(out[v]) for v in vs], [name(s[v]) for v in vs])

        @test_throws ErrorException quadraticformnetwork(op, tn)
    end

    @testset "layer tensors and the name map" begin
        g = named_path_graph(3)
        tn, l, s = random_state(Float64, g)
        op = identity_operator(g, s)
        qf = quadraticformnetwork(op, tn)

        # `kettensor` returns the underlying tensor untouched.
        @test kettensor(qf, 2) === tn[2]

        # Unlike the norm network, the external indices *are* renamed in the bra layer: the
        # operator sits between the two layers, so they no longer contract directly.
        sname = name(s[2])
        @test braname(qf, sname) != sname
        @test sname in name.(inds(kettensor(qf, 2)))
        @test !(sname in name.(inds(conj_bratensor(qf, 2))))
        @test braname(qf, sname) in name.(inds(conj_bratensor(qf, 2)))

        # Internal indices are shared by two tensors, so they are renamed in the bra layer to
        # keep the two layers' bonds distinct.
        lname = name(l[NamedEdge(1 => 2)])
        @test braname(qf, lname) != lname
        @test lname in name.(inds(kettensor(qf, 2)))
        @test !(lname in name.(inds(conj_bratensor(qf, 2))))
        @test braname(qf, lname) in name.(inds(conj_bratensor(qf, 2)))

        # The operator's input name meets the ket and its output name is renamed to meet
        # the bra.
        o = operatortensor(qf, 2)
        @test sname in names(o)
        @test braname(qf, sname) in names(o)
        @test collect(eachinputname(op)) == [name(s[v]) for v in vertices(g)]

        # `bratensor` is the elementwise conjugate of `conj_bratensor` and carries the same
        # indices.
        @test inds(bratensor(qf, 2)) == inds(conj_bratensor(qf, 2))

        # Querying the name map with an index name absent from the ket layer errors.
        @test_throws ErrorException braname(qf, name(Index(2)))

        # `factor_tensors` returns the three layers as separate operands.
        @test factor_tensors(qf, 2) ==
            [kettensor(qf, 2), operatortensor(qf, 2), bratensor(qf, 2)]
    end

    @testset "custom name map" begin
        g = named_path_graph(3)
        tn, l, s = random_state(Float64, g)
        op = identity_operator(g, s)

        # A user-supplied map dictates the bra-layer name for each renamed index.
        ketnames = Indices{nametype(tn)}(union(eachinternalname(tn), eachinputname(op)))
        custom = map(uniquename, ketnames)
        qf = QuadraticFormNetwork(op, tn, custom)

        lname = name(l[NamedEdge(1 => 2)])
        @test braname(qf, lname) == custom[lname]
        @test braname(qf, lname) in name.(inds(conj_bratensor(qf, 2)))

        sname = name(s[2])
        @test braname(qf, sname) == custom[sname]
    end

    @testset "function and dangling name maps" begin
        g = named_path_graph(3)
        tn, l, s = random_state(Float64, g)
        op = identity_operator(g, s)
        lname = name(l[NamedEdge(1 => 2)])
        sname = name(s[2])

        qf = quadraticformnetwork(prime ∘ prime, op, tn)
        @test braname(qf, lname) == prime(prime(lname))
        @test braname(qf, sname) == prime(prime(sname))

        # A dangling ket index gets a bra name only when it is passed in `dangling`.
        extra = Index(2)
        tn[1] = tn[1] * ITensor(ones(2), (extra,))
        @test braname(quadraticformnetwork(op, tn), name(extra)) == name(extra)
        qf = quadraticformnetwork(op, tn, [name(extra)])
        @test braname(qf, name(extra)) == prime(name(extra))
    end

    @testset "rejected name maps" begin
        g = named_path_graph(3)
        tn, l, s = random_state(Float64, g)
        op = identity_operator(g, s)
        full = map(
            uniquename,
            Indices{nametype(tn)}(union(eachinternalname(tn), eachinputname(op)))
        )
        l23 = name(l[NamedEdge(2 => 3)])
        s2 = name(s[2])

        # A map missing the bra name of a link or of an operator input is rejected.
        for absent in (l23, s2)
            partial = copy(full)
            delete!(partial, absent)
            @test_throws ErrorException QuadraticFormNetwork(op, tn, partial)
        end

        # A map giving two names the same bra name is rejected.
        clash = copy(full)
        clash[l23] = full[s2]
        @test_throws ErrorException QuadraticFormNetwork(op, tn, clash)

        # A bra name that is already an operator index name is rejected.
        taken = copy(full)
        taken[l23] = first(outputnames(op[1]))
        @test_throws ErrorException QuadraticFormNetwork(op, tn, taken)
    end

    @testset "`ketnetwork` / `operatornetwork` / `branetwork`" begin
        g = named_path_graph(3)
        tn, l, s = random_state(Float64, g)
        op = identity_operator(g, s)
        qf = quadraticformnetwork(op, tn)

        # The ket and operator layers are the networks the quadratic form was built from.
        @test ketnetwork(qf) === tn
        @test operatornetwork(qf) === op

        # The bra layer is not stored, so it is a view sharing the ket layer's graph structure.
        bv = branetwork(qf)
        @test bv isa BraView
        @test issetequal(vertices(bv), vertices(tn))
        @test issetequal(edges(bv), edges(tn))
        @test !issettable(bv)
        @test !isinsertable(bv)
        @test is_vertex_assigned(bv, 1)
        for v in vertices(tn)
            @test inds(bv[v]) == inds(bratensor(qf, v))
        end
    end

    @testset "`BraView` index lookups" begin
        g = named_path_graph(3)
        tn, l, s = random_state(Float64, g)
        qf = quadraticformnetwork(identity_operator(g, s), tn)
        bv = branetwork(qf)
        lname = name(l[NamedEdge(1 => 2)])
        bname = braname(qf, lname)

        # Unlike a norm network's bra layer, the external names are renamed too.
        @test inds(bv, 2) == inds(bv[2])
        @test names(bv, 2) == names(bv[2])
        @test issetequal(namevertices(bv, bname), [1, 2])
        @test issetequal(namevertices(bv, braname(qf, name(s[2]))), [2])
        @test isempty(namevertices(bv, lname))
        @test isempty(namevertices(bv, name(s[2])))
        @test hasname(bv, bname)
        @test !hasname(bv, lname)
        @test issetequal(eachinternalname(bv), [braname(qf, name(l[e])) for e in edges(g)])
        @test externalnames(bv, 2) == [braname(qf, name(s[2]))]
    end

    @testset "contraction / physics" begin
        @testset "identity operator layer reproduces the norm network" begin
            g = named_grid((2, 2))
            tn, l, s = random_state(Float64, g)
            op = identity_operator(g, s)

            @test contract(quadraticformnetwork(op, tn))[] ≈
                contract(normnetwork(tn))[]
        end

        @testset "$T" for T in (Float64, ComplexF64)
            g = named_grid((2, 2))
            tn, l, s = random_state(T, g)

            # A product of on-site matrices, contracted densely for the reference value.
            mats = Dict(v => randn(T, 2, 2) for v in vertices(g))
            op = product_operator(v -> mats[v], g, s)
            qf = quadraticformnetwork(op, tn)

            # ⟨ψ|O|ψ⟩ built by applying each on-site matrix to the dense ket and
            # overlapping with the dense bra.
            psi = prod(tn)
            ket = psi
            for v in vertices(g)
                out = Index(2)
                gate = ITensor(mats[v], (out, s[v]))
                ket = rename(gate * ket, name(out) => name(s[v]))
            end
            @test contract(qf)[] ≈ (conj(psi) * ket)[]
        end

        @testset "scaled identity" begin
            g = named_path_graph(3)
            tn, l, s = random_state(Float64, g)
            op = product_operator(v -> 2.0 * Matrix(1.0I, 2, 2), g, s)

            # A factor of 2 at each of the three vertices scales the norm by 2³.
            @test contract(quadraticformnetwork(op, tn))[] ≈
                8 * contract(normnetwork(tn))[]
        end
    end

    @testset "belief propagation with a bonded operator layer" begin
        graphs = (named_path_graph(4), named_comb_tree((3, 2)))
        @testset "T=$T" for T in (Float64, ComplexF64), g in graphs
            tn, l, s = random_state(T, g)
            op = random_tno(T, g, s)
            qf = quadraticformnetwork(op, tn)

            # Each message carries the ket, operator and bra link legs of its edge.
            function message_inds(e)
                return (
                    internalinds(ketnetwork(qf), e)..., internalinds(state(op), e)...,
                    internalinds(branetwork(qf), e)...,
                )
            end
            messages = Dict(e => ones(T, message_inds(e)) for e in all_edges(g))
            cache = beliefpropagation(
                qf, messages; stopping_criterion = (; maxiter = 10, tol = 1.0e-12)
            )

            # Belief propagation is exact on a tree.
            z_bp = exp(bethe_free_entropy(qf, cache))
            @test z_bp ≈ contract(qf)[] rtol = eps(real(T))^(1 / 3)
        end
    end
end

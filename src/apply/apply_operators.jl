using .AlgorithmsInterfaceExtensions: AlgorithmsInterfaceExtensions as AIE
using AlgorithmsInterface: AlgorithmsInterface as AI
using Base: @kwdef
using Graphs: Graphs, dst, src, vertices
using ITensorBase: AbstractITensor, AbstractNamedTensor, ITensor, Index, NamedTensor,
    NamedTensorOperator, apply, dim, inputinds, inputnames, mulopadd!, name, names,
    nametype, operator, outputinds, outputnames, rename, sim, state, uniquename, unnamed
using LinearAlgebra: norm, normalize!
using MatrixAlgebraKit: eigh_full, project_hermitian, qr_compact, qr_compact!, svd_trunc
using NamedGraphs: boundary_edges
using TensorAlgebra.MatrixAlgebra: invsqrth_safe, sqrth_invsqrth_safe, sqrth_safe
using TensorAlgebra: MatricizeContract, isdual, matricize, twist!, unmatricize

# Asymmetric (Gram) root of a Hermitian positive semidefinite matrix, as the pair
# `(root, inv_root)`: `root' * root == m`, and `inv_root * root` is the identity on `m`'s
# support. `eigh_full` is a square decomposition, so both factors are square.
function message_gauge(m::AbstractMatrix; kwargs...)
    d, u = eigh_full(m)
    return sqrth_safe(d; kwargs...) * u', u * invsqrth_safe(d; kwargs...)
end

# The same root for a named tensor split into `outinds` and `bondinds`, as the pair `(x, y)`:
# `x * ψ` absorbs it into a state tensor `ψ` and `y * ·` un-absorbs it.
#
# `y` inverts `x` as a matrix, and `contract` is that matrix product plus a twist, so the two
# have different identity elements. Twisting `y` on its dual bond axes, the same axes `contract`
# twists, makes it the inverse under `contract`. `twist!` is the identity on storage carrying no
# sector data, so this is a no-op outside the fermionic case.
#
# The message is matricized ket to bra, which keeps the absorbed wavefunction ket-like, and the
# eigendecomposition hands back the rank space already carrying that orientation.
function message_gauge(t::AbstractNamedTensor, outinds, bondinds; kwargs...)
    root, inv_root = message_gauge(matricize(t, outinds, bondinds); kwargs...)
    rankind = Index(axes(root, 1))
    y = unmatricize(inv_root, bondinds, (rankind,))
    twist!(y, filter(isdual, bondinds))
    return unmatricize(root, (rankind,), bondinds), y
end

# A message's output names are the bra side and its input names the ket side, which is the split
# the gauge is taken over. A message is Hermitian only up to numerical noise, and the root needs
# it exactly so.
function message_gauge(m::NamedTensorOperator; kwargs...)
    h = project_hermitian(m)
    return message_gauge(state(h), Tuple(outputinds(h)), Tuple(inputinds(h)); kwargs...)
end

# === Top-level user entry point ===

"""
    apply_operators(operators, state, env; alg=nothing, kwargs...) -> (state, env)

Apply each operator in `operators` (a sequence of single-tensor or two-tensor
operators) to `state` in turn, updating `env` to reflect each application.
`state` is an `AbstractITensorNetwork`, `env` is a per-edge environment cache
(typically built by `identity_norm_message_env(state)` or one of the related
`*_norm_message_env` constructors), and the returned `(state, env)` pair has
the operators applied. `kwargs` are forwarded to the per-operator algorithm
(`alg`); for the default BP simple-update algorithm these include `trunc`
(forwarded to the SVD that splits a two-site gate back into single-site
tensors) and `normalize`.

See also [`apply_operator`](@ref), [`apply_operators!`](@ref).
"""
function apply_operators(operators, state, env; alg = nothing, kwargs...)
    algorithm = select_algorithm(
        apply_operators, alg, (operators, state, env); kwargs...
    )
    return apply_operators(algorithm, operators, state, env)
end

"""
    apply_operators!(operators, state, env; alg=nothing, kwargs...) -> (state, env)

[`apply_operators`](@ref) without copying: the tensors of `state` are overwritten and `env`
is updated in place, so `state` must not be used afterwards except through the result.
"""
function apply_operators!(operators, state, env; alg = nothing, kwargs...)
    algorithm = select_algorithm(
        apply_operators, alg, (operators, state, env); kwargs...
    )
    return apply_operators!(algorithm, operators, state, env)
end

# The `apply_operators` iteration algorithm wraps the per-operator algorithm,
# which is itself resolved via `apply_operator` (overridable with `operator_alg`).
function default_algorithm(
        ::typeof(apply_operators), args::Tuple;
        operator_alg = nothing, environment_alg = nothing, kwargs...
    )
    operators, state, env = args
    # `apply_operator` acts on a single operator, so select on the operator
    # element type, keeping the remaining `(state, env)` argument types.
    # We use types here in case the operator list is empty.
    operator_args = Tuple{eltype(operators), typeof(state), typeof(env)}
    operator_algorithm =
        select_algorithm(apply_operator, operator_alg, operator_args; kwargs...)
    # `apply_operator_environment_preparation` signature (minus the env algorithm):
    # `(operator_algorithm, operators, iteration::Int, iterate, env)`.
    prepare_args = (operator_algorithm, operators, 0, state, env)
    environment_algorithm = select_algorithm(
        apply_operator_environment_preparation, environment_alg, prepare_args
    )
    return ApplyOperatorsAlgorithm(;
        operator_algorithm,
        environment_algorithm,
        stopping_criterion = AI.StopAfterIteration(length(operators))
    )
end

function apply_operators(algorithm, operators, state, env)
    dest = copy(state)
    for v in Graphs.vertices(dest)
        dest[v] = copy(dest[v])
    end
    return apply_operators!(algorithm, operators, dest, copy(env))
end

function apply_operators!(algorithm, operators, state, env)
    isempty(operators) && return state, env
    problem = ApplyOperatorsProblem(; operators, init = state)
    return AI.solve(problem, algorithm; iterate = state, env)
end

# === Layer 1: apply_operators iteration ===

@kwdef struct ApplyOperatorsProblem{Ops, Init} <: AI.Problem
    operators::Ops
    init::Init
end

@kwdef struct ApplyOperatorsAlgorithm{
        OperatorAlgorithm,
        EnvironmentAlgorithm,
        StoppingCriterion <: AI.StoppingCriterion,
    } <: AI.Algorithm
    operator_algorithm::OperatorAlgorithm
    environment_algorithm::EnvironmentAlgorithm = NoApplyOperatorEnvironmentPreparation()
    stopping_criterion::StoppingCriterion = AI.StopAfterIteration(0)
end

@kwdef mutable struct ApplyOperatorsState{
        Iterate, Env, StoppingCriterionState <: AI.StoppingCriterionState,
    } <: AI.State
    iterate::Iterate
    env::Env
    iteration::Int = 0
    stopping_criterion_state::StoppingCriterionState
end

function AI.initialize_state(
        problem::ApplyOperatorsProblem, algorithm::ApplyOperatorsAlgorithm;
        iterate, env, iteration::Int = 0
    )
    stopping_criterion_state = AI.initialize_state(
        problem, algorithm, algorithm.stopping_criterion; iterate
    )
    return ApplyOperatorsState(;
        iterate, env, iteration, stopping_criterion_state
    )
end

function AI.step!(
        problem::ApplyOperatorsProblem, algorithm::ApplyOperatorsAlgorithm,
        state::ApplyOperatorsState
    )
    # Prepare for the operator application, for example by updating the
    # environments in a path between where the operators are being applied.
    state.iterate, state.env = apply_operator_environment_preparation(
        algorithm.environment_algorithm, algorithm.operator_algorithm,
        problem.operators, state.iteration, state.iterate, state.env
    )
    apply_operator!(
        algorithm.operator_algorithm, state.iterate, problem.operators[state.iteration],
        state.iterate, state.env
    )
    return state
end

function AI.finalize_state!(
        ::ApplyOperatorsProblem, ::ApplyOperatorsAlgorithm, state::ApplyOperatorsState
    )
    return state.iterate, state.env
end

# === Layer 2: environment-preparation strategy ===

# Update the environment (and possibly the factors) before the next operator is
# applied. The full `operators`/`iteration` and `operator_algorithm` are passed so
# a strategy can judge which messages went stale and how much to recompute; it may
# also return regauged/orthogonalized factors. Only the no-op is implemented for
# now (reconvergence policies are follow-up work).
struct NoApplyOperatorEnvironmentPreparation <: AbstractAlgorithm end

function apply_operator_environment_preparation(
        ::NoApplyOperatorEnvironmentPreparation, operator_algorithm, operators, iteration,
        iterate, env
    )
    return iterate, env
end

function default_algorithm(
        ::typeof(apply_operator_environment_preparation), ::Type{<:Tuple}; kwargs...
    )
    return NoApplyOperatorEnvironmentPreparation()
end

# === Layer 3: single-operator strategy ===

abstract type ApplyOperatorAlgorithm <: AbstractAlgorithm end

"""
    apply_operator(operator, state, env; alg=nothing, kwargs...) -> (state, env)

Apply a single `operator` to `state` and return an updated `(state, env)` pair.
Environments are not fully recomputed; only the edges touched by `operator`
are updated (for a two-site gate, the BP simple-update default writes new
messages on the gate edge). For the BP simple-update default algorithm,
`kwargs` accept `trunc` (forwarded to the SVD that splits the gate back into
single-site tensors) and `normalize` (whether to rescale the post-gate state
so the singular-value spectrum stays unit-norm).

See also [`apply_operators`](@ref).
"""
function apply_operator(operator, state, env; alg = nothing, kwargs...)
    algorithm = select_algorithm(apply_operator, alg, (operator, state, env); kwargs...)
    return apply_operator(algorithm, operator, state, env)
end

function apply_operator(algorithm::ApplyOperatorAlgorithm, operator, state, env)
    dest, env_dest = initialize_output(apply_operator!, algorithm, operator, state, env)
    for v in operator_support(state, operator)
        dest[v] = copy(dest[v])
    end
    apply_operator!(algorithm, dest, operator, dest, env_dest)
    return dest, env_dest
end

# === Default strategy: BPApplyGate ===

"""
    SimpleBPGateUpdate()

The gate stages of [`BPApplyGate`](@ref) that allocate a new tensor at every step.
"""
struct SimpleBPGateUpdate end

@kwdef struct BPApplyGate{Trunc, Subalgorithm} <: ApplyOperatorAlgorithm
    trunc::Trunc = nothing
    normalize::Bool = false
    subalgorithm::Subalgorithm = SimpleBPGateUpdate()
end

function apply_operator!(
        algorithm::BPApplyGate, dest, operator, state, env; bondnames = nothing
    )
    apply_gate_bp!(
        dest, operator, state, env; algorithm.trunc, algorithm.normalize,
        algorithm.subalgorithm, bondnames
    )
    return dest
end

function initialize_output(
        ::typeof(apply_operator!), ::BPApplyGate, operator, state, env
    )
    return copy(state), copy(env)
end

function default_algorithm(::typeof(apply_operator), ::Type{<:Tuple}; kwargs...)
    return BPApplyGate(; kwargs...)
end

# === BP simple-update implementation ===

function apply_gate_bp!(
        dest::AbstractITensorNetwork, op::AbstractITensor,
        state::AbstractITensorNetwork, env; kwargs...
    )
    vertices = operator_support(state, op)

    isempty(vertices) && throw(
        ArgumentError("operator shares no indices with the tensor network")
    )

    N = Val(length(vertices))

    return apply_gate_bp_nsite!(N, dest, op, state, env, vertices; kwargs...)
end

function apply_gate_bp_nsite!(
        ::Val{N}, dest::AbstractITensorNetwork, op::AbstractITensor,
        state::AbstractITensorNetwork, env, vs; kwargs...
    ) where {N}
    return throw(ArgumentError("$N-site gate decomposition not implemented"))
end

function apply_gate_bp_nsite!(
        ::Val{1}, dest::AbstractITensorNetwork, op::AbstractITensor,
        state::AbstractITensorNetwork, env, vertices;
        normalize, kwargs...
    )
    vertex = only(vertices)
    ψv = apply(op, state[vertex])
    if normalize
        sqrt_messages = [
            sqrth_safe(project_hermitian(env[e])) for
                e in boundary_edges(env, vertices; dir = :in)
        ]
        ψv /= norm(foldl((ψ, m) -> apply(m, ψ), sqrt_messages; init = ψv))
    end
    dest[vertex] = ψv
    return dest
end

function apply_gate_bp_nsite!(
        ::Val{2}, dest::AbstractITensorNetwork, op::AbstractITensor,
        state::AbstractITensorNetwork, env, vertices;
        trunc, normalize, subalgorithm, bondnames = nothing
    )
    v1, v2 = vertices
    Q_v1, R_v1, invsqrt_messages_v1 =
        bp_gate_factorize!(subalgorithm, op, state, env, v1, v2)
    Q_v2, R_v2, invsqrt_messages_v2 =
        bp_gate_factorize!(subalgorithm, op, state, env, v2, v1)
    R_v1, R_v2, message_v1v2, message_v2v1 = bp_gate_split(
        subalgorithm, op, R_v1, R_v2; trunc, normalize, bondnames
    )
    dest[v1] = bp_gate_restore!(subalgorithm, Q_v1, R_v1, invsqrt_messages_v1)
    dest[v2] = bp_gate_restore!(subalgorithm, Q_v2, R_v2, invsqrt_messages_v2)
    env[v1 => v2] = message_v1v2
    env[v2 => v1] = message_v2v1
    return dest
end

"""
    bp_gate_factorize!(subalgorithm, op, state, env, v, w) -> (Q, R, invsqrt_messages)

Gauge `state[v]` by the square roots of the messages in `env` on every edge into `v`
except `w => v`, and QR-factorize it so that `R` carries the bond to `w` and the names
`state[v]` shares with `op`. `invsqrt_messages` are the inverse square roots that undo
the gauge, for [`bp_gate_restore!`](@ref). The data of `state[v]` may be overwritten.

`w` need not be a vertex of `state`: the bond is identified as the name `state[v]`
shares with `env[w => v]`.
"""
function bp_gate_factorize!(::SimpleBPGateUpdate, op::AbstractITensor, state, env, v, w)
    edges_in = [e for e in boundary_edges(env, [v]; dir = :in) if src(e) != w]
    roots = [sqrth_invsqrth_safe(project_hermitian(env[e])) for e in edges_in]
    sqrt_messages, invsqrt_messages = first.(roots), last.(roots)
    ψ = foldl((ψ, m) -> apply(m, ψ), sqrt_messages; init = state[v])
    bondname = only(intersect(names(state[v]), names(env[w => v])))
    Q, R = qr_compact(ψ, setdiff(names(ψ), [bondname], names(op)))
    return Q, R, invsqrt_messages
end

"""
    bp_gate_split(subalgorithm, op, R_v1, R_v2; trunc, normalize, bondnames = nothing)
        -> (R_v1, R_v2, message_v1v2, message_v2v1)

Apply the two-site `op` to `R_v1 * R_v2`, truncate with `svd_trunc(...; trunc)`
(normalizing the singular values if `normalize`), and split the result back into two
factors by the square root of the singular values. The side with more elements is the
codomain of the SVD, so the matrix it factorizes is tall. Returns the new factors and the
`R†R` messages `v1 => v2` and `v2 => v1` on the new bond.

The new factors share one bond name, which is the input name of both messages; the
messages' output name appears in neither factor. `bondnames = (input, output)` sets
these two names; by default they are the names `svd_trunc` mints.
"""
function bp_gate_split(
        subalgorithm, op::AbstractITensor, R_v1::AbstractITensor, R_v2::AbstractITensor;
        trunc, normalize, bondnames = nothing
    )
    op_R_v1v2 = apply(op, R_v1 * R_v2)
    v1_rows = length(R_v1) >= length(R_v2)
    rows = v1_rows ? setdiff(names(R_v1), names(R_v2)) : setdiff(names(R_v2), names(R_v1))
    U, S, V = svd_trunc(op_R_v1v2, rows; trunc)
    if !isnothing(bondnames)
        name_u, name_v = names(S)
        name_v1, name_v2 = bondnames
        U = rename(U, name_u => name_v1)
        S = rename(S, name_u => name_v1, name_v => name_v2)
        V = rename(V, name_v => name_v2)
    end

    normalize && normalize!(S)

    name_v1, name_v2 = names(S)
    sqrt_S = sqrth_safe(S, (name_v1,), (name_v2,); atol = 0, rtol = 0)
    R_U = rename(U * sqrt_S, name_v2 => name_v1)
    R_V = sqrt_S * V
    R_v1, R_v2 = v1_rows ? (R_U, R_V) : (R_V, R_U)

    message_v1v2 = operator(
        rename(conj(R_v1), name_v1 => name_v2) * R_v1, (name_v2,), (name_v1,)
    )
    message_v2v1 = operator(
        rename(conj(R_v2), name_v1 => name_v2) * R_v2, (name_v2,), (name_v1,)
    )
    return R_v1, R_v2, message_v1v2, message_v2v1
end

"""
    bp_gate_restore!(subalgorithm, Q, R, invsqrt_messages)

The vertex tensor `Q * R` with the gauge of [`bp_gate_factorize!`](@ref) undone by
applying `invsqrt_messages`. The data of `Q` may be overwritten.
"""
function bp_gate_restore!(
        ::SimpleBPGateUpdate, Q::AbstractITensor, R::AbstractITensor, invsqrt_messages
    )
    return foldl((ψ, m) -> apply(m, ψ), invsqrt_messages; init = Q * R)
end

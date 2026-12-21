"""Week 4 + extensions: 3-qubit gates, Grover, density matrices.

Run with:  pytest tests/test_week4_extensions.py -v
"""
import numpy as np
import pytest
from qsim import Circuit, gates as G, zero_state, apply_gate, depolarizing, bit_flip, run_noisy
from qsim.density import run_density
from qsim.grover import grover_circuit, optimal_iterations


def basis(label):
    v = np.zeros(2 ** len(label), dtype=complex); v[int(label, 2)] = 1; return v


def test_three_qubit_gates_are_unitary():
    for U in (G.CCZ, G.CCX, G.mcz(4)):
        assert np.allclose(U.conj().T @ U, np.eye(len(U)))


def test_toffoli_on_scrambled_qubits():
    # controls 2 and 0, target 1:  |101> -> |111>
    assert np.allclose(apply_gate(basis("101"), G.CCX, (2, 0, 1), 3), basis("111"))
    assert np.allclose(apply_gate(basis("100"), G.CCX, (2, 0, 1), 3), basis("100"))


def test_apply_gate_matches_kron_for_adjacent_qubits():
    rng = np.random.default_rng(3)
    psi = rng.normal(size=16) + 1j * rng.normal(size=16)
    psi /= np.linalg.norm(psi)
    U = G.CCX
    full = np.kron(np.kron(G.I, U), np.eye(1))  # qubits 1,2,3 of 4
    assert np.allclose(apply_gate(psi, U, (1, 2, 3), 4), full @ psi)


def test_wrong_gate_size_raises():
    with pytest.raises(ValueError):
        apply_gate(zero_state(2), G.CNOT, (0,), 2)


@pytest.mark.parametrize("marked", ["00", "01", "10", "11"])
def test_grover_two_qubits_is_exact(marked):
    psi = grover_circuit(marked).run()
    assert np.isclose(abs(psi[int(marked, 2)]) ** 2, 1.0)


@pytest.mark.parametrize("marked", ["000", "101", "0110", "11011"])
def test_grover_finds_marked_state(marked):
    n = len(marked)
    p = abs(grover_circuit(marked).run()[int(marked, 2)]) ** 2
    k = optimal_iterations(n)
    theta = np.arcsin(1 / np.sqrt(2 ** n))
    assert np.isclose(p, np.sin((2 * k + 1) * theta) ** 2)   # textbook formula
    assert p > 0.9


def test_density_matrix_noiseless_matches_statevector():
    c = Circuit(3).h(0).cx(0, 1).ry(0.7, 2).cz(1, 2).t(0)
    psi = c.run()
    assert np.allclose(run_density(c), np.outer(psi, psi.conj()))


def test_density_matrix_is_valid():
    c = Circuit(3).h(0).cx(0, 2).rx(1.1, 1).swap(1, 2)
    rho = run_density(c, depolarizing(0.1))
    assert np.isclose(np.trace(rho).real, 1.0)
    assert np.allclose(rho, rho.conj().T)
    assert np.all(np.linalg.eigvalsh(rho) > -1e-12)


def test_certain_bit_flip_density():
    rho = run_density(Circuit(1).x(0), bit_flip(1.0))
    assert np.allclose(rho, np.diag([1, 0]))


def test_trajectories_agree_with_density_matrix():
    c = Circuit(2).h(0).cx(0, 1).ry(0.4, 1).cz(0, 1).h(1)
    ch = depolarizing(0.15)
    rho = run_density(c, ch)
    res = run_noisy(c, ch, shots=6000, rng=5)
    rho_mc = np.mean([np.outer(p, p.conj()) for p, _ in res], axis=0)
    assert np.max(np.abs(rho - rho_mc)) < 0.03

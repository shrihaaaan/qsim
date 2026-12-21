"""Week 3: noise. Run with:  pytest tests/test_week3_noise.py -v"""
import numpy as np
from qsim import Circuit, bit_flip, phase_flip, depolarizing, run_noisy
from qsim.noise import sample_pauli
from qsim import gates as G


def test_channels_have_right_probabilities():
    assert np.allclose(bit_flip(0.1), (0.1, 0, 0))
    assert np.allclose(phase_flip(0.1), (0, 0, 0.1))
    assert np.allclose(depolarizing(0.3), (0.1, 0.1, 0.1))


def test_sample_pauli_frequencies():
    rng = np.random.default_rng(0)
    draws = [sample_pauli((0.2, 0.1, 0.3), rng) for _ in range(20000)]
    fx = sum(d is not None and np.allclose(d, G.X) for d in draws) / len(draws)
    fy = sum(d is not None and np.allclose(d, G.Y) for d in draws) / len(draws)
    fz = sum(d is not None and np.allclose(d, G.Z) for d in draws) / len(draws)
    fn = sum(d is None for d in draws) / len(draws)
    assert abs(fx - 0.2) < 0.015 and abs(fy - 0.1) < 0.015
    assert abs(fz - 0.3) < 0.015 and abs(fn - 0.4) < 0.015


def test_zero_noise_is_ideal():
    c = Circuit(2).h(0).cx(0, 1)
    for psi, n_err in run_noisy(c, depolarizing(0.0), shots=5, rng=0):
        assert n_err == 0 and np.allclose(psi, c.run())


def test_certain_bit_flip():
    # X then a guaranteed bit flip on qubit 0 brings us back to |0>
    (psi, n_err), = run_noisy(Circuit(1).x(0), bit_flip(1.0), shots=1, rng=0)
    assert n_err == 1 and np.allclose(psi, [1, 0])


def test_error_free_fraction_matches_theory():
    # 10 gate-qubit slots at p = 0.05: P(no error) = 0.95**10 ~ 0.599
    c = Circuit(1)
    for _ in range(10):
        c.h(0)
    res = run_noisy(c, depolarizing(0.05), shots=4000, rng=1)
    frac = np.mean([n == 0 for _, n in res])
    assert abs(frac - 0.95 ** 10) < 0.03

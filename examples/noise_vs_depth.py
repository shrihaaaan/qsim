"""Week 3 experiment: how fast does noise destroy a computation?

We build a random circuit U, then run U followed by its inverse (a "mirror"
circuit). With no noise you always get back to |00...0>. With noise you don't.

For each circuit depth we record two things:
  1. error-free fraction: how many runs had zero errors at all
  2. return probability:  how often the final state is still |00...0>

Then we compare both with the simple model (1 - p)^N, where N counts every
place an error could happen (one per qubit a gate touches).

Question to answer in your write-up: why is the return probability HIGHER
than the error-free fraction? (Hint: not every error changes the result.)

Run:  python examples/noise_vs_depth.py      -> saves noise_vs_depth.png
"""
import numpy as np
import matplotlib.pyplot as plt
from qsim import Circuit, depolarizing, run_noisy

N_QUBITS = 3
P = 0.01                      # error probability per gate-qubit slot
DEPTHS = [2, 5, 10, 20, 35, 50, 75, 100]
SHOTS = 600
rng = np.random.default_rng(7)


def random_layer(c, n, rng):
    for q in range(n):
        getattr(c, rng.choice(["rx", "ry", "rz"]))(rng.uniform(0, 2 * np.pi), q)
    for q in range(0, n - 1, 2):
        c.cx(q, q + 1)


slots, err_free, ret_prob = [], [], []
for d in DEPTHS:
    U = Circuit(N_QUBITS)
    for _ in range(d):
        random_layer(U, N_QUBITS, rng)
    mirror = U + U.inverse()
    n_slots = sum(len(qs) for _, _, qs in mirror.ops)
    res = run_noisy(mirror, depolarizing(P), SHOTS, rng)
    slots.append(n_slots)
    err_free.append(np.mean([k == 0 for _, k in res]))
    ret_prob.append(np.mean([abs(psi[0]) ** 2 for psi, _ in res]))
    print(f"depth {d:3d}  slots {n_slots:4d}  error-free {err_free[-1]:.3f}  "
          f"return {ret_prob[-1]:.3f}  model {(1 - P) ** n_slots:.3f}")

x = np.linspace(0, max(slots), 300)
plt.figure(figsize=(7, 4.5))
plt.plot(x, (1 - P) ** x, "k--", lw=1.2, label=r"model $(1-p)^N$")
plt.plot(slots, err_free, "o", label="error-free fraction (simulated)")
plt.plot(slots, ret_prob, "s", label="return probability (simulated)")
plt.axvline(1 / P, color="gray", lw=0.8)
plt.text(1 / P, 0.95, r" $N = 1/p$", color="gray", va="top")
plt.axhline(1 / np.e, color="gray", lw=0.8, ls=":")
plt.text(max(slots), 1 / np.e, r"$1/e$ ", color="gray", ha="right", va="bottom")
plt.xlabel("N = number of error opportunities (gate-qubit slots)")
plt.ylabel("probability")
plt.title(f"Mirror circuits on {N_QUBITS} qubits, depolarizing p = {P}")
plt.legend(frameon=False)
plt.tight_layout()
plt.savefig("noise_vs_depth.png", dpi=150)
print("saved noise_vs_depth.png")

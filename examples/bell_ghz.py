"""Week 2 demo: build Bell and GHZ states and sample them.   python examples/bell_ghz.py"""
from qsim import Circuit, sample

bell = Circuit(2).h(0).cx(0, 1)
print("Bell state amplitudes:", bell.run().round(3))
print("Bell, 1000 shots:     ", sample(bell.run(), 1000, rng=0))

ghz = Circuit(4).h(0).cx(0, 1).cx(1, 2).cx(2, 3)
print("GHZ-4, 1000 shots:    ", sample(ghz.run(), 1000, rng=0))

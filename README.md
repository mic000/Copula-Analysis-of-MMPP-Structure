# Copula Analysis of Temporal Dependence in an MMPP

This directory is the starting point for the Python reimplementation of the MMPP copula analysis project.

Target interpreter: Python 3.12.8.

Record each completed change, including setup, implementation, and bug fixes, in a separate local Git commit. Keep commits scoped to this directory.

Write a docstring for every Python module, class, function, and method,
including constructors.

See [MODEL.md](MODEL.md) for the simulation assumptions and trace layout.
Install dependencies with `python3 -m pip install -r requirements.txt`.

```python
from simulator import ARRIVAL_CONFIGS, DEFAULT_Q, SlottedMMPPSimulator

model = SlottedMMPPSimulator(DEFAULT_Q, ARRIVAL_CONFIGS["Config_A"])
trace = model.simulate_trace(n_slots=500, seed=42)
print(trace.states[:5], trace.counts[:5])
```

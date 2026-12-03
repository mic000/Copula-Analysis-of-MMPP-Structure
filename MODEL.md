# Slotted MMPP simulation model

## 1. Background state and slot boundaries

Let `Q` be the generator of a finite, irreducible continuous-time Markov
chain. Let `delta` be the slot duration and `S_i` the state at the start of
slot `i`. The transition matrix between consecutive slot starts is
`P = exp(Q * delta)`. The simulator computes this matrix exponential
with a scaled Taylor series followed by repeated squaring. Draw the
initial state from the stationary
distribution `pi`, which satisfies `pi @ Q = 0` and `sum(pi) = 1`.

## 2. Arrivals within a slot

Let `lambdas[j]` be the arrival rate in state `j`. In the slotted
approximation, keep the slot-start arrival rate fixed throughout the slot.
Given `S_i = j`, draw the count `A_i` from
`Poisson(lambdas[j] * delta)` and the next state from row `j` of `P`,
independently conditional on `S_i`.

## 3. Simulation trace

Record the state and count for each slot in aligned integer arrays, `states`
and `counts`. The simulator takes the generator, state-specific arrival
rates, slot duration, and trace length as explicit inputs.

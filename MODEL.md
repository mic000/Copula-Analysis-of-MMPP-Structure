# Slotted MMPP simulation model

## 1. Background state and slot boundaries

Let `Q` be the generator of a finite, irreducible continuous-time Markov
chain. Let `delta` be the slot duration and `S_i` the state at the start of
slot `i`. The transition matrix between consecutive slot starts is
`P = exp(Q * delta)`. The simulator samples the boundary state by following
state jumps within the slot. In state `j`, it draws an exponential waiting
time with mean `1 / (-Q[j, j])` and, if the jump occurs within the slot,
chooses a destination in proportion to the off-diagonal rates in row `j`.
The initial state is drawn from the stationary distribution `pi`, which
satisfies `pi @ Q = 0` and `sum(pi) = 1`.

## 2. Arrivals within a slot

Let `lambdas[j]` be the arrival rate in state `j`. In the slotted
approximation, keep the slot-start arrival rate fixed throughout the slot.
Given `S_i = j`, draw the count `A_i` from
`Poisson(lambdas[j] * delta)` and simulate the next boundary state,
independently conditional on `S_i`.

## 3. Simulation trace

Record the state and count for each slot in aligned integer arrays, `states`
and `counts`. The simulator takes the generator, state-specific arrival
rates, slot duration, and trace length as explicit inputs.

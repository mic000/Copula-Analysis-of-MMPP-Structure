# Slotted MMPP simulation model

Let (Q) be the generator of a finite, irreducible continuous-time Markov chain,
and let `delta` be the slot duration. The slot-boundary transition matrix is
`P = expm(Q * delta)`. The initial state is drawn from the stationary
distribution `pi`, determined by `pi @ Q = 0` and `sum(pi) = 1`.

For each slot, record its starting state `j`, draw an arrival count from
`Poisson(lambdas[j] * delta)`, and draw the next state from row `j` of `P`.
The count and the next state are sampled independently given the starting state.
The count model holds the starting rate fixed within each slot, so it is a
slotted approximation to continuous-time MMPP arrivals.

The default generator is `[[-0.1, 0.1], [1.0, -1.0]]`, giving stationary
probabilities `[10/11, 1/11]`. The two rate vectors are `[2, 200]` and
`[200, 2]`, in the same state order as the rows of the generator. The default
slot duration is 0.05, with 20,000 slots per trace.

Each trace contains two aligned integer arrays, `states` and `counts`. Both
arrays have one entry per slot. State indices start at zero and counts are
nonnegative. An optional seed makes a trace reproducible.

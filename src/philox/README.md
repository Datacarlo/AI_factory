# Philox random numbers

A simulated path needs the same random draws when it is priced again. Philox computes random bits from a key and a counter. Paths can be evaluated in different batches while keeping their random identities.

The engine addresses a path and a group of draws. Separate source domains can isolate Brownian increments, jumps and other innovations. An extra draw inside a rejection sampler then leaves the other domains in place.

The counter construction follows the [original Philox paper](https://thesalmons.org/john/random123/papers/random123sc11.pdf).

## In this folder

- [engine.cuh](engine.cuh) — Turn a key and a counter into reproducible blocks of four uniforms.
- [domains.cuh](domains.cuh) — Assign independent addresses to random sources and steps.
- [distributions.cuh](distributions.cuh) — Transform uniforms into normal draws and other distributions.
- [compound_poisson.cuh](compound_poisson.cuh) — Draw Poisson jump counts and reserve separate streams for jump events.

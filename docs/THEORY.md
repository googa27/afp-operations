# THEORY

This package implements a compact research-first pension operations kernel.

## Policy parameters

The included `research.cl` policy is an explicit dated fixture, version
`research-2026-10`, valid 2020-01-01 to 2030-12-31. It is deliberately not labelled
as official Chilean law. Calculations using it are reproducible tests of software
contracts, not legal or administrative determinations.

## Accounts and annuities

Money-like account operations use `Decimal` and cent rounding. Contributions split a
taxable wage into worker contribution, admin fee, insurance fee, and net account
posting. Annuity factors compute `sum_k survival[k] / (1+r)^k` and require finite,
non-negative, non-increasing survival.

## Age transport

Population mass follows the McKendrick-von Foerster/cohort-component transport idea:
people age at unit speed, die through explicit mortality, enter through age-0 inflow,
and leave through the maximum-age outflow boundary. The finite-volume update is
locally conservative and reports births, deaths, outflow, and residual in physical
mass units: cell densities are per-age, so total mass is `sum(density) * grid.step`.
Mortality is applied by exact exponential survival splitting `exp(-mu dt)`; no large
hazard is silently clipped. Entrants arrive uniformly over a step and are exposed from
entry, so their mean survival is `(1 - exp(-mu dt)) / (mu dt)`; their deaths are booked.
At `dt = da` the update is an exact cell shift. For `dt < da` first-order upwinding
adds the numerical age diffusion `(da - dt) / 2`.

## FEM adapter

The FEM route solves a one-dimensional scikit-fem P1 SUPG weak form for the same
transport residual using backward Euler:

```text
(u, v + tau v_a) + dt (u_a + mu u, v + tau v_a) + dt u(0) v(0)
  = (u_old, v + tau v_a) + dt b v(0)
```

with the inflow `b` imposed weakly at age 0 and natural outflow at the maximum age.
Testing with `v = 1` gives births `dt b`, outflow `dt u(a_max)` and deaths
`dt mu sum(u) h`, so the reported mass balance closes to round-off. An essential inflow
value would remove that test function and lose part of any jump next to age 0.
Assembly and solution use scikit-fem's `asm`, `FacetBasis`, and `solve` APIs
([official reference](https://scikit-fem.readthedocs.io/en/stable/api.html)).
The returned density is the solved P1 cell-average projection itself; it is not a
characteristics oracle substitution.

The first step needs node values from cell averages. Neighbouring cells are averaged, and
the remaining cell error is averaged in once more. This keeps the total mass, changes the
averages of a smooth profile by `O(h^4)` away from the two ends, and spreads a jump over at
most two cells on each side. Every result also holds the solved node values. Pass `density`
and `nodes` together to the next step: chained steps then add no smoothing of their own.
Chaining `density` alone repeats the start and smooths the profile at every step.

The scheme is not positivity-preserving. For a jump of size `J`, the start undershoots by
up to `0.125 J` at a node and `0.0625 J` in a cell average, and the solve keeps an
undershoot of about that size near the jump, which decays as the jump is smoothed.
A single age with density 100 on annual cells (`mu = 0.02`) has a lowest node of -7.0
after one annual step and -12.0 after one monthly step; after 20 years the lowest cell is
-0.007 with annual and -0.86 with monthly steps. The largest undershoot found is next to
age 0 when the inflow jumps. With inflow 100 into an empty population on annual cells, the
lowest node is -23 with monthly and -30 with daily steps, and the lowest cell average -9
and -11; annual and half-yearly steps give none.

Carried nodes may therefore be negative and are accepted; a negative `density` without
`nodes` is rejected. SUPG is numerical stabilization, not a demographic process, and
outputs are not clipped.

## Bayesian smoke

The optional NumPyro model is a country/year/group indexed hierarchical log-Poisson
mortality model for synthetic death/exposure counts. It has partial-pooling country
intercepts, group effects, and a random-walk calendar-time effect. `smoke_inference`
runs only a tiny CPU MCMC to verify optional dependencies and model indexing. The
`posterior_mortality_fv_projection` helper propagates posterior mortality draws through
the finite-volume solver to verify the deterministic coupling contract. These outputs
are research smoke only and are not accepted calibration, actuarial certification, or
policy evidence.

# Input contracts

No competition data is bundled. Functions receive in-memory numerical vectors rather than data files. The original competition data is available through [COMAP](https://www.contest.comap.com/undergraduate/contests/mcm/contests/2026/problems/2026_MCM_Problem_C.pdf); check the applicable terms before use or redistribution.

- `scores` / `judge`: a finite one-dimensional vector of at least two already normalized judge scores, in a consistent contestant order. Historical experiments used per-week min-max scaling; this library does not normalize automatically.
- `eliminated`: a zero-based integer index for one observed elimination in that same order.
- `shares` / `fan`: a matching finite, nonnegative vector summing to one.
- `start`: an explicitly feasible simplex point for sampling. A full-dimensional feasible region in the simplex affine hull is required.
- `weight`: a fan weight between zero and one for an illustrative weighted-score rule.

Ties, changing score scales, multiple eliminations, judge saves and other historical rules require separate treatment. `lowest_candidates` returns all ties and does not infer an official tie-break. The notebooks and figures use only labeled, three-candidate mathematical vectors; they are not observations or simulated competition datasets.

# Methodology and review status

## Original approximation

For pre-normalized judge scores `s`, eliminated index `e`, and fan-share vector `v`, the Level 2 prototype optimizes `max -sum(v_i log(v_i))`, subject to `v_i >= epsilon`, `sum(v_i)=1`, and `s_e + v_e <= s_i + v_i` for every other candidate. The historical epsilon was 1e-9. Ties satisfy the inequality; this does not specify an actual tie-break. The two terms in the score have different normalizations, and the approximation does not reproduce historical rank rules, percentage rules, bonus handling, judge saves or special eliminations. The official [problem statement](https://www.contest.comap.com/undergraduate/contests/mcm/contests/2026/problems/2026_MCM_Problem_C.pdf) describes distinct rule periods.

`max_entropy` preserves that objective and constraints for one week. Unlike the original, it reports solver status and errors, checks feasibility and never clips or renormalizes a candidate solution. `optimal_inaccurate` is explicitly returned as such and requires separate numerical review; solver convergence is not a research validation. The epsilon constraint changes the closed simplex near zero and may itself make a boundary case infeasible. Inputs and unavailable solver are explicit errors.

## Sampling and uncertainty

The original starts at a maximum-entropy feasible point, draws Gaussian directions projected onto the sum-zero hyperplane and samples uniformly along feasible chords. For a full-dimensional bounded convex body and adequate mixing, this targets uniform volume in the affine hull. This is a conditional modeling assumption: a Bayesian posterior interpretation requires specifying a prior and observation model. Estimated intervals are not automatically frequentist confidence intervals or calibrated posterior credible intervals. Burn-in and thinning do not prove convergence.

The reorganized sampler checks feasibility and raises on degenerate chords or numerical drift rather than clipping and renormalizing; the latter can violate elimination inequalities. It intentionally samples the closed nonnegative set; the optimizer's tiny epsilon is used to find a start, not as the sampler's target truncation. Lower-dimensional feasible regions and convergence diagnostics remain unresolved. Only small mathematical checks were used; no research data or competition outputs were generated.

## Temporal smoothing

The original jointly maximizes weekly entropy minus `lambda * sum_squares(v_week1 - v_week2)` for the same contestant in adjacent observed weeks, under each week's simplex and applicable single-elimination constraints. It clips/renormalizes the result after solving, which may violate constraints. The feasible-set, identity-join, missing-week and numerical effects need more review; no smoothed optimizer is asserted as validated or included in this draft.

## Sensitivity and rule limitations

The Level 3 approximation combines `(1-lambda)*judge + lambda*fan`. Pairwise equality yields candidate weight breakpoints, but not every pairwise intersection changes the lowest-ranked contestant. The module returns all pairwise candidates and explicitly retains ties; callers must inspect intervals and their baseline rather than calling every intersection a flip. Judge and fan scaling matter. Estimated shares conditioned on an observed elimination cannot independently validate that same elimination; changes under alternative weights are conditional scenarios, not actual match results.

## Extensions

The team notebooks contain GroupKFold by season and LightGBM / SHAP, but feature timing, proxy construction, missingness and out-of-fold interpretation need verification. Some post-fit SHAP and counterfactual sections are in-sample. The adaptive mechanism has an incorrect bitwise count expression and requires tests of missingness, rankings, fairness measures and comparisons. These are research extensions only; no ML or adaptive-rule model is represented as validated here.

## Reproducibility notes

The reorganized solver uses tighter SCS tolerances (`eps=1e-8`, `max_iters=100000`) than the original default and rejects residuals beyond the requested tolerance. The mathematical-example sampler begins from a separately specified strictly feasible point, because the optimized representative can lie on a boundary and numerical solver residuals can make it unsuitable as a strict starting point. Three-chain R-hat is a limited smoke diagnostic, not a general mixing certificate.

![Beyond the Score](assets/banner.svg)

# Beyond the Score

### Audience Vote Inference & Competition Design

How can hidden audience preferences be explored when only judges' scores and elimination outcomes are observed? This project frames that question as a constrained inverse problem, then examines uncertainty and the sensitivity of decisions to score weights.

## Project Background & Collaboration

The original work was completed collaboratively for the **2026 Mathematical Contest in Modeling, Problem C: Data With The Stars**, and received **Successful Participant**. Team members contributed across modeling, programming and analysis. This repository is a **post-competition portfolio reconstruction**: it extracts and tests a small mathematical core and does not claim to reproduce the submitted solution or historical contest results.

## Modeling workflow

![Modeling workflow](assets/workflow.svg)

Given pre-normalized judge scores $s_i$, eliminated contestant $e$ and unknown audience shares $v_i$, the original approximate model selects a representative feasible point:

$$
\max_v -\sum_i v_i\log v_i\quad\text{subject to}\quad
v_i\ge\epsilon,\;\sum_i v_i=1,\; s_e+v_e\le s_i+v_i\; (i\ne e).
$$

The score combination is an **approximation**, not an exact implementation of the historical rank or percentage rules. Feasibility is conditional on the supplied scores, observed elimination and assumptions; the true votes remain unobserved.

## Three modules

1. **Inverse vote modeling** - a CVXPY maximum-entropy solution with explicit solver status and numerical feasibility checks.
2. **Uncertainty quantification** - hit-and-run sampling within the feasible polytope and marginal ranges from linear optimization. The uniform-volume target is an assumption, not automatically a posterior.
3. **Voting rule sensitivity** - compare $(1-\lambda)s_i+\lambda v_i$ across weights, retain ties and calculate pairwise candidate breakpoints. A breakpoint need not change the eliminated candidate.

## Mathematical illustrations

All figures below use the same clearly labeled three-candidate **mathematical example**, not competition data or empirical results.

![Feasible vote space](figures/feasible-vote-space.png)

![Vote-share uncertainty](figures/vote-share-uncertainty.png)

![Voting rule sensitivity](figures/voting-rule-sensitivity.png)

The workflow and banner are original vector illustrations. Figure-generation code is in `src/audience_vote/visualization.py`.

## Technology

Python, NumPy, SciPy, CVXPY with SCS, Matplotlib, and Jupyter. Tested package versions are pinned in `requirements.txt`.

## Repository

```text
assets/         Banner and methodological workflow
figures/        Reproducible mathematical illustrations
notebooks/      Three standalone model walkthroughs
src/            Inference, sampling, sensitivity and visualization modules
tests/          Mathematical and numerical checks
docs/           Assumptions and methodological details
DATA_SPEC.md    Input contracts
```

## Run locally

Use Python 3.12. From the project root:

```bash
python -m venv .venv
# Activate the environment for your operating system, then:
python -m pip install -r requirements.txt
```

In PowerShell, set the module path and run tests or generate figures:

```powershell
$env:PYTHONPATH = "$PWD/src"
python -m unittest discover -s tests -v
python -m audience_vote.visualization
```

Open each notebook from Jupyter with this environment's kernel; each locates `src` from the repository root or `notebooks` directory. Notebooks contain no saved outputs. The scripts load no competition data.

## Testing and interpretation

The tests check solver success and infeasibility, simplex and elimination constraints, reproducible feasible sampling, an analytic two-candidate case, a basic three-chain R-hat smoke check, tie handling and critical weights. These checks do not establish mixing for other polytopes, validate the historical data or prove prediction performance.

The hit-and-run sample quantiles describe the chosen uniform-volume model on the feasible region. The pale intervals in the uncertainty figure are linear-programming marginal feasible ranges; blue intervals are sample quantiles; the gold points are maximum-entropy estimates. None is an observed vote total. Using the observed elimination in the inference constraints makes replay on that same outcome an in-sample consistency check, not independent prediction.

## Sources and scope

The original competition question and data are described in the [2026 MCM Problem C statement](https://www.contest.comap.com/undergraduate/contests/mcm/contests/2026/problems/2026_MCM_Problem_C.pdf). This reconstruction contains no original contest dataset, scraped data, team manuscript or empirical figures. Original team work and third-party materials are not redistributed here; ownership and publication permissions should be confirmed before publishing. No license is asserted.

## Future Extensions

Potential work includes validating temporal smoothing and multi-elimination rules, reviewing feature timing and grouped out-of-sample evaluation for the original machine-learning exploration, and testing adaptive scoring mechanisms against clearly defined baselines. These extensions are not implemented or claimed as validated here.

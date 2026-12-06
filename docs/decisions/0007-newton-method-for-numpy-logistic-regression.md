# 0007: Newton's method for the NumPy logistic regression

**Status:** Accepted (6 December 2026)

## Context

The from-scratch NumPy logistic regression was first trained by mini-batch gradient
descent. In the first run of E01 (commit `1607fb7`) it reached 87.4% recall at a 1%
false-positive rate against 91.1% for scikit-learn's logistic regression, and 43.9%
against 99.7% on brute force, although both minimise the same objective.

The run records' training diagnostics showed why: the NumPy model ran all 30 of its
30 epochs, whereas scikit-learn's solver converged after 343 of 1,000 iterations. A
probe on a synthetic problem with strongly correlated features showed that more
epochs would not help. Gradient descent stalled within 5 epochs under every
learning-rate schedule tried, leaving predicted probabilities up to 0.11–0.16 away
from scikit-learn's. Flow features are highly correlated, so some directions of
the loss are almost flat; first-order methods move along them very slowly, and
mini-batch noise hides the remaining progress.

## Decision

Train the NumPy model with Newton's method (iteratively reweighted least squares)
and a backtracking line search. Each iteration uses the analytic gradient and
Hessian, both verified against finite differences in the tests. On the same
synthetic problem it converged in 7 iterations to scikit-learn's optimum (objective
difference below 1e-11; predicted probabilities within 1e-5).

## Consequences

- The NumPy and scikit-learn logistic regressions are expected to agree closely on
  real data; a test enforces agreement on a deliberately ill-conditioned problem.
- The NumPy model is deterministic, so its seed has no effect.
- Mini-batch gradient training is still demonstrated by the PyTorch MLP (Adam).
- The first E01 results are superseded and not committed; the comparison above is
  recorded here so the finding is not lost.

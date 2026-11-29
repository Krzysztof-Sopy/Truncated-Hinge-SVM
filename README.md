MATLAB implementation for the paper:
> Yichao Wu & Yufeng Liu (2007). Robust Truncated Hinge Loss Support Vector Machines.
> Journal of the American Statistical Association, 102(479): 974¨C983.
> DOI: 10.1198/016214507000000617

This code implements the RSVM using the Difference of Convex Functions Algorithm (DCA / CCCP).
The truncated hinge loss is robust against outliers; DCA decomposes the nonconvex truncated loss and repeatedly solves weighted standard SVM subproblems via `quadprog`.

## File structure
```

©À©¤©¤ Demo_RSVM.m                 % Main script: data loading, train/test split, run DCA and evaluation
©À©¤©¤ rsvm_dca_quadprog.m         % DCA (CCCP) main iteration loop for RSVM
©À©¤©¤ svm_dual_quadprog.m         % Dual QP solver for weighted SVM using quadprog
©À©¤©¤ rsvm_objective.m            % Compute full objective value of RSVM
©À©¤©¤ README.md
©À©¤©¤ X.txt                       % Feature matrix: one sample per row
©¸©¤©¤ Y.txt                       % Binary label vector, entries are +1 / -1

```

## Model overview
RSVM replaces the standard hinge loss with a **truncated hinge loss**: samples with large margin violations are capped, so outliers no longer dominate the objective.
The pipeline:
1. Z-score normalization of feature data.
2. 80% / 20% train¨Ctest partition.
3. DCA outer iteration: construct a convex surrogate weighted hinge loss at the current iterate.
4. Each surrogate is solved as a dual SVM quadratic program by `quadprog`.
5. Stop when relative objective change falls below the tolerance.
6. Report test accuracy, sensitivity, specificity and MCC.

Key parameters:
| Parameter | Description |
|---|---|
| `C` | Regularization / loss weight |
| `s` | Truncation threshold for the truncated hinge loss |
| `max_dca_iter` | Maximum DCA outer iterations |
| `tol_obj` | Relative stopping tolerance on objective |

## Requirements
- MATLAB
- Optimization Toolbox (for `quadprog`)
- `X.txt`, `Y.txt` placed in the working directory

## How to run
Place all `.m` files and data files in the same folder and run:
```matlab
Demo_RSVM
```
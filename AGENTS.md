# Working on CrochetSim

## Simulator changes

- Keep the compiler usable with the Python standard library alone. Put optional GUI and experiment dependencies outside the core import path.
- Preserve the meaning of existing programs. For language changes, add small valid and invalid examples to tests and update the language guide. Document mechanical assumptions and units when changing the solver.
- Run `python -m pytest -q` in the project environment and lint changed Python files with Ruff. For changes to geometry or rendering, inspect representative views and check convergence, residuals and intersections separately. A successful compile alone says nothing about physical feasibility.

## Benchmarks and experiments

- Keep repeatable simulator performance checks in `benchmarks/`. Put research runs in `experiments/<suite>/<task>/<NNN-short-name>/` and add a link to the experiment index. Use the next unused number within the task.
- Start each run's README with its question, sample selection, commands and limitations. Pin dataset and simulator revisions, model and prompt settings, seeds and metric definitions. Record manual interventions alongside the affected inputs.
- Commit scripts, reviewable DSL fixtures, checksums and compact numerical results. Keep downloads, reference data, raw responses, renders, caches and logs in the run's ignored `local/` directory. Check data terms before publishing artifacts. Never commit credentials or depend on private wrappers.
- Preserve completed baselines. Compare simulator revisions with the same DSL and solver settings. For a translation comparison, hold the original model responses fixed and verify their hashes. Give changed inputs or methods a new run ID and link its parent. Reuse unchanged scripts and fixtures by reference.
- Prefer offline replay for tests. Keep model calls explicit and separate from rendering and scoring. Report missing cases and failures in the denominator. Distinguish text similarity, translation coverage, convergence and visual fidelity.
- Before committing, inspect staged paths and run `git diff --cached --check`. If packaging rules change, check the source archive for local data as well.

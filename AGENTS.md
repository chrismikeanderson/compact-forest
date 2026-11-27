# Working on CompactForest

- Start with [CONTRIBUTING.md](CONTRIBUTING.md) for setup and acceptance checks. Read [the model guide](docs/model.md) before changing training, selection, or prediction.
- Treat `src/compact_forest/` as the source of truth. Make changes there and rebuild artifacts from it. Keep benchmark-only dependencies in `scripts/` and preserve the base inference dependency set.
- Preserve the scikit-learn estimator API and seeded behavior unless the task calls for a change. Verify joblib persistence within the same Python and dependency environment. When changing split or selection behavior, check which rows enter candidate training, which rows choose trees, and how scores and ties are resolved.
- Prefer the smallest change that solves the problem. For a behavior change, add or update a focused test and run `python -m unittest discover -s tests -v`. Build and check an installed wheel for packaging or persistence changes.
- Use the same data, splits, seeds, and timing setup when comparing models. State the scope of any quality or speed claim.
- Review evidence independently before accepting another agent's conclusion.

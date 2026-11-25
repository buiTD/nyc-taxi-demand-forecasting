# Engineering Guidelines

Coding discipline for everyone working on this repository — human or AI agent.
Adapted from Andrej Karpathy's observations on common LLM coding pitfalls
(inspiration: [multica-ai/andrej-karpathy-skills](https://github.com/multica-ai/andrej-karpathy-skills));
the wording and project-specific rules below are original to this repository.

## 1. Think before coding
- State assumptions explicitly. If a requirement, metric definition, split boundary,
  or data schema is ambiguous, ask instead of guessing.
- Surface tradeoffs and present alternatives when a decision is non-obvious.
- Push back when a simpler approach exists; do not silently over-build.
- Stop and name what is unclear rather than running with a hidden interpretation.

## 2. Simplicity first
- Write the minimum code that solves the stated problem; nothing speculative.
- No abstractions for single-use code, no unrequested "flexibility" or "configurability".
- No error handling for impossible scenarios; trust internal invariants.
- Prefer clear NumPy vectorization over loops, but do not prematurely optimize.
- Respect the **8GB RAM** constraint: DuckDB out-of-core (`memory_limit = '3GB'`),
  `float32`/`int32` feature tables, no `pandas.read_parquet` on raw files,
  **no Docker Desktop locally** (Dockerfile is built/smoke-tested on CI only).
- If 200 lines could be 50, rewrite it.

## 3. Surgical changes
- Touch only what the task requires; every changed line should trace to the request.
- Match existing style (Ruff, full type hints, Google-style docstrings).
- Do not refactor or "improve" adjacent, unrelated code.
- Remove only the imports/variables/functions YOUR change orphaned; leave pre-existing
  dead code alone (mention it instead of deleting).

## 4. Goal-driven execution
- Turn tasks into verifiable goals: write the failing test first, then make it pass.
- For core math (WAPE/MAE/Bias metrics, Ridge closed-form on the `float64` Gram matrix,
  rolling-origin splitter counted back from `T_end`, horizon-aware lag/leakage rules,
  simulator fleet/trip conservation, `forecast-reposition` ratio allocation):
  red tests before implementation.
- State a short plan with a verify step per item for multi-step work.
- Before committing, run the pre-commit checks in [docs/commit-convention.md](docs/commit-convention.md).
  Keep `main` CI green; fix forward promptly.

## Project hard rules
- Package management: `uv` only (local commands need `--system-certs` behind the proxy CA;
  CI on Ubuntu does not). Input/output validation: Pydantic v2.
- Conventional Commits; see [docs/commit-convention.md](docs/commit-convention.md).
- Never commit secrets, `.env`, or large artifacts (`data/`, `*.parquet`, model `*.txt`).
  Raw data is fetched from public NYC TLC Parquet via `scripts/download_data.py`;
  only small CI fixtures (`tests/fixtures/`, < 1 MB) are committed.
- `src/` must not import `scikit-learn` (it lives in the dev group for the Ridge parity test only).
- Statistical honesty: simulator KPIs are **relative comparisons between policies under the
  same assumptions**, never absolute real-world claims. Disclose that `F0` is an experimental
  design parameter estimated from the held-out exploration tier, that `tau_intra = 2 min` is an
  assumption, and distinguish calendar-day dispersion from Monte Carlo seed-CI. Never label a
  demo "production-scale". See the Limitations section of `README.md` and `docs/model_card.md` (both written at W7).
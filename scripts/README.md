# Repository scripts

All InferSSD scripts live under `scripts/`, organized by responsibility:

- **`scripts/install.sh`, `scripts/install.ps1`**: User-facing install entry points (kept at the `scripts/` root as stable published URLs).
- **`scripts/engine-resources.py`**: Compatibility forwarding entry point to `scripts/dev/engine-resources.py` so already-published installers targeting newer revisions keep working.
- **`scripts/bench/`**: The cross-platform benchmark (`run.py`, its client `chat.py`, and the fixed `prompts/`); see [bench/README.md](bench/README.md).
- **`scripts/dev/`**: Local contributor verification and development utilities (`preflight.py`, `verify-local.py`, `check-native.py`, `engine-resources.py`, `upstream-snapshot.sh`, `moe-copy-lru-sim.py`, `readme-models-chart.py`) and the real-client `traces/` that `verify-local.py` replays.
- **`scripts/ci/`**: Hosted CI, repository hygiene, layering, layout, PR-title, and issue-triage gates (`check-pr-title.py`, `public-scan.py`, `check-layout.py`, `check-layering.py`, `runtime_boundaries.py`, `run-ci-manifest.py`, `triage.py`, `ci-toolchain.Dockerfile`).
- **`scripts/release/`**: macOS, Windows, and Docker packaging, code signing, release-asset preparation, CDN publishing, and app-profile tools.
- **`scripts/tests/`**: Unit tests for `scripts/bench/`, `scripts/ci/` and `scripts/dev/`.

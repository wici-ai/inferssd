Describe the problem, root cause, resulting behavior, and which existing `main` mechanism this change extends. Include a minimal reproduction when useful.

The title becomes the commit subject on `main`; use `area: summary` as described in [AGENTS.md](https://github.com/wici-ai/inferssd/blob/main/AGENTS.md). Keep PRs in **Draft** while iterating and mark **Ready for review** after local checks and Hosted CI pass.

Validation:

- [ ] `python3 scripts/inferssd/preflight.py --title "<PR title>"` passed locally.
- [ ] Relevant unit, CI, and regression tests pass with no unexpected skips.
- [ ] Applicable native builds (CPU/CUDA/ROCm/Vulkan/Metal) checked; runtime/perf claims record base/candidate SHAs, OS, device class, backend, model/quantization, and counters.
- [ ] Third-party license notices (`NOTICE`, chat templates) and affected documentation are updated where applicable.
- [ ] Change follows the engineering principles and checklist in [AGENTS.md](https://github.com/wici-ai/inferssd/blob/main/AGENTS.md).

State any remaining hardware coverage gaps or compatibility limits.

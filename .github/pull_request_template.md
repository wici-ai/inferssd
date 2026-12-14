Describe the problem, root cause, resulting behavior, and which existing `main` mechanism this change extends. Include a minimal reproduction when useful.

The title becomes the commit subject on `main`; use `area: summary` as described in [AGENTS.md](https://github.com/wici-ai/inferssd/blob/main/AGENTS.md). Keep PRs in **Draft** while iterating and mark **Ready for review** once local checks pass. This starts full Hosted CI and, for collaborators with write access, automated review.

Validation:

- [ ] `python3 scripts/dev/preflight.py --title "<PR title>"` passed locally.
- [ ] Relevant unit, CI, and regression tests pass with no unexpected skips.
- [ ] Applicable native builds (CPU/CUDA/ROCm/Vulkan/Metal) checked; runtime/model/server/perf changes ran `python3 scripts/dev/verify-local.py` (512 A/B + E2E & mandatory 4K/36K long prompt) and record base/candidate SHAs, OS, device class, backend, model/quantization, counters, and E2E results.
- [ ] Third-party license notices (`NOTICE`, chat templates) and affected documentation are updated where applicable.
- [ ] Change follows the engineering principles and checklist in [AGENTS.md](https://github.com/wici-ai/inferssd/blob/main/AGENTS.md).

State any remaining hardware coverage gaps or compatibility limits.

Describe the problem, root cause, resulting behavior, and which existing `main` mechanism this change extends. Include a minimal reproduction when useful.

The title becomes the commit subject on `main` and this description its body. [AGENTS.md](https://github.com/wici-ai/inferssd/blob/main/AGENTS.md) has the title format, when to move from **Draft** to **Ready for review**, and what each check below asks for.

Validation:

- [ ] `python3 scripts/dev/preflight.py --title "<PR title>"` passed locally.
- [ ] Relevant unit, CI, and regression tests pass with no unexpected skips.
- [ ] Applicable native builds (CPU/CUDA/ROCm/Vulkan/Metal) checked; runtime/model/server/perf changes ran `python3 scripts/dev/verify-local.py` and pasted its printed summary below.
- [ ] Third-party license notices (`NOTICE`, chat templates) and affected documentation are updated where applicable.
- [ ] Change follows the engineering principles and checklist in [AGENTS.md](https://github.com/wici-ai/inferssd/blob/main/AGENTS.md).

State any remaining hardware coverage gaps or compatibility limits.

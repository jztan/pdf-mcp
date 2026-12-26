#!/usr/bin/env bash
# Shared pip-audit invocation. Used by:
#   - .github/workflows/ci.yml
#   - .github/workflows/dependency-review.yml
#   - .github/workflows/publish-pypi.yml
#   - scripts/release.py (preflight)
#
# Audits the project's LOCKED runtime dependency tree (what `pip install pdf-mcp`
# actually ships), NOT the ambient Python environment. Auditing the live
# interpreter is fragile: a uv-managed .venv has no pip, so bare `pip-audit`
# silently falls back to whatever global/pyenv Python is on PATH and audits
# unrelated packages. Exporting the lockfile makes the gate deterministic and
# identical locally and in CI.
#
# Queries osv.dev rather than pip-audit's default `pypi` service. The PyPI
# Advisory Database mirrors OSV records but can carry them incompletely: for
# authlib it held only the 1.6.x affected range of GHSA-r95x-qfjj-fjj2 and
# GHSA-w8p2-r796-3vmq, omitting the second range (introduced 1.7.0, fixed
# 1.7.1). The locked 1.7.0 was affected by both and the gate still reported
# clean. Same failure mode as the ambient-interpreter case above: green for the
# wrong reason. osv.dev carries both ranges.
#
# Blind spot: pip-audit evaluates each exported line's environment marker
# against the interpreter running it, so a lock entry forked for another
# Python (`pillow==12.3.0 ; python_full_version < '3.11'`) is skipped, not
# audited. Measured 2026-10-25: a lock that kept a vulnerable Pillow for 3.10
# only reported clean. Prefer one version per package over a marker fork.
#
# Keep any ignore list here, in one place, so local preflight and CI cannot
# drift. Each entry needs a reason and a removal condition.
#
# CVE-2026-137940 (GHSA-rr9w-vmjp-9cg9): Pillow ImageMath integer divide/modulo
# traps on INT32_MIN / -1. Affects every release through 13.0.0 with no fixed
# version yet. Unreachable here: nothing in src/ or any runtime dependency
# imports ImageMath (checked 2026-12-23). Remove once Pillow ships a fix and
# the floor in pyproject.toml is raised to it.
set -eo pipefail

ignores=(
  --ignore-vuln CVE-2026-137940
)

req="$(mktemp)"
trap 'rm -f "$req"' EXIT
uv export --frozen --no-dev --no-emit-project --format requirements-txt -o "$req"

exec pip-audit \
  --vulnerability-service osv \
  --requirement "$req" "${ignores[@]}" "$@"

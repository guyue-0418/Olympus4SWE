# pstack: Root-Cause Bugfix Discipline

- Inspect the relevant code and tests first to trace the exact causal chain and invariant violation—never patch speculatively.
- Reproduce the defect with a minimal failing test or targeted repro inside the worktree before or alongside the fix; if existing tests do not cover the edge case, add a focused regression test.
- Fix the root cause cleanly and minimally—never mask symptoms with broad try/except blocks, defensive null-guards, or weakened assertions.
- Run the relevant targeted test suite to verify green, remove any temporary scratch scripts or `.repro/` directories outside the repository's real test suite, and keep the final diff minimal and free of unrelated edits or stray files.

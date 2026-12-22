# Duck Ai — GitHub Issue Fixer Agent

**Duck Ai** is an autonomous coding agent that reads a GitHub issue, explores a local repo,
proposes a fix as a unified diff, verifies it by running the repo's own tests
in a sandbox copy, iterates over candidate patches until the suite passes,
and writes the pull-request description. Pure Python stdlib — no API keys,
runs fully offline against a local issue fixture.

## Quick start

```bash
python3 -m issue_agent demo          # offline end-to-end demo
python3 -m unittest discover -s tests -v
```

The demo ships a buggy repo (`demo/buggy_repo/calculator.py`, where
`average()` divides by `len(numbers) + 1`) and an issue fixture
(`demo/issue.json`, issue #42). The agent finds the off-by-one, patches it in
a sandbox, the 5 demo tests pass, and it prints the diff + PR description.

Against your own repo / a real issue:

```bash
python3 -m issue_agent --issue issue.json --repo /path/to/checkout
GITHUB_TOKEN=... python3 -m issue_agent --github owner/repo#123 --repo /path/to/checkout
```

## Architecture

```
issue (fixture JSON or GitHub API)
        │
        ▼
┌─────────────┐   keywords    ┌──────────────┐
│  PERCEIVE   │ ────────────▶ │   EXPLORE    │  grep-rank source files
└─────────────┘               └──────┬───────┘
                                     ▼
                              ┌──────────────┐
                              │    PLAN      │  candidate patches from
                              └──────┬───────┘  bug-pattern mutations,
                                     ▼          scored by prior + relevance
        ┌────────────────────────────────────────────┐
        │  ACT ──▶ sandbox copy ──▶ run test suite   │
        │    ▲                            │          │
        │    └────── REFLECT ◀── pass/fail┘          │
        └────────────────────────────────────────────┘
                                     │ all tests pass
                                     ▼
                        unified diff + PR description
```

| Component | File | Role |
|---|---|---|
| Issue model + GitHub client | `issue_agent/core.py` | Fixture loading, real API fetch via `GITHUB_TOKEN`, keyword extraction |
| Explorer | `explore_repo`, `grep` | Ranks files by issue-keyword hits |
| Planner | `generate_candidates` | Search-based repair: 18 mutation rules (off-by-one, boundary, operator/logic flips) scored by prior × keyword relevance |
| Sandbox | `fix_issue` loop | Fresh temp copy per attempt; original repo never mutated |
| Verifier | `run_tests` | `unittest discover` as the ground-truth oracle |
| PR writer | `pr_description` | Problem, root cause, diff, verification output, `Closes #N` |

## Agent patterns (Anthropic-style)

This project is a small, concrete instance of the patterns Anthropic
describes in *Building Effective Agents*:

- **Augmented LLM / tool use** — the agent is a loop around tools
  (file search, grep, patch application, test runner), not a single
  generation. Here the "brain" is a deterministic planner so it runs
  offline; swapping `generate_candidates` for an LLM call keeps the same
  loop, tools, and verification.
- **Evaluator–optimizer loop** — a generator proposes candidate patches,
  an evaluator (the test suite) judges them, and feedback (pass/fail)
  drives the next iteration, up to `max_attempts`. Termination is
  guaranteed: success, already-passing baseline, or exhausted candidates.
- **Prompt chaining / workflow decomposition** — perceive → explore →
  plan → act → reflect → ship are separate, inspectable stages; the plan
  is printed as a trace so every decision is auditable.
- **Grounding in environment feedback** — a fix is only accepted when the
  environment (tests in a sandbox) confirms it, never because it "looks
  right". Failed attempts are recorded with their output.
- **Sandboxing / least privilege** — attempts run in disposable temp
  copies; the agent emits a diff and PR text for human review instead of
  pushing. A human merges.
- **Start simple** — no framework, no dependencies: the loop, tools, and
  oracle are ~350 lines of stdlib Python you can read in one sitting.

## Limitations (honest ones)

- The planner fixes single-line bugs matching known patterns
  (off-by-one, boundary, operator/logic flips). Multi-line or
  design-level fixes need an LLM-backed candidate generator.
- Verification is only as good as the repo's test suite — no tests, no oracle.
- It proposes; it does not push branches or open PRs (by design).

## Tests

9 tests cover keyword extraction, plan phases, file ranking, candidate
ordering, diff generation, missing-line errors, end-to-end demo fix,
loop termination on unfixable issues, and the already-passing baseline.

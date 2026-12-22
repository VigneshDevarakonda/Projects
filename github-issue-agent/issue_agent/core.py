"""GitHub Issue Fixer agent: perceive -> plan -> act -> reflect.

Pure stdlib. Offline by default: issues come from a local JSON fixture and
fixes are proposed by a search-based repair planner (candidate patches are
generated from common bug patterns, then verified by running the repo's own
tests in a sandbox copy). If GITHUB_TOKEN is set, issues can be fetched from
the real GitHub API instead.
"""
from __future__ import annotations

import difflib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path


# ---------------------------------------------------------------- models
@dataclass
class Issue:
    number: int
    title: str
    body: str
    labels: list = field(default_factory=list)
    url: str = ""

    @classmethod
    def from_dict(cls, d: dict) -> "Issue":
        return cls(
            number=int(d.get("number", 0)),
            title=d.get("title", ""),
            body=d.get("body", "") or "",
            labels=[l.get("name", l) if isinstance(l, dict) else l
                    for l in d.get("labels", [])],
            url=d.get("html_url", d.get("url", "")),
        )

    @property
    def keywords(self) -> list:
        text = f"{self.title} {self.body}".lower()
        words = re.findall(r"[a-z_][a-z0-9_]{2,}", text)
        stop = {"the", "and", "for", "with", "when", "should", "returns",
                "return", "wrong", "bug", "issue", "expected", "actual",
                "instead", "this", "that", "from", "into", "have", "does"}
        seen, out = set(), []
        for w in words:
            if w not in stop and w not in seen:
                seen.add(w)
                out.append(w)
        return out


@dataclass
class Candidate:
    path: str          # repo-relative path
    old_line: str
    new_line: str
    rationale: str
    score: float = 0.0


@dataclass
class Attempt:
    index: int
    candidate: Candidate
    passed: bool
    output: str


@dataclass
class FixResult:
    issue: Issue
    success: bool
    diff: str = ""
    pr_description: str = ""
    attempts: list = field(default_factory=list)
    explored_files: list = field(default_factory=list)
    plan: list = field(default_factory=list)


# ---------------------------------------------------------------- github
def load_issue_fixture(path: str | Path) -> Issue:
    return Issue.from_dict(json.loads(Path(path).read_text()))


def fetch_issue(owner: str, repo: str, number: int,
                token: str | None = None) -> Issue:
    """Fetch from the real GitHub API (needs network; token optional)."""
    token = token or os.environ.get("GITHUB_TOKEN", "")
    req = urllib.request.Request(
        f"https://api.github.com/repos/{owner}/{repo}/issues/{number}",
        headers={"Accept": "application/vnd.github+json",
                 **({"Authorization": f"Bearer {token}"} if token else {})})
    with urllib.request.urlopen(req, timeout=15) as resp:
        return Issue.from_dict(json.loads(resp.read()))


# ---------------------------------------------------------------- explore
SKIP_DIRS = {".git", "__pycache__", ".venv", "node_modules"}


def explore_repo(repo: Path, keywords: list) -> list:
    """Rank source files by keyword hits (grep-style), tests excluded first."""
    scored = []
    for p in sorted(repo.rglob("*.py")):
        if any(part in SKIP_DIRS for part in p.parts):
            continue
        text = p.read_text(errors="ignore").lower()
        hits = sum(text.count(k) for k in keywords)
        is_test = p.name.startswith("test_") or p.name.endswith("_test.py")
        scored.append((hits - (100 if is_test else 0), str(p.relative_to(repo))))
    scored.sort(reverse=True)
    return [name for score, name in scored if score > -100]


def grep(repo: Path, pattern: str) -> list:
    out = []
    rx = re.compile(pattern)
    for p in sorted(repo.rglob("*.py")):
        if any(part in SKIP_DIRS for part in p.parts):
            continue
        for i, line in enumerate(p.read_text(errors="ignore").splitlines(), 1):
            if rx.search(line):
                out.append(f"{p.relative_to(repo)}:{i}: {line.strip()}")
    return out


# ---------------------------------------------------------------- planner
# Search-based repair: small, semantics-aware mutations of a single line.
# Each rule: (regex, replacement-template, rationale, prior-score)
MUTATIONS = [
    (r"len\((\w+)\)\s*\+\s*1", r"len(\1)", "off-by-one: len(x)+1 -> len(x)", 0.95),
    (r"len\((\w+)\)\s*-\s*1", r"len(\1)", "off-by-one: len(x)-1 -> len(x)", 0.80),
    (r"range\((\w+)\s*\+\s*1\)", r"range(\1)", "off-by-one in range bound", 0.70),
    (r"range\((\w+)\s*-\s*1\)", r"range(\1)", "off-by-one in range bound", 0.70),
    (r"(\w+)\s*\+\s*1(?=\s*[,)\]])", r"\1", "spurious +1", 0.55),
    (r"(\w+)\s*-\s*1(?=\s*[,)\]])", r"\1", "spurious -1", 0.55),
    (r"(?<![<>=!])<(?![<=])", r"<=", "boundary: < -> <=", 0.60),
    (r"(?<![<>=!])>(?![>=])", r">=", "boundary: > -> >=", 0.60),
    (r"<=", r"<", "boundary: <= -> <", 0.50),
    (r">=", r">", "boundary: >= -> >", 0.50),
    (r"(?<![+\-*/%])\+(?![+=])", r"-", "operator swap: + -> -", 0.35),
    (r"(?<![+\-*/%])-(?![-=])", r"+", "operator swap: - -> +", 0.35),
    (r"(?<![*/])\*(?![*=])", r"/", "operator swap: * -> /", 0.30),
    (r"(?<![*/])/(?![/=])", r"*", "operator swap: / -> *", 0.30),
    (r"==(?!=)", r"!=", "condition flip: == -> !=", 0.30),
    (r"!=", r"==", "condition flip: != -> ==", 0.30),
    (r"\band\b", r"or", "logic flip: and -> or", 0.25),
    (r"\bor\b", r"and", "logic flip: or -> and", 0.25),
]


def plan(issue: Issue, files: list) -> list:
    return [
        f"Perceive: issue #{issue.number} '{issue.title}' "
        f"(keywords: {', '.join(issue.keywords[:6])})",
        f"Explore: ranked {len(files)} source file(s); top: "
        f"{files[0] if files else 'none'}",
        "Plan: generate candidate patches from bug-pattern mutations, "
        "highest prior first",
        "Act: apply each candidate in a sandbox copy, run the test suite",
        "Reflect: keep the first candidate that makes all tests pass; "
        "otherwise iterate with the next candidate",
        "Ship: emit unified diff + PR description",
    ]


def generate_candidates(repo: Path, files: list, keywords: list) -> list:
    """All single-line mutation candidates, best first.

    Lines mentioning issue keywords get a relevance boost, so the planner
    tries the most plausible fix first (and usually needs 1 attempt).
    """
    cands = []
    for rel in files:
        lines = (repo / rel).read_text(errors="ignore").splitlines()
        for line in lines:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            relevance = 0.25 * sum(1 for k in keywords if k in line.lower())
            for pattern, repl, why, prior in MUTATIONS:
                if re.search(pattern, line):
                    new = re.sub(pattern, repl, line, count=1)
                    if new != line:
                        cands.append(Candidate(rel, line, new, why,
                                               prior + relevance))
    cands.sort(key=lambda c: -c.score)
    # de-duplicate identical edits
    seen, unique = set(), []
    for c in cands:
        key = (c.path, c.old_line, c.new_line)
        if key not in seen:
            seen.add(key)
            unique.append(c)
    return unique


# ---------------------------------------------------------------- patching
def apply_candidate(repo: Path, cand: Candidate) -> str:
    """Apply in-place; return unified diff."""
    path = repo / cand.path
    before = path.read_text()
    after = before.replace(cand.old_line, cand.new_line, 1)
    if after == before:
        raise ValueError(f"line not found in {cand.path}: {cand.old_line!r}")
    path.write_text(after)
    return "".join(difflib.unified_diff(
        before.splitlines(keepends=True), after.splitlines(keepends=True),
        fromfile=f"a/{cand.path}", tofile=f"b/{cand.path}"))


def run_tests(repo: Path, timeout: int = 60) -> tuple:
    proc = subprocess.run(
        [sys.executable, "-m", "unittest", "discover", "-v"],
        cwd=repo, capture_output=True, text=True, timeout=timeout)
    return proc.returncode == 0, (proc.stdout + proc.stderr).strip()


# ---------------------------------------------------------------- PR text
def pr_description(issue: Issue, cand: Candidate, attempts: int,
                   test_output: str) -> str:
    tail = "\n".join(test_output.splitlines()[-4:])
    return f"""## Fix #{issue.number}: {issue.title}

### Problem
{issue.body.strip()}

### Root cause / change
In `{cand.path}`: {cand.rationale}

```diff
- {cand.old_line.strip()}
+ {cand.new_line.strip()}
```

### Verification
The agent tried {attempts} candidate patch(es) in a sandbox copy of the
repo; this was the first to make the full test suite pass:

```
{tail}
```

Closes #{issue.number}
"""


# ---------------------------------------------------------------- agent loop
def fix_issue(issue: Issue, repo: str | Path, max_attempts: int = 25) -> FixResult:
    """Perceive-plan-act-reflect loop. Never mutates the original repo:
    every attempt runs in a fresh sandbox temp copy."""
    repo = Path(repo)
    files = explore_repo(repo, issue.keywords)
    result = FixResult(issue=issue, success=False,
                       explored_files=files, plan=plan(issue, files))

    # Baseline: if tests already pass, there is nothing to fix.
    with tempfile.TemporaryDirectory() as tmp:
        sandbox = Path(tmp) / "repo"
        shutil.copytree(repo, sandbox)
        passed, _ = run_tests(sandbox)
        if passed:
            result.plan.append("Reflect: tests already pass; no fix needed")
            result.success = True
            return result

    candidates = generate_candidates(repo, files, issue.keywords)
    for i, cand in enumerate(candidates[:max_attempts], 1):
        with tempfile.TemporaryDirectory() as tmp:
            sandbox = Path(tmp) / "repo"
            shutil.copytree(repo, sandbox)
            try:
                diff = apply_candidate(sandbox, cand)
            except ValueError:
                continue
            passed, output = run_tests(sandbox)
        result.attempts.append(Attempt(i, cand, passed, output))
        if passed:
            result.success = True
            result.diff = diff
            result.pr_description = pr_description(issue, cand, i, output)
            result.plan.append(
                f"Reflect: attempt {i} passed all tests ({cand.rationale})")
            return result
        result.plan.append(
            f"Reflect: attempt {i} failed ({cand.rationale}); trying next")
    result.plan.append("Reflect: exhausted candidates; no passing fix found")
    return result

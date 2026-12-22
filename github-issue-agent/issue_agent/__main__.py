"""CLI: python -m issue_agent demo | --issue issue.json --repo path
       python -m issue_agent --github owner/repo#123 --repo path
"""
import argparse
import sys
from pathlib import Path

from .core import fetch_issue, fix_issue, load_issue_fixture

ROOT = Path(__file__).resolve().parent.parent


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="issue_agent")
    ap.add_argument("command", nargs="?", choices=["demo"])
    ap.add_argument("--issue", help="local issue JSON fixture")
    ap.add_argument("--github", help="owner/repo#number (uses GITHUB_TOKEN)")
    ap.add_argument("--repo", help="path to local repo checkout")
    ap.add_argument("--max-attempts", type=int, default=25)
    ap.add_argument("--out", help="write PR description to this file")
    args = ap.parse_args(argv)

    if args.command == "demo":
        issue = load_issue_fixture(ROOT / "demo" / "issue.json")
        repo = ROOT / "demo" / "buggy_repo"
    elif args.github:
        slug, _, num = args.github.partition("#")
        owner, _, name = slug.partition("/")
        issue = fetch_issue(owner, name, int(num))
        repo = Path(args.repo or ".")
    elif args.issue:
        issue = load_issue_fixture(args.issue)
        repo = Path(args.repo or ".")
    else:
        ap.print_help()
        return 2

    result = fix_issue(issue, repo, max_attempts=args.max_attempts)
    for step in result.plan:
        print(f"  {step}")
    print()
    if result.diff:
        print(result.diff)
    if result.pr_description:
        print(result.pr_description)
        if args.out:
            Path(args.out).write_text(result.pr_description)
    print("SUCCESS" if result.success else "NO FIX FOUND",
          f"after {len(result.attempts)} attempt(s)")
    return 0 if result.success else 1


if __name__ == "__main__":
    sys.exit(main())

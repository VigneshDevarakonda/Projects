"""Run the offline demo without installing the package.

    python examples/demo.py            # uses ./agent_memory.db
    python examples/demo.py /tmp/x.db  # uses a throwaway database
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent_orchestrator.cli import main

if __name__ == "__main__":
    db = sys.argv[1] if len(sys.argv) > 1 else "agent_memory.db"
    raise SystemExit(main(["--db", db, "demo"]))

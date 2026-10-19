"""Start (or reuse) the local embedded Postgres used instead of Supabase during development.

Usage: uv run python scripts/localdb.py   -> prints the DATABASE_URL and leaves the server running.
Stop it with: uv run python scripts/localdb.py stop
"""
import sys
from pathlib import Path

import pgserver

PGDATA = Path.home() / ".relay-pgdata"  # outside the repo: pgserver breaks on paths with spaces

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "stop":
        pgserver.get_server(PGDATA, cleanup_mode="stop")
        print("stopped")
    else:
        server = pgserver.get_server(PGDATA, cleanup_mode=None)
        print(server.get_uri())

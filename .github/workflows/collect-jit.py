"""Keep only the basic timing records from this job's two CubeCL environments."""
import os
import sqlite3
from pathlib import Path

prefix = os.environ["BURN_TEST_ENVIRONMENT"]
output = Path("jit-records")
output.mkdir(exist_ok=True)
for path in sorted(Path("target/environment").glob(f"{prefix}-*.db")):
    with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as source:
        with sqlite3.connect(output / path.name) as target:
            target.execute("CREATE TABLE entries (namespace TEXT, value BLOB)")
            rows = source.execute(
                "SELECT namespace, value FROM entries WHERE namespace LIKE 'records/v1/%'"
            )
            target.executemany("INSERT INTO entries VALUES (?, ?)", rows)
            for kind, count in target.execute(
                "SELECT namespace, count(*) FROM entries GROUP BY namespace"
            ):
                print(path.name, kind, count)

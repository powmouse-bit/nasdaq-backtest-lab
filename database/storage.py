import json
import sqlite3
from datetime import datetime, timezone


class Storage:
    """Session-private SQLite, with portable JSON for persistence across sessions."""
    def __init__(self):
        self.db = sqlite3.connect(":memory:", check_same_thread=False)
        self.db.execute("CREATE TABLE strategies (name TEXT PRIMARY KEY, payload TEXT, updated TEXT)")

    def save(self, name, payload):
        name = name.strip()
        if not 1 <= len(name) <= 100:
            raise ValueError("이름은 1~100자여야 합니다.")
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO strategies VALUES (?, ?, ?)",
                            (name, json.dumps(payload, ensure_ascii=False, default=str),
                             datetime.now(timezone.utc).isoformat()))

    def load(self, name):
        row = self.db.execute("SELECT payload FROM strategies WHERE name=?", (name,)).fetchone()
        return json.loads(row[0]) if row else None

    def names(self):
        return [row[0] for row in self.db.execute("SELECT name FROM strategies ORDER BY updated DESC")]

    def delete(self, name):
        with self.db:
            self.db.execute("DELETE FROM strategies WHERE name=?", (name,))

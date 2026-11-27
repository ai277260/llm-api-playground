import json
import sqlite3
from pathlib import Path

from playground.adapters.base import Message


class LogStore:
    def __init__(self, path: str | Path = "playground.db"):
        self.path = str(path)
        with sqlite3.connect(self.path) as db:
            db.execute("""CREATE TABLE IF NOT EXISTS calls (
                id INTEGER PRIMARY KEY, provider TEXT NOT NULL, model TEXT NOT NULL,
                messages TEXT NOT NULL, raw_output TEXT, usage TEXT NOT NULL,
                latency_ms REAL NOT NULL, status TEXT NOT NULL, created_at TEXT DEFAULT CURRENT_TIMESTAMP)""")

    async def write(self, provider: str, model: str, messages: list[Message], raw, usage: dict,
                    latency_ms: float, status: str) -> None:
        with sqlite3.connect(self.path) as db:
            db.execute("INSERT INTO calls(provider,model,messages,raw_output,usage,latency_ms,status) VALUES(?,?,?,?,?,?,?)",
                       (provider, model, json.dumps([m.model_dump() for m in messages]), json.dumps(raw, default=str),
                        json.dumps(usage), latency_ms, status))

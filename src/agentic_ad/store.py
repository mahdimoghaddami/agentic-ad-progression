import json
import sqlite3
from pathlib import Path
from .contracts import digest

class Store:
    """Application-immutable, hash-chained log. Not protection from a hostile DB owner."""
    def __init__(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x"): pass  # Never overwrite or append a second replay accidentally.
        self.db = sqlite3.connect(path)
        self.db.executescript('''
            CREATE TABLE log (seq INTEGER PRIMARY KEY, kind TEXT, patient TEXT, day TEXT,
                              payload TEXT NOT NULL, previous_hash TEXT, hash TEXT);
            CREATE TRIGGER no_update BEFORE UPDATE ON log BEGIN SELECT RAISE(ABORT,'immutable'); END;
            CREATE TRIGGER no_delete BEFORE DELETE ON log BEGIN SELECT RAISE(ABORT,'immutable'); END;
        ''')
        self.previous = "GENESIS"

    def add(self, kind, patient, day, payload):
        data = {"kind": kind, "patient": patient, "day": day, "payload": payload, "previous": self.previous}
        current = digest(data)
        self.db.execute("INSERT INTO log(kind,patient,day,payload,previous_hash,hash) VALUES(?,?,?,?,?,?)",
                        (kind, patient, day, json.dumps(payload, allow_nan=False), self.previous, current))
        self.db.commit()
        self.previous = current

    def close(self): self.db.close()

def read_log(path):
    db = sqlite3.connect(Path(path).resolve().as_uri()+"?mode=ro", uri=True)
    try:
        rows = []
        prev = "GENESIS"
        for seq, kind, patient, day, payload, previous, hashed in db.execute("SELECT * FROM log ORDER BY seq"):
            payload = json.loads(payload)
            if previous != prev or digest({"kind": kind, "patient": patient, "day": day,
                                           "payload": payload, "previous": prev}) != hashed:
                raise ValueError("Audit hash chain does not verify")
            rows.append({"seq": seq, "kind": kind, "patient": patient, "day": day, "payload": payload})
            prev = hashed
        return rows
    finally: db.close()

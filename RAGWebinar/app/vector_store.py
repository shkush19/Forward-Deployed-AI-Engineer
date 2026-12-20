import json, sqlite3 
from pathlib import Path
import numpy as np 

ROOT = Path(__file__).resolve().parent.parent 
DB = ROOT / "data" / "processed" / "vector_store.db"

def initialize():
    DB.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB) as C:
        C.execute("""
            CREATE TABLE IF NOT EXISTS chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source TEXT NOT NULL,
                content TEXT NOT NULL,
                embedding TEXT NOT NULL
            )
        """)
def replace_document(source, chunks, embedding):
    if len(chunks) != len(embedding):
        raise ValueError("Content and embedding lengths do not match.")
    initialize()
    with sqlite3.connect(DB) as C:
        C.execute("DELETE FROM chunks WHERE source = ?", (source,))
        C.executemany(
            "INSERT INTO chunks (source, content, embedding) VALUES (?, ?, ?)",
            [(source,t,json.dumps(v.tolist())) for t,v  in zip(chunks, embedding)]
        )

def get_chunks():
    initialize()
    with sqlite3.connect(DB) as C:
        rows = C.execute("SELECT id, source, content, embedding FROM chunks").fetchall()
    return [{
            "id": r[0],
            "source": r[1],
            "content": r[2],
            "embedding": np.asarray(json.loads(r[3]), dtype=np.float32)} for r in rows]
        
def get_source():
    initialize()
    with sqlite3.connect(DB) as c:
        return[r[0] for r in c.execute('SELECT DISTINCT source FROM chunks ORDER BY source')]

def remove_source(source):
    initialize()
    with sqlite3.connect(DB) as c:
        c.execute("DELETE FROM chunks WHERE source=?", (source))
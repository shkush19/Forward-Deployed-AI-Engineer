import re
import numpy as np
from app.embedding_generator import generate_embeddings
from app.vector_store import get_chunks 

def cosine(a,b):
    d = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a,b) / d) if d else 0.0

def keyword_score(query, text):
   q = set(re.findall(r"\\b\\w+\\b", query.lower()))
   t = set(re.findall(r"\\b\\w+\\b", text.lower()))
   return len(q&t) / len(q) if q else 0.0

def hybrid_search(query, top_k=4):
    docs = get_chunks()
    if not docs: return[]

    qv = generate_embeddings([query])[0]
    results = []
    for d in docs:
        s = cosine(qv, d['embedding'])
        k = keyword_score(query, d['content'])
        results.append({**{x:d[x] for x in ['source','content']}, 
                        'semantic_score': s,'keyword_score': k,
                        'score': 0.7*s + 0.3*k})
    return sorted(results, key=lambda x: x['score'], reverse=True)[:top_k]

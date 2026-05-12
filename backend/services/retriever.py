import chromadb
import os
import glob

_client = None
_collection = None


def _get_collection():
    global _client, _collection
    if _collection is None:
        _client = chromadb.Client()
        _collection = _client.create_collection(name="clinical_guidelines", get_or_create=True)
        _load_guidelines()
    return _collection


def _load_guidelines():
    guidelines_dir = os.path.join(os.path.dirname(__file__), "..", "data", "guidelines")
    files = glob.glob(os.path.join(guidelines_dir, "*.txt"))

    documents = []
    metadatas = []
    ids = []

    for i, filepath in enumerate(files):
        with open(filepath, "r") as f:
            content = f.read()

        chunks = _chunk_text(content, max_chars=500)
        source = os.path.basename(filepath).replace(".txt", "")

        for j, chunk in enumerate(chunks):
            documents.append(chunk)
            metadatas.append({"source": source, "chunk_index": j})
            ids.append(f"{source}_{j}")

    if documents:
        _collection.add(documents=documents, metadatas=metadatas, ids=ids)


def _chunk_text(text: str, max_chars: int = 500) -> list[str]:
    lines = text.strip().split("\n")
    chunks = []
    current = ""
    for line in lines:
        if len(current) + len(line) + 1 > max_chars and current:
            chunks.append(current.strip())
            current = line
        else:
            current = current + "\n" + line if current else line
    if current.strip():
        chunks.append(current.strip())
    return chunks


def retrieve_evidence(query: str, top_k: int = 3) -> list[dict]:
    collection = _get_collection()
    results = collection.query(query_texts=[query], n_results=top_k)

    evidence = []
    for i in range(len(results["documents"][0])):
        evidence.append({
            "text": results["documents"][0][i],
            "source": results["metadatas"][0][i]["source"],
            "distance": round(results["distances"][0][i], 4) if results.get("distances") else None,
        })

    return evidence

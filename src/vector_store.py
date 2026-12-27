"""Exact vessel lookup, semantic search and a local TF-IDF fallback."""
from itertools import zip_longest
import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.document_loader import DocumentChunk

# A Chinese word adjacent to a number is not a regex word boundary.
# Bare four-digit years are dates unless known or explicitly labelled as a vessel.
_NUMBER = re.compile(r"(?<![\d.])(\d{1,9})(?!\d|\.\d)")
_LABEL = re.compile(r"(?:船(?:只|号)?|vessel|ship|mmsi|\bid)\s*[:：#]?\s*$", re.I)


def vessel_mentions(text: str, known=()):
    """Yield offsets and IDs so paired questions retain their original order."""
    known = set(known)
    for match in _NUMBER.finditer(text or ""):
        number = match.group()
        vid = int(number)
        labelled = _LABEL.search(text[:match.start()])
        if not labelled and vid not in known and len(number) < 5:
            continue
        if not labelled and re.match(r"年|月|日|个|条|点|海里|小时|节", text[match.end():]):
            continue
        yield match.start(), vid


def requested_vessels(text: str, known=()) -> list[int]:
    return list(dict.fromkeys(vid for _, vid in vessel_mentions(text, known)))


class SimpleVectorStore:
    def __init__(self, model_name: str, *, model=None, lexical: bool = False):
        self.model_name = model_name
        self.chunks: list[DocumentChunk] = []
        self.searchable: list[DocumentChunk] = []
        self.embeddings = None
        self.by_id: dict[int, list[DocumentChunk]] = {}
        self.model = model
        self.lexical = lexical
        if not lexical and model is None:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(model_name, device="cpu")

    def _encode(self, texts):
        return self.model.encode(
            texts, convert_to_numpy=True, normalize_embeddings=True,
            show_progress_bar=False,
        )

    def build(self, chunks: list[DocumentChunk]) -> None:
        by_id = {}
        unique = {}
        for chunk in chunks:
            key = (chunk.doc_name, chunk.chunk_id)
            if key in unique or not chunk.text.strip():
                continue
            unique[key] = chunk
            match = re.fullmatch(r"ais_knowledge/vessel_(\d+)\.txt", chunk.doc_name)
            if match:
                by_id.setdefault(int(match[1]), []).append(chunk)
        # Vessel summaries are selected by ID only. They must not affect text
        # scores or incur a model pass when a CSV changes.
        searchable = [chunk for chunk in unique.values()
                      if not chunk.doc_name.startswith("ais_knowledge/vessel_")]
        texts = [chunk.text for chunk in searchable]
        embeddings = None
        if texts:
            if self.lexical:
                self.vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(1, 3), sublinear_tf=True)
                embeddings = self.vectorizer.fit_transform(texts)
            else:
                embeddings = self._encode(texts)
        self.chunks, self.by_id = list(unique.values()), by_id
        self.searchable, self.embeddings = searchable, embeddings

    def retrieve(self, query: str, top_k: int = 4) -> list[tuple[float, DocumentChunk]]:
        if not query or not query.strip() or top_k <= 0:
            return []
        ids = requested_vessels(query, self.by_id)
        if ids:
            # Round-robin keeps a long first summary from hiding the second vessel.
            groups = [self.by_id.get(vid, []) for vid in ids]
            if not all(groups) or len(groups) > top_k:
                return []
            hits = []
            for row in zip_longest(*groups):
                for chunk in row:
                    if chunk is not None:
                        hits.append((1.0, chunk))
                        if len(hits) == top_k:
                            return hits
            return hits

        if self.embeddings is None:
            return []
        vector = self.vectorizer.transform([query]) if self.lexical else self._encode([query])
        scores = cosine_similarity(vector, self.embeddings)[0]
        return [
            (float(scores[i]), self.searchable[i])
            for i in np.argsort(-scores, kind="stable")
            if scores[i] > 0
        ][:top_k]

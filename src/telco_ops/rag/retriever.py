from dataclasses import dataclass
from typing import Literal

from qdrant_client import QdrantClient, models

from telco_ops.rag.chunker import PolicyChunk
from telco_ops.rag.embeddings import BM25SparseEncoder, DenseEmbedder, LocalDenseEmbedder

SearchMode = Literal["dense", "sparse", "hybrid"]

REFUSAL_MESSAGE = (
    "I cannot answer this request because no matching Telco policy was found "
    "in the approved knowledge base. Please escalate to a human specialist."
)


@dataclass(frozen=True)
class RetrievedPolicy:
    chunk_id: str
    policy_id: str
    title: str
    source: str
    content: str
    score: float


@dataclass(frozen=True)
class PolicyAnswer:
    query: str
    refused: bool
    answer: str
    citations: list[str]
    results: list[RetrievedPolicy]


class HybridPolicyRetriever:
    """Qdrant-backed Hybrid RAG engine combining Dense vectors and BM25 with RRF fusion."""

    def __init__(
        self,
        collection_name: str = "telco_policies",
        qdrant_url: str | None = None,
        qdrant_api_key: str | None = None,
        dense_embedder: DenseEmbedder | None = None,
        sparse_encoder: BM25SparseEncoder | None = None,
        min_dense_score: float = 0.25,
        min_sparse_score: float = 1.0,
    ) -> None:
        self.collection_name = collection_name
        self.dense_embedder: DenseEmbedder = dense_embedder or LocalDenseEmbedder()
        self.sparse_encoder = sparse_encoder or BM25SparseEncoder()
        self.min_dense_score = min_dense_score
        self.min_sparse_score = min_sparse_score

        if qdrant_url:
            self._client = QdrantClient(url=qdrant_url, api_key=qdrant_api_key or None)
        else:
            self._client = QdrantClient(location=":memory:")

    def index_chunks(self, chunks: list[PolicyChunk], recreate: bool = True) -> int:
        """Create the Qdrant collection and index policy chunks with dense + BM25 vectors."""
        if not chunks:
            return 0

        if recreate and self._client.collection_exists(self.collection_name):
            self._client.delete_collection(self.collection_name)

        if not self._client.collection_exists(self.collection_name):
            self._client.create_collection(
                collection_name=self.collection_name,
                vectors_config={
                    "dense": models.VectorParams(
                        size=self.dense_embedder.vector_size,
                        distance=models.Distance.COSINE,
                    )
                },
                sparse_vectors_config={
                    "bm25": models.SparseVectorParams(
                        modifier=models.Modifier.IDF,
                    )
                },
            )

        texts = [chunk.searchable_text for chunk in chunks]
        dense_vectors = self.dense_embedder.embed(texts)

        points: list[models.PointStruct] = []
        for idx, (chunk, dense_vec) in enumerate(zip(chunks, dense_vectors, strict=True), start=1):
            sparse_vec = self.sparse_encoder.encode(chunk.searchable_text)
            points.append(
                models.PointStruct(
                    id=idx,
                    vector={
                        "dense": dense_vec,
                        "bm25": sparse_vec,
                    },
                    payload={
                        "chunk_id": chunk.chunk_id,
                        "policy_id": chunk.policy_id,
                        "title": chunk.title,
                        "source": chunk.source,
                        "content": chunk.content,
                    },
                )
            )

        self._client.upsert(collection_name=self.collection_name, points=points)
        return len(points)

    def search(
        self,
        query: str,
        top_k: int = 5,
        mode: SearchMode = "hybrid",
        apply_threshold: bool = True,
    ) -> list[RetrievedPolicy]:
        """Search indexed policies using dense, sparse BM25, or hybrid RRF fusion."""
        dense_vec = self.dense_embedder.embed([query])[0]
        sparse_vec = self.sparse_encoder.encode(query)

        dense_threshold = self.min_dense_score if apply_threshold else None
        sparse_threshold = self.min_sparse_score if apply_threshold else None

        if mode == "dense":
            response = self._client.query_points(
                collection_name=self.collection_name,
                query=dense_vec,
                using="dense",
                limit=top_k,
                score_threshold=dense_threshold,
                with_payload=True,
            )
        elif mode == "sparse":
            response = self._client.query_points(
                collection_name=self.collection_name,
                query=sparse_vec,
                using="bm25",
                limit=top_k,
                score_threshold=sparse_threshold,
                with_payload=True,
            )
        else:
            prefetch_limit = max(top_k * 2, 10)
            response = self._client.query_points(
                collection_name=self.collection_name,
                prefetch=[
                    models.Prefetch(
                        query=dense_vec,
                        using="dense",
                        limit=prefetch_limit,
                        score_threshold=dense_threshold,
                    ),
                    models.Prefetch(
                        query=sparse_vec,
                        using="bm25",
                        limit=prefetch_limit,
                        score_threshold=sparse_threshold,
                    ),
                ],
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                limit=top_k,
                with_payload=True,
            )

        results: list[RetrievedPolicy] = []
        for point in response.points:
            if not point.payload:
                continue
            results.append(
                RetrievedPolicy(
                    chunk_id=str(point.payload.get("chunk_id", "")),
                    policy_id=str(point.payload.get("policy_id", "")),
                    title=str(point.payload.get("title", "")),
                    source=str(point.payload.get("source", "")),
                    content=str(point.payload.get("content", "")),
                    score=float(point.score),
                )
            )
        return results

    def answer_with_citations(self, query: str, top_k: int = 3) -> PolicyAnswer:
        """Retrieve relevant policies with citations or refuse when out of domain."""
        results = self.search(query=query, top_k=top_k, mode="hybrid", apply_threshold=True)
        if not results:
            return PolicyAnswer(
                query=query,
                refused=True,
                answer=REFUSAL_MESSAGE,
                citations=[],
                results=[],
            )

        citations = [item.policy_id for item in results]
        top_hit = results[0]
        answer = f"[{top_hit.policy_id}] {top_hit.title}: {top_hit.content}"
        return PolicyAnswer(
            query=query,
            refused=False,
            answer=answer,
            citations=citations,
            results=results,
        )

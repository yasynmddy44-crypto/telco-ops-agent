# Hybrid RAG Retrieval Benchmark (Qdrant Dense vs BM25 vs RRF Hybrid)

| Search Mode | Recall@1 | Recall@3 | MRR | Out-of-Domain Refusal |
| --- | ---: | ---: | ---: | ---: |
| `dense` | 50.0% | 50.0% | 0.500 | 100.0% |
| `sparse` | 95.0% | 100.0% | 0.975 | 100.0% |
| `hybrid` | 100.0% | 100.0% | 1.000 | 100.0% |

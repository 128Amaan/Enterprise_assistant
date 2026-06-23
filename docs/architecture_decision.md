This is a documentation of all the architechtural decisions taken during the building phase of this project.

## Decision: Adopt Gemini Embedding API for vector embeddings
**Status:** Accepted

**Context:** Zero-budget constraint rules out paid embedding APIs. Need a free-tier embedding model with quality high enough to be portfolio-credible, and dimension flexibility to fit Pinecone free-tier storage limits.

**Decision (What):** `gemini-embedding-001` via Google AI Studio (free tier), output truncated to 768 dimensions via Matryoshka Representation Learning, with asymmetric task types (`RETRIEVAL_DOCUMENT` for indexing, `RETRIEVAL_QUERY` for search).

**Implementation (How):**
```python
result = client.models.embed_content(
    model="gemini-embedding-001",
    contents=text,
    config={"output_dimensionality": 768, "task_type": "RETRIEVAL_DOCUMENT"}
)
# Manual L2 normalization required — output_dim != 3072 default
vec = normalize(result.embeddings[0].values)
```

**Consequences (Why):**
- Reuses existing Google AI Studio key — no new provider/credential to manage
- Free tier offers 10M TPM, generous enough that RPM/RPD (not TPM) will be the binding constraint
- 768-dim cuts Pinecone storage ~4x vs the 3072 default with ~0.26% MTEB score loss — acceptable for this scale (10–50 users)
- Risk: per-project (not per-key) rate limits — requires retry/backoff in the ingestion pipeline
- Rejected alternative: `gemini-embedding-2` (auto-normalizes, multimodal) — overkill for text-only FAQs, and its embedding space is incompatible with `gemini-embedding-001`, so picking it now avoids a future re-embedding migration if multimodal is never needed
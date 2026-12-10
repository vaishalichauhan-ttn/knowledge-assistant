# Retrieval evaluation (Spec 03)

This file is updated by the retrieval-only evaluation runner when you run a **live-model** assessment
(`uv run python -m knowledge_assistant.evaluation --full`). Metrics here measure whether expected
evidence sections appear in the top five candidates after RRF and after reranking. They do **not**
measure answer accuracy.

## Fixture-model measurements (deterministic embedder + fake reranker)

Automated tests in `tests/integration/test_retrieval_spec.py` exercise retrieval behavior against
PostgreSQL with a deterministic embedder. See the pytest summary for pass/fail/skip counts.

## Live-model measurements

After ingesting `sample_docs/` with Ollama (`nomic-embed-text`) and installing the pinned cross-encoder
dependency, run:

```bash
docker compose up -d db
uv run python -m knowledge_assistant.ingestion.pipeline --corpus sample_docs
uv run python -m knowledge_assistant.evaluation --full
```

The command rewrites this file with per-question RRF and reranked top-five section IDs, Hit@5, and
complete evidence coverage for multi-section questions.
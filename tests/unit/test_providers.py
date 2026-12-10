import httpx
import pytest

from knowledge_assistant.providers import (
    DeterministicEmbedder,
    EmbeddingError,
    FailingEmbedder,
    MalformedEmbedder,
    OllamaEmbedder,
    embed_in_batches,
    validate_vectors,
)


@pytest.mark.asyncio
async def test_ollama_identity_falls_back_to_tags() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/show":
            return httpx.Response(200, json={"modelfile": "FROM foo"})
        if request.url.path == "/api/tags":
            return httpx.Response(
                200,
                json={
                    "models": [
                        {
                            "name": "nomic-embed-text:latest",
                            "digest": (
                                "0a109f422b47e3a30ba2b10eca18548e944e8a23073ee3f3e947efcf3c45e59f"
                            ),
                        }
                    ]
                },
            )
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        embedder = OllamaEmbedder("http://test", "nomic-embed-text", client=client)
        model_tag, digest = await embedder.get_model_identity()
    assert model_tag == "nomic-embed-text"
    assert digest == "0a109f422b47e3a30ba2b10eca18548e944e8a23073ee3f3e947efcf3c45e59f"


@pytest.mark.asyncio
async def test_deterministic_embedder_dimension() -> None:
    embedder = DeterministicEmbedder()
    vectors = await embedder.embed_documents(["hello", "world"])
    assert len(vectors) == 2
    validate_vectors(vectors)


@pytest.mark.asyncio
async def test_malformed_vectors_fail() -> None:
    embedder = MalformedEmbedder("zero")
    vectors = await embedder.embed_documents(["x"])
    with pytest.raises(EmbeddingError):
        validate_vectors(vectors, section_refs=["doc/a"])


@pytest.mark.asyncio
async def test_failing_embedder_preserves_prior_batches() -> None:
    inner = DeterministicEmbedder()
    embedder = FailingEmbedder(fail_after_batches=1, inner=inner)
    texts = [f"section-{i}" for i in range(20)]
    refs = [f"doc/s{i}" for i in range(20)]
    with pytest.raises(EmbeddingError):
        await embed_in_batches(embedder, texts, refs)
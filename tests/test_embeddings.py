from types import SimpleNamespace

from app import embeddings


class FakeModels:
    def __init__(self):
        self.calls = []

    def embed_content(self, model, contents, config):
        self.calls.append((model, list(contents), config))
        return SimpleNamespace(
            embeddings=[SimpleNamespace(values=[float(len(t))] * 3) for t in contents]
        )


def make_client():
    return SimpleNamespace(models=FakeModels())


def test_embed_documents_returns_one_vector_per_text():
    client = make_client()
    vectors = embeddings.embed_documents(["abc", "de"], client=client)
    assert vectors == [[3.0, 3.0, 3.0], [2.0, 2.0, 2.0]]


def test_documents_and_queries_use_different_task_types():
    client = make_client()
    embeddings.embed_documents(["a"], client=client)
    embeddings.embed_query("a", client=client)
    doc_cfg = client.models.calls[0][2]
    query_cfg = client.models.calls[1][2]
    assert doc_cfg.task_type == "RETRIEVAL_DOCUMENT"
    assert query_cfg.task_type == "RETRIEVAL_QUERY"
    assert doc_cfg.output_dimensionality == embeddings.EMBEDDING_DIMENSIONS


def test_large_inputs_are_batched():
    client = make_client()
    texts = ["t"] * (embeddings.BATCH_SIZE * 2 + 5)
    vectors = embeddings.embed_documents(texts, client=client)
    assert len(vectors) == len(texts)
    assert len(client.models.calls) == 3

import numpy as np
import pytest

from top2vec import Top2Vec


def test_index_round_trip(tmp_path):
    """Exercise all three native indexes without training an embedding model."""
    pytest.importorskip("hnswlib")
    model = Top2Vec.__new__(Top2Vec)
    model.contextual_top2vec = False
    model.embedding_model = "doc2vec"
    model.document_vectors = np.eye(4, dtype=np.float32)
    model.document_ids = np.arange(4)
    model.word_vectors = model.document_vectors[:3]
    model.topic_vectors = model.document_vectors[:2]
    model.index_document_vectors(M=4)
    model.index_word_vectors(M=4)
    model.index_topic_vectors(M=4)

    path = str(tmp_path / "model")
    model.save(path)
    restored = Top2Vec.load(path)

    for kind in ("document", "word", "topic"):
        vectors = getattr(model, kind + "_vectors")
        for instance in (model, restored):
            index = getattr(instance, kind + "_index")
            labels, distances = index.knn_query(vectors, k=1)
            np.testing.assert_array_equal(labels[:, 0], np.arange(len(vectors)))
            np.testing.assert_allclose(distances[:, 0], 0)

"""Offline tests for ingestion: no OpenAI API calls, no Qdrant required.

build_index() is intentionally not tested here — it requires OPENAI_API_KEY
and a running Qdrant instance, neither of which are available in this phase.
"""

from pathlib import Path

import pytest
from llama_index.core.schema import MetadataMode

from src.config import SAMPLE_DIR
from src.ingest import chunk_documents, load_documents


def test_load_documents_finds_all_sample_files():
    docs = load_documents(SAMPLE_DIR)
    assert len(docs) == 8


def test_load_documents_sets_source_metadata():
    docs = load_documents(SAMPLE_DIR)
    sources = {doc.metadata["source"] for doc in docs}
    assert sources == {f"case_{i}.txt" for i in range(1, 9)}


def test_load_documents_sets_case_id_metadata():
    docs = load_documents(SAMPLE_DIR)
    assert all(doc.metadata["case_id"] == "default" for doc in docs)

    custom = load_documents(SAMPLE_DIR, case_id="case_42")
    assert all(doc.metadata["case_id"] == "case_42" for doc in custom)


def test_load_documents_is_directory_driven(tmp_path: Path):
    (tmp_path / "a.txt").write_text("first document content.")
    (tmp_path / "b.txt").write_text("second document content.")

    docs = load_documents(tmp_path)

    assert len(docs) == 2
    assert {doc.metadata["source"] for doc in docs} == {"a.txt", "b.txt"}


def test_chunk_documents_produces_nodes():
    docs = load_documents(SAMPLE_DIR)
    nodes = chunk_documents(docs)

    assert len(nodes) > 0
    # Sample files are short (~150 words) so each document should currently
    # yield exactly one chunk at the default chunk_size.
    assert len(nodes) == len(docs)


def test_chunk_documents_propagates_source_metadata():
    docs = load_documents(SAMPLE_DIR)
    nodes = chunk_documents(docs)

    assert all("source" in node.metadata for node in nodes)
    assert all("case_id" in node.metadata for node in nodes)
    node_sources = {node.metadata["source"] for node in nodes}
    doc_sources = {doc.metadata["source"] for doc in docs}
    assert node_sources == doc_sources


def test_chunk_documents_respects_chunk_size(tmp_path: Path):
    long_text = "word " * 2000  # long enough to force a real split
    (tmp_path / "long.txt").write_text(long_text)

    docs = load_documents(tmp_path)
    nodes = chunk_documents(docs, chunk_size=64, chunk_overlap=8)

    assert len(nodes) > 1
    assert all(node.metadata["source"] == "long.txt" for node in nodes)


def test_config_imports_without_api_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    import importlib

    from src import config

    importlib.reload(config)

    assert config.EMBED_MODEL == "text-embedding-3-small"
    assert config.QDRANT_COLLECTION == "case_files"


@pytest.mark.parametrize(
    "value, label",
    [
        (None, "unset"),
        ("", "present but blank"),
        ("   ", "whitespace only"),
    ],
)
def test_get_openai_api_key_raises_clear_error_when_missing(monkeypatch, value, label):
    """A missing/blank key must fail here, loudly, not later as an opaque 401.

    Deliberately does NOT reload src.config: reloading re-runs load_dotenv(),
    which repopulates the key from the developer's real .env and makes this
    test silently unable to fail. get_openai_api_key() reads the environment at
    call time, so patching the env is sufficient and honest.
    """
    from src import config

    if value is None:
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    else:
        monkeypatch.setenv("OPENAI_API_KEY", value)

    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        config.get_openai_api_key()


def test_chunk_nodes_exclude_filesystem_metadata_from_embed_text():
    # Assert on chunk-level nodes (post-SentenceSplitter), not just Documents,
    # since that's the actual text that gets sent to the embedding API.
    docs = load_documents(SAMPLE_DIR)
    nodes = chunk_documents(docs)

    for node in nodes:
        embed_text = node.get_content(metadata_mode=MetadataMode.EMBED)
        assert "file_path" not in embed_text
        assert str(SAMPLE_DIR) not in embed_text
        assert "/Users/" not in embed_text  # no absolute path leakage
        # the document body must still be present
        body = node.text
        assert body[:50] in embed_text


def test_chunk_nodes_exclude_filesystem_metadata_from_llm_text_but_keep_source():
    docs = load_documents(SAMPLE_DIR)
    nodes = chunk_documents(docs)

    for node in nodes:
        llm_text = node.get_content(metadata_mode=MetadataMode.LLM)
        assert "file_path" not in llm_text
        assert str(SAMPLE_DIR) not in llm_text
        # source is the citation key -- the LLM needs it to cite evidence.
        assert "source" in llm_text
        assert node.metadata["source"] in llm_text


def test_chunk_nodes_metadata_dict_still_has_excluded_keys():
    # Excluded from the embed/LLM text views, but NOT deleted -- still needed
    # on the node itself for filtering and citation lookup.
    docs = load_documents(SAMPLE_DIR)
    nodes = chunk_documents(docs)

    filesystem_keys = {
        "file_path",
        "file_size",
        "file_type",
        "creation_date",
        "last_modified_date",
        "file_name",
    }
    for node in nodes:
        assert filesystem_keys.issubset(node.metadata.keys())
        assert "source" in node.metadata
        assert "case_id" in node.metadata

"""Ingestion pipeline: load case files, chunk them, embed, and persist to Qdrant.

Directory-driven end to end so it generalizes from 8 sample files to the
10K-100K document target without code changes (see docs/architecture.md).
"""

import argparse
import logging
from pathlib import Path

from llama_index.core import SimpleDirectoryReader, StorageContext, VectorStoreIndex
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import Document, TextNode
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.vector_stores.qdrant import QdrantVectorStore
from qdrant_client import QdrantClient

from src.config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    EMBED_MODEL,
    QDRANT_COLLECTION,
    QDRANT_URL,
    SAMPLE_DIR,
    get_openai_api_key,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)


def load_documents(sample_dir: Path, case_id: str = "default") -> list[Document]:
    """Load every file in sample_dir via SimpleDirectoryReader.

    Directory-driven (globs sample_dir) rather than a hardcoded file list, so
    it works unchanged on a differently-sized corpus. `case_id` is stamped
    onto every document now so later phases can scope retrieval/memory to a
    specific case without re-ingesting.
    """
    reader = SimpleDirectoryReader(input_dir=str(sample_dir))
    docs = reader.load_data()
    for doc in docs:
        # SimpleDirectoryReader already sets file_name/file_path metadata;
        # `source` is our own stable, short citation key.
        source = (
            doc.metadata.get("file_name")
            or Path(doc.metadata.get("file_path", "")).name
        )
        doc.metadata["source"] = source
        doc.metadata["case_id"] = case_id

        # SimpleDirectoryReader stamps filesystem metadata (file_path, file_size,
        # file_type, creation_date, last_modified_date, file_name) onto every
        # Document. LlamaIndex renders node.metadata into the text used for BOTH
        # embedding and LLM context unless explicitly excluded, so left alone this
        # metadata gets embedded into every vector and shown to the LLM. That's
        # actively harmful here: the corpus is already pathologically similar
        # (shared vocabulary across real evidence and distractors), and
        # prepending machine-local absolute paths is identical
        # noise across every document -- it pushes embeddings closer together
        # instead of separating them, and it isn't portable (same corpus at a
        # different path embeds differently). It also leaks local directory
        # structure into LLM-generated reports.
        #
        # Decide per key what belongs in the embed/LLM text views (metadata
        # stays on the node either way, for filtering/citation lookup):
        #   - source: KEEP in both. Short, stable citation key ("case_1.txt")
        #     the LLM needs to cite evidence, and it varies per-doc so it does
        #     no embedding harm.
        #   - case_id: EXCLUDE from embed (constant across the whole corpus in
        #     a single ingestion run, so it adds no discriminating signal to
        #     the embedding -- pure noise, same problem as file_path just
        #     smaller). Keep available to the LLM in case a multi-case context
        #     ever needs it for citation disambiguation; it's cheap since it's
        #     short and not filesystem-derived.
        #   - file_path, file_size, file_type, creation_date, last_modified_date,
        #     file_name: EXCLUDE from both. All filesystem-derived, all noise
        #     for embedding/LLM reasoning, all non-portable. file_name is also
        #     redundant with `source`, which already carries the same value.
        filesystem_keys = [
            "file_path",
            "file_size",
            "file_type",
            "creation_date",
            "last_modified_date",
            "file_name",
        ]
        doc.excluded_embed_metadata_keys = list(
            dict.fromkeys([*filesystem_keys, "case_id"])
        )
        doc.excluded_llm_metadata_keys = list(filesystem_keys)
    logger.info("loaded %d documents from %s", len(docs), sample_dir)
    return docs


def chunk_documents(
    docs: list[Document],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[TextNode]:
    """Split documents into chunks, propagating `source`/`case_id` metadata to each.

    Real chunker (SentenceSplitter), not a stub — required at 10K-100K doc
    scale even though the ~150-word sample files won't actually split.
    """
    splitter = SentenceSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    nodes = splitter.get_nodes_from_documents(docs)
    logger.info("chunked %d documents into %d nodes", len(docs), len(nodes))
    return nodes


def build_index(nodes: list[TextNode], *, force: bool = False) -> VectorStoreIndex:
    """Embed nodes and persist into Qdrant, skipping re-embedding unless forced.

    Re-embedding on every run is what breaks at 10K-100K docs (cost + time),
    so we check collection existence/size first and only pay for embeddings
    when the collection is missing, empty, or --force is passed.
    """
    client = QdrantClient(url=QDRANT_URL)

    collection_exists = client.collection_exists(QDRANT_COLLECTION)
    existing_count = 0
    if collection_exists:
        existing_count = client.count(QDRANT_COLLECTION, exact=True).count

    vector_store = QdrantVectorStore(client=client, collection_name=QDRANT_COLLECTION)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    # embed_batch_size batches many chunks into one OpenAI call instead of
    # one call per chunk -- required for latency/cost at 10K-100K docs.
    # A key is required even on the "skip re-embedding" branch below, because
    # VectorStoreIndex.from_vector_store still needs embed_model for query-time
    # embedding of future searches.
    embed_model = OpenAIEmbedding(
        model=EMBED_MODEL,
        api_key=get_openai_api_key(),
        embed_batch_size=100,
    )

    if collection_exists and existing_count > 0 and not force:
        logger.info(
            "collection %r already has %d points; skipping re-embedding "
            "(pass --force to re-embed)",
            QDRANT_COLLECTION,
            existing_count,
        )
        return VectorStoreIndex.from_vector_store(
            vector_store=vector_store, embed_model=embed_model
        )

    if force and collection_exists:
        logger.info(
            "--force set: deleting existing collection %r before re-embedding",
            QDRANT_COLLECTION,
        )
        client.delete_collection(QDRANT_COLLECTION)
        vector_store = QdrantVectorStore(
            client=client, collection_name=QDRANT_COLLECTION
        )
        storage_context = StorageContext.from_defaults(vector_store=vector_store)

    logger.info("embedding %d nodes into collection %r", len(nodes), QDRANT_COLLECTION)
    index = VectorStoreIndex(
        nodes=nodes,
        storage_context=storage_context,
        embed_model=embed_model,
    )
    return index


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest case files into Qdrant.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-embed and overwrite the collection even if it already has data.",
    )
    args = parser.parse_args()

    docs = load_documents(SAMPLE_DIR)
    nodes = chunk_documents(docs)
    build_index(nodes, force=args.force)


if __name__ == "__main__":
    main()

"""Load the policy documents, split them into chunks and index them in Chroma.

Chunking strategy (why chunks look the way they do):
1. Split by markdown headers first (``#`` title, ``##`` section). Policies are
   written by section, so a section is a natural unit of meaning ("Número máximo
   de reintentos") and becomes the citation: document + section.
2. Only if a section is long, split it further by characters with some overlap,
   so no chunk is too big for a precise embedding.
3. Prefix every chunk with "<title> > <section>". A chunk that just says "como
   máximo 2" is ambiguous on its own; with its heading it is self-explanatory,
   which improves both retrieval and the LLM's answer (contextual chunk headers).

Indexing is a full rebuild (delete + add) with deterministic chunk IDs: the
result depends only on the documents and the embedding model.
"""

from pathlib import Path

import chromadb
from chromadb.config import Settings as ChromaSettings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

CHUNK_SIZE = 800
CHUNK_OVERLAP = 100
DOCUMENT_INFO_SECTION = "Datos del documento"  # text before the first "##" heading

_header_splitter = MarkdownHeaderTextSplitter(
    headers_to_split_on=[("#", "title"), ("##", "section")], strip_headers=True
)
_size_splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)


def collection_name(signature: str) -> str:
    """One collection per embedding model, e.g. 'policies-demo'."""
    return f"policies-{signature}"


def chroma_client(chroma_dir: Path) -> chromadb.ClientAPI:
    """Local, on-disk Chroma. Telemetry off: nothing leaves the machine."""
    chroma_dir.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(
        path=str(chroma_dir), settings=ChromaSettings(anonymized_telemetry=False)
    )


def load_policy_documents(policies_dir: Path) -> list[Document]:
    """One ``Document`` per markdown file, with its file name as ``source``."""
    paths = sorted(policies_dir.glob("*.md"))
    if not paths:
        raise FileNotFoundError(f"No policy documents (*.md) found in {policies_dir}")
    return [
        Document(page_content=path.read_text(encoding="utf-8"), metadata={"source": path.name})
        for path in paths
    ]


def split_policies(documents: list[Document]) -> list[Document]:
    """Split by header, then by size; every chunk gets source/title/section and an ID."""
    chunks: list[Document] = []
    for document in documents:
        source = document.metadata["source"]
        for number, (section_doc, piece) in enumerate(_pieces(document)):
            title = section_doc.metadata.get("title", source)
            section = section_doc.metadata.get("section", DOCUMENT_INFO_SECTION)
            chunks.append(
                Document(
                    id=f"{source}::{number:02d}",
                    page_content=f"{title} > {section}\n{piece}",
                    metadata={"source": source, "title": title, "section": section},
                )
            )
    return chunks


def _pieces(document: Document) -> list[tuple[Document, str]]:
    return [
        (section_doc, piece)
        for section_doc in _header_splitter.split_text(document.page_content)
        for piece in _size_splitter.split_text(section_doc.page_content)
    ]


def policy_index_exists(chroma_dir: Path, signature: str) -> bool:
    """Whether the collection for this embedding model has been built."""
    if not chroma_dir.exists():
        return False
    return collection_name(signature) in {
        c.name for c in chroma_client(chroma_dir).list_collections()
    }


def build_policy_index(
    policies_dir: Path, chroma_dir: Path, embeddings: Embeddings, signature: str
) -> int:
    """(Re)build the policy collection; return the number of chunks indexed."""
    chunks = split_policies(load_policy_documents(policies_dir))
    client = chroma_client(chroma_dir)
    name = collection_name(signature)
    if name in {c.name for c in client.list_collections()}:
        client.delete_collection(name)
    store = Chroma(
        client=client,
        collection_name=name,
        embedding_function=embeddings,
        # cosine distance: relevance = 1 - distance, in [0, 1] for these embeddings
        collection_metadata={"hnsw:space": "cosine"},
    )
    store.add_documents(chunks, ids=[c.id for c in chunks if c.id])
    return len(chunks)

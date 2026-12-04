# ADR 0004: Chroma as the local vector store, one collection per embedding model

- **Status:** Accepted
- **Date:** 2026-12-04

## Context

The policy agent answers from 6 fictional policy documents (about 40 chunks). It needs
a vector store that runs locally, persists between runs, keeps metadata for citations
(document and section), and works on Windows, in CI and in Docker without a server.

Options considered: **Chroma** (embedded database, `langchain-chroma`), **FAISS**
(in-memory index library, `faiss-cpu`), a managed service (Pinecone, Weaviate Cloud),
or **pgvector** inside PostgreSQL.

## Decision

Use Chroma in embedded mode (`PersistentClient` on `data/chroma/`), with:

- **cosine distance** (`hnsw:space = cosine`), so relevance = 1 - distance;
- **one collection per embedding model** (`policies-demo`,
  `policies-google_genai-gemini-embedding-001`, ...), because vectors from different
  models live in different spaces and must never be mixed or compared;
- **full rebuilds** with deterministic chunk IDs (`<file>::<n>`), so the index depends
  only on the documents and the model;
- **telemetry disabled** (`anonymized_telemetry=False`).

Chunks are split by markdown section first (the section is the citation unit), then by
size (800 characters, 100 overlap), and each chunk is prefixed with
`<title> > <section>` so it is self-explanatory on its own.

## Consequences

**Benefits**

- No server to run: `pip install` and a folder on disk. The same code runs in tests,
  CI and Docker.
- Metadata is stored with the vectors, so citations need no second lookup.
- The LangChain `VectorStore` interface keeps the rest of the code store-agnostic.

**Costs**

- Chroma pulls in a large dependency tree (it is the heaviest package in the project).
- An embedded store is single-node: fine for a handful of documents, not for millions
  of chunks or many concurrent writers.
- FAISS would be lighter for a static index, but it stores metadata separately and
  persistence is manual (`save_local`/`load_local`).

## Demo embeddings and their limits

In demo mode the vectors come from `DemoEmbeddings` (word hashing; see ADR 0003). They
retrieve the right document when the question shares words with it, and return nothing
for unrelated text. They do not understand meaning: measured on 2026-12-04,
"¿Puedo pedirle al socio su contraseña?" does not rank the data-protection policy first,
because "contraseña" and "contrato" share the stem `contr`. A real embedding model is
needed for semantic matching; its retrieval quality is measured by the eval suite.

## When to change

Move to pgvector or a managed vector database when the corpus grows to thousands of
documents, when several services must share one index, or when hybrid search
(keyword + vector) and access control per document are required.

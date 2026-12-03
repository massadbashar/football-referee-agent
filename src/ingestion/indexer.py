from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import chromadb

from src.config import Settings
from src.ingestion.chunker import CHUNKING_VERSION, build_chunks
from src.ingestion.pdf_loader import file_sha256, load_pdf
from src.rag.embeddings import LocalEmbeddingService


class KnowledgeBaseIndexer:
    def __init__(self, settings: Settings, embedder: LocalEmbeddingService | None = None) -> None:
        self.settings = settings
        self._embedder = embedder

    @property
    def embedder(self) -> LocalEmbeddingService:
        if self._embedder is None:
            self._embedder = LocalEmbeddingService(self.settings.embedding_model)
        return self._embedder

    def sync(self, rebuild: bool = False) -> dict:
        pdfs = {str(pdf.resolve()): pdf for pdf in sorted(self.settings.regulations_dir.glob("*.pdf"))}
        if not pdfs:
            raise FileNotFoundError(f"No PDF files found in {self.settings.regulations_dir}")

        self.settings.vector_store_dir.mkdir(parents=True, exist_ok=True)
        manifest = self._load_manifest()
        client = chromadb.PersistentClient(path=str(self.settings.vector_store_dir))
        if rebuild:
            try:
                client.delete_collection(self.settings.collection_name)
            except Exception:
                pass
            manifest = self._empty_manifest()
        collection = client.get_or_create_collection(
            self.settings.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

        added_documents = 0
        skipped_documents = 0
        total_new_chunks = 0
        records = manifest.setdefault("documents", {})
        obsolete_ids: set[str] = set()

        for resolved, pdf in pdfs.items():
            current_hash = file_sha256(pdf)
            previous = records.get(resolved)
            if (
                previous
                and previous.get("sha256") == current_hash
                and previous.get("chunking_version") == CHUNKING_VERSION
            ):
                skipped_documents += 1
                continue

            chunks = build_chunks(load_pdf(pdf), self.embedder.tokenizer, self.embedder.max_sequence_length)
            chunk_ids = [chunk.id for chunk in chunks]
            for start in range(0, len(chunks), 96):
                batch = chunks[start : start + 96]
                collection.upsert(
                    ids=[chunk.id for chunk in batch],
                    documents=[chunk.text for chunk in batch],
                    metadatas=[chunk.chroma_metadata() for chunk in batch],
                    embeddings=self.embedder.embed_documents([chunk.text for chunk in batch]),
                )

            if previous:
                obsolete_ids.update(previous.get("chunk_ids", []))

            records[resolved] = {
                "source_name": pdf.name,
                "sha256": current_hash,
                "chunk_ids": chunk_ids,
                "chunking_version": CHUNKING_VERSION,
                "chunk_count": len(chunks),
                "edition": "2026/27",
                "effective_date": "2026-07-01",
                "indexed_at": datetime.now(timezone.utc).isoformat(),
                "status": "active",
            }
            added_documents += 1
            total_new_chunks += len(chunks)

        for removed_path in records.keys() - pdfs.keys():
            obsolete_ids.update(records.pop(removed_path).get("chunk_ids", []))
        active_ids = {chunk_id for record in records.values() for chunk_id in record.get("chunk_ids", [])}
        if stale_ids := obsolete_ids - active_ids:
            collection.delete(ids=sorted(stale_ids))

        manifest["collection_name"] = self.settings.collection_name
        manifest["embedding_model"] = self.settings.embedding_model
        manifest["updated_at"] = datetime.now(timezone.utc).isoformat()
        manifest["total_chunks"] = collection.count()
        self._save_manifest(manifest)
        return {
            "added_or_updated_documents": added_documents,
            "skipped_documents": skipped_documents,
            "new_chunks": total_new_chunks,
            "total_chunks": collection.count(),
        }

    def status(self) -> dict:
        manifest = self._load_manifest()
        documents = []
        for record in manifest.get("documents", {}).values():
            documents.append({key: value for key, value in record.items() if key != "chunk_ids"})
        return {
            "ready": self.settings.knowledge_base_ready,
            "collection_name": manifest.get("collection_name", self.settings.collection_name),
            "embedding_model": manifest.get("embedding_model", self.settings.embedding_model),
            "updated_at": manifest.get("updated_at"),
            "total_chunks": manifest.get("total_chunks", 0),
            "documents": documents,
        }

    def _load_manifest(self) -> dict:
        if not self.settings.manifest_path.exists():
            return self._empty_manifest()
        return json.loads(self.settings.manifest_path.read_text(encoding="utf-8"))

    @staticmethod
    def _empty_manifest() -> dict:
        return {"schema_version": 1, "documents": {}}

    def _save_manifest(self, manifest: dict) -> None:
        self.settings.manifest_path.parent.mkdir(parents=True, exist_ok=True)
        self.settings.manifest_path.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

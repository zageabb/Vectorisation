#!/usr/bin/env python3
"""Index supported documents into SQLite using pluggable embedding providers.

Supported inputs:
- Direct files: .pdf, .docx, .xlsx, .md, .txt
- Directories containing supported files
- .zip archives, including nested directory structures

The stored vectors are JSON arrays so the database stays portable and requires
only SQLite. A simple cosine-similarity search command is included.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import math
import os
import re
import sqlite3
import tempfile
import urllib.parse
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, Sequence

from docx import Document as DocxDocument
from openpyxl import load_workbook
from pypdf import PdfReader


SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".xlsx", ".md", ".txt"}
DEFAULT_VECTOR_SIZE = 384
DEFAULT_CHUNK_SIZE = 1200
DEFAULT_CHUNK_OVERLAP = 150
DEFAULT_OLLAMA_URL = "http://192.168.1.249:11434"
DEFAULT_OLLAMA_MODEL = "nomic-embed-text"
DEFAULT_OPENAI_MODEL = "text-embedding-3-small"


@dataclass
class DocumentRecord:
    source_path: str
    logical_path: str
    file_type: str
    content_hash: str
    text: str


@dataclass
class EmbeddingConfig:
    provider: str
    vector_size: int
    ollama_url: str | None = None
    ollama_model: str | None = None
    openai_model: str | None = None
    openai_api_key: str | None = None


def iter_supported_files(path: Path) -> Iterator[Path]:
    if path.is_file():
        if path.suffix.lower() in SUPPORTED_EXTENSIONS:
            yield path
        return

    for candidate in sorted(path.rglob("*")):
        if candidate.is_file() and candidate.suffix.lower() in SUPPORTED_EXTENSIONS:
            yield candidate


def read_text_file(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def read_pdf(path: Path) -> str:
    reader = PdfReader(str(path))
    pages = []
    for page in reader.pages:
        pages.append(page.extract_text() or "")
    return "\n\n".join(pages)


def read_docx(path: Path) -> str:
    doc = DocxDocument(str(path))
    paragraphs = [paragraph.text for paragraph in doc.paragraphs if paragraph.text.strip()]
    tables = []
    for table in doc.tables:
        for row in table.rows:
            values = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if values:
                tables.append(" | ".join(values))
    return "\n".join(paragraphs + tables)


def read_xlsx(path: Path) -> str:
    workbook = load_workbook(filename=str(path), data_only=True, read_only=True)
    lines: list[str] = []
    for worksheet in workbook.worksheets:
        lines.append(f"# Sheet: {worksheet.title}")
        for row in worksheet.iter_rows(values_only=True):
            values = [str(value).strip() for value in row if value not in (None, "")]
            if values:
                lines.append(" | ".join(values))
        lines.append("")
    return "\n".join(lines).strip()


def extract_text(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return read_pdf(path)
    if suffix == ".docx":
        return read_docx(path)
    if suffix == ".xlsx":
        return read_xlsx(path)
    if suffix in {".md", ".txt"}:
        return read_text_file(path)
    raise ValueError(f"Unsupported file type: {path}")


def normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z0-9_/-]{2,}", text.lower())


def hash_token(token: str, vector_size: int) -> int:
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") % vector_size


def embed_text(text: str, vector_size: int) -> list[float]:
    vector = [0.0] * vector_size
    tokens = tokenize(text)
    if not tokens:
        return vector

    for token in tokens:
        index = hash_token(token, vector_size)
        vector[index] += 1.0

    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0:
        return vector
    return [value / norm for value in vector]


def normalize_vector(vector: Sequence[float]) -> list[float]:
    normalized = [float(value) for value in vector]
    norm = math.sqrt(sum(value * value for value in normalized))
    if norm == 0:
        return normalized
    return [value / norm for value in normalized]


def request_json(
    method: str,
    url: str,
    payload: dict,
    headers: dict[str, str] | None = None,
) -> dict:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        raise ValueError(f"Unsupported URL scheme for {url}")

    connection_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    path = parsed.path or "/"
    if parsed.query:
        path = f"{path}?{parsed.query}"

    body = json.dumps(payload)
    request_headers = {"Content-Type": "application/json"}
    if headers:
        request_headers.update(headers)

    connection = connection_cls(parsed.hostname, port, timeout=60)
    try:
        connection.request(method, path, body=body, headers=request_headers)
        response = connection.getresponse()
        raw = response.read().decode("utf-8", errors="replace")
    finally:
        connection.close()

    if response.status >= 400:
        raise RuntimeError(f"HTTP {response.status} from {url}: {raw[:500]}")

    return json.loads(raw)


def embed_with_ollama(text: str, config: EmbeddingConfig) -> list[float]:
    if not config.ollama_url or not config.ollama_model:
        raise ValueError("Ollama provider requires both URL and model")

    response = request_json(
        "POST",
        f"{config.ollama_url.rstrip('/')}/api/embeddings",
        {"model": config.ollama_model, "prompt": text},
    )
    embedding = response.get("embedding")
    if not isinstance(embedding, list):
        raise RuntimeError("Ollama response did not include an embedding vector")
    return normalize_vector(embedding)


def embed_with_openai(text: str, config: EmbeddingConfig) -> list[float]:
    if not config.openai_api_key or not config.openai_model:
        raise ValueError("OpenAI provider requires both API key and model")

    response = request_json(
        "POST",
        "https://api.openai.com/v1/embeddings",
        {"input": text, "model": config.openai_model},
        headers={"Authorization": f"Bearer {config.openai_api_key}"},
    )
    data = response.get("data")
    if not isinstance(data, list) or not data:
        raise RuntimeError("OpenAI response did not include embedding data")

    embedding = data[0].get("embedding")
    if not isinstance(embedding, list):
        raise RuntimeError("OpenAI embedding payload was malformed")
    return normalize_vector(embedding)


def build_embedding(text: str, config: EmbeddingConfig) -> list[float]:
    if config.provider == "local":
        return embed_text(text, config.vector_size)
    if config.provider == "ollama":
        return embed_with_ollama(text, config)
    if config.provider == "openai":
        return embed_with_openai(text, config)
    raise ValueError(f"Unsupported embedding provider: {config.provider}")


def cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    return sum(a * b for a, b in zip(left, right))


def chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    cleaned = normalize_whitespace(text)
    if not cleaned:
        return []

    if overlap >= chunk_size:
        raise ValueError("chunk overlap must be smaller than chunk size")

    chunks: list[str] = []
    start = 0
    text_length = len(cleaned)
    while start < text_length:
        end = min(text_length, start + chunk_size)
        if end < text_length:
            split_at = cleaned.rfind(" ", start, end)
            if split_at > start:
                end = split_at
        chunk = cleaned[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= text_length:
            break
        start = max(end - overlap, start + 1)
    return chunks


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def collect_documents(input_path: Path) -> Iterator[DocumentRecord]:
    if input_path.is_file() and input_path.suffix.lower() == ".zip":
        yield from collect_zip_documents(input_path)
        return

    if input_path.is_file():
        for file_path in iter_supported_files(input_path):
            text = normalize_whitespace(extract_text(file_path))
            if not text:
                continue
            yield DocumentRecord(
                source_path=str(input_path.resolve()),
                logical_path=str(file_path.resolve()),
                file_type=file_path.suffix.lower().lstrip("."),
                content_hash=sha256_text(text),
                text=text,
            )
        return

    for zip_path in sorted(path for path in input_path.rglob("*") if path.is_file() and path.suffix.lower() == ".zip"):
        yield from collect_zip_documents(zip_path)

    for file_path in iter_supported_files(input_path):
        text = normalize_whitespace(extract_text(file_path))
        if not text:
            continue
        yield DocumentRecord(
            source_path=str(input_path.resolve()),
            logical_path=str(file_path.resolve()),
            file_type=file_path.suffix.lower().lstrip("."),
            content_hash=sha256_text(text),
            text=text,
        )


def collect_zip_documents(zip_path: Path) -> Iterator[DocumentRecord]:
    with tempfile.TemporaryDirectory(prefix="vectorizer_zip_") as temp_dir:
        temp_root = Path(temp_dir)
        with zipfile.ZipFile(zip_path) as archive:
            archive.extractall(temp_root)

        for file_path in iter_supported_files(temp_root):
            relative_path = file_path.relative_to(temp_root)
            text = normalize_whitespace(extract_text(file_path))
            if not text:
                continue
            yield DocumentRecord(
                source_path=str(zip_path.resolve()),
                logical_path=f"{zip_path.resolve()}::{relative_path.as_posix()}",
                file_type=file_path.suffix.lower().lstrip("."),
                content_hash=sha256_text(text),
                text=text,
            )


def ensure_schema(connection: sqlite3.Connection) -> None:
    connection.executescript(
        """
        CREATE TABLE IF NOT EXISTS embedding_config (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            provider TEXT NOT NULL,
            vector_size INTEGER NOT NULL,
            model_name TEXT,
            endpoint TEXT,
            updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS documents (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            source_path TEXT NOT NULL,
            logical_path TEXT NOT NULL UNIQUE,
            file_type TEXT NOT NULL,
            content_hash TEXT NOT NULL,
            full_text TEXT NOT NULL,
            indexed_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS chunks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            document_id INTEGER NOT NULL,
            chunk_index INTEGER NOT NULL,
            content TEXT NOT NULL,
            embedding_json TEXT NOT NULL,
            FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE,
            UNIQUE (document_id, chunk_index)
        );

        CREATE INDEX IF NOT EXISTS idx_documents_source_path ON documents(source_path);
        CREATE INDEX IF NOT EXISTS idx_chunks_document_id ON chunks(document_id);
        """
    )
    connection.commit()


def upsert_document(
    connection: sqlite3.Connection,
    record: DocumentRecord,
    *,
    embedding_config: EmbeddingConfig,
    chunk_size: int,
    chunk_overlap: int,
) -> tuple[bool, int]:
    existing = connection.execute(
        "SELECT id, content_hash FROM documents WHERE logical_path = ?",
        (record.logical_path,),
    ).fetchone()

    if existing and existing[1] == record.content_hash:
        return False, 0

    if existing:
        document_id = int(existing[0])
        connection.execute(
            """
            UPDATE documents
            SET source_path = ?, file_type = ?, content_hash = ?, full_text = ?, indexed_at = CURRENT_TIMESTAMP
            WHERE id = ?
            """,
            (
                record.source_path,
                record.file_type,
                record.content_hash,
                record.text,
                document_id,
            ),
        )
        connection.execute("DELETE FROM chunks WHERE document_id = ?", (document_id,))
    else:
        cursor = connection.execute(
            """
            INSERT INTO documents (source_path, logical_path, file_type, content_hash, full_text)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                record.source_path,
                record.logical_path,
                record.file_type,
                record.content_hash,
                record.text,
            ),
        )
        document_id = int(cursor.lastrowid)

    chunks = chunk_text(record.text, chunk_size=chunk_size, overlap=chunk_overlap)
    for index, chunk in enumerate(chunks):
        embedding_json = json.dumps(build_embedding(chunk, embedding_config))
        connection.execute(
            """
            INSERT INTO chunks (document_id, chunk_index, content, embedding_json)
            VALUES (?, ?, ?, ?)
            """,
            (document_id, index, chunk, embedding_json),
        )

    return True, len(chunks)


def provider_model_name(config: EmbeddingConfig) -> str | None:
    if config.provider == "ollama":
        return config.ollama_model
    if config.provider == "openai":
        return config.openai_model
    return "hash-local"


def provider_endpoint(config: EmbeddingConfig) -> str | None:
    if config.provider == "ollama":
        return config.ollama_url
    if config.provider == "openai":
        return "https://api.openai.com/v1/embeddings"
    return None


def save_embedding_config(connection: sqlite3.Connection, config: EmbeddingConfig) -> None:
    connection.execute(
        """
        INSERT INTO embedding_config (id, provider, vector_size, model_name, endpoint, updated_at)
        VALUES (1, ?, ?, ?, ?, CURRENT_TIMESTAMP)
        ON CONFLICT(id) DO UPDATE SET
            provider = excluded.provider,
            vector_size = excluded.vector_size,
            model_name = excluded.model_name,
            endpoint = excluded.endpoint,
            updated_at = CURRENT_TIMESTAMP
        """,
        (
            config.provider,
            config.vector_size,
            provider_model_name(config),
            provider_endpoint(config),
        ),
    )


def load_embedding_config(connection: sqlite3.Connection) -> EmbeddingConfig:
    row = connection.execute(
        "SELECT provider, vector_size, model_name, endpoint FROM embedding_config WHERE id = 1"
    ).fetchone()
    if not row:
        return EmbeddingConfig(provider="local", vector_size=DEFAULT_VECTOR_SIZE)

    provider, vector_size, model_name, endpoint = row
    if provider == "ollama":
        return EmbeddingConfig(
            provider="ollama",
            vector_size=int(vector_size),
            ollama_model=model_name or DEFAULT_OLLAMA_MODEL,
            ollama_url=endpoint or DEFAULT_OLLAMA_URL,
        )
    if provider == "openai":
        return EmbeddingConfig(
            provider="openai",
            vector_size=int(vector_size),
            openai_model=model_name or DEFAULT_OPENAI_MODEL,
        )
    return EmbeddingConfig(provider="local", vector_size=int(vector_size))


def index_inputs(
    db_path: Path,
    inputs: Iterable[Path],
    *,
    embedding_config: EmbeddingConfig,
    chunk_size: int,
    chunk_overlap: int,
) -> None:
    connection = sqlite3.connect(db_path)
    connection.execute("PRAGMA foreign_keys = ON")
    ensure_schema(connection)
    save_embedding_config(connection, embedding_config)

    indexed_docs = 0
    skipped_docs = 0
    indexed_chunks = 0

    try:
        for input_path in inputs:
            for record in collect_documents(input_path):
                updated, chunk_count = upsert_document(
                    connection,
                    record,
                    embedding_config=embedding_config,
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                )
                if updated:
                    indexed_docs += 1
                    indexed_chunks += chunk_count
                else:
                    skipped_docs += 1
        connection.commit()
    finally:
        connection.close()

    print(
        json.dumps(
            {
                "indexed_documents": indexed_docs,
                "skipped_unchanged_documents": skipped_docs,
                "indexed_chunks": indexed_chunks,
                "embedding_provider": embedding_config.provider,
                "database": str(db_path.resolve()),
            },
            indent=2,
        )
    )


def search_index(
    db_path: Path,
    query: str,
    *,
    embedding_config_override: EmbeddingConfig | None,
    limit: int,
) -> None:
    connection = sqlite3.connect(db_path)
    try:
        ensure_schema(connection)
        stored_config = load_embedding_config(connection)
        rows = connection.execute(
            """
            SELECT
                documents.logical_path,
                documents.file_type,
                chunks.chunk_index,
                chunks.content,
                chunks.embedding_json
            FROM chunks
            JOIN documents ON documents.id = chunks.document_id
            """
        ).fetchall()
    finally:
        connection.close()

    effective_config = embedding_config_override or stored_config
    if embedding_config_override and (
        embedding_config_override.provider != stored_config.provider
        or embedding_config_override.vector_size != stored_config.vector_size
        or provider_model_name(embedding_config_override) != provider_model_name(stored_config)
    ):
        raise ValueError(
            "Search embedding settings do not match the indexed database. Re-index with the desired provider/model first."
        )
    query_vector = build_embedding(query, effective_config)
    results = []
    for logical_path, file_type, chunk_index, content, embedding_json in rows:
        similarity = cosine_similarity(query_vector, json.loads(embedding_json))
        results.append(
            {
                "score": round(similarity, 6),
                "embedding_provider": effective_config.provider,
                "logical_path": logical_path,
                "file_type": file_type,
                "chunk_index": chunk_index,
                "content": content,
            }
        )

    results.sort(key=lambda item: item["score"], reverse=True)
    print(json.dumps(results[:limit], indent=2))


def list_documents(db_path: Path) -> None:
    connection = sqlite3.connect(db_path)
    try:
        ensure_schema(connection)
        config = load_embedding_config(connection)
        rows = connection.execute(
            """
            SELECT
                logical_path,
                file_type,
                LENGTH(full_text) AS chars,
                indexed_at
            FROM documents
            ORDER BY indexed_at DESC, logical_path ASC
            """
        ).fetchall()
    finally:
        connection.close()

    payload = [
        {
            "embedding_provider": config.provider,
            "vector_size": config.vector_size,
            "model_name": provider_model_name(config),
            "endpoint": provider_endpoint(config),
        }
    ]
    payload.extend(
        [
        {
            "logical_path": logical_path,
            "file_type": file_type,
            "characters": chars,
            "indexed_at": indexed_at,
        }
        for logical_path, file_type, chars, indexed_at in rows
        ]
    )
    print(json.dumps(payload, indent=2))


def build_embedding_config(args: argparse.Namespace) -> EmbeddingConfig:
    if args.embedding_provider == "ollama":
        return EmbeddingConfig(
            provider="ollama",
            vector_size=args.vector_size,
            ollama_url=args.ollama_url,
            ollama_model=args.ollama_model,
        )
    if args.embedding_provider == "openai":
        return EmbeddingConfig(
            provider="openai",
            vector_size=args.vector_size,
            openai_model=args.openai_model,
            openai_api_key=args.openai_api_key,
        )
    return EmbeddingConfig(provider="local", vector_size=args.vector_size)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--db",
        default="document_vectors.sqlite3",
        help="Path to the SQLite database file.",
    )
    parser.add_argument(
        "--embedding-provider",
        choices=("local", "ollama", "openai"),
        default="local",
        help="Embedding backend to use for indexing or query embedding.",
    )
    parser.add_argument(
        "--vector-size",
        type=int,
        default=DEFAULT_VECTOR_SIZE,
        help="Embedding width for the local hash-based vectorizer.",
    )
    parser.add_argument(
        "--ollama-url",
        default=DEFAULT_OLLAMA_URL,
        help="Base URL for the Ollama server.",
    )
    parser.add_argument(
        "--ollama-model",
        default=DEFAULT_OLLAMA_MODEL,
        help="Ollama embedding model name.",
    )
    parser.add_argument(
        "--openai-model",
        default=DEFAULT_OPENAI_MODEL,
        help="OpenAI embedding model name.",
    )
    parser.add_argument(
        "--openai-api-key",
        default=os.getenv("OPENAI_API_KEY"),
        help="OpenAI API key. Defaults to the OPENAI_API_KEY environment variable.",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    index_parser = subparsers.add_parser("index", help="Index files, directories, or ZIP archives.")
    index_parser.add_argument("inputs", nargs="+", help="Paths to files, directories, or .zip archives.")
    index_parser.add_argument(
        "--chunk-size",
        type=int,
        default=DEFAULT_CHUNK_SIZE,
        help="Maximum characters per chunk.",
    )
    index_parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=DEFAULT_CHUNK_OVERLAP,
        help="Character overlap between consecutive chunks.",
    )

    search_parser = subparsers.add_parser("search", help="Search indexed chunks by semantic similarity.")
    search_parser.add_argument("query", help="Search query text.")
    search_parser.add_argument("--limit", type=int, default=5, help="Number of matches to return.")

    subparsers.add_parser("list", help="List indexed documents.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    db_path = Path(args.db)

    if args.command == "index":
        inputs = [Path(value).expanduser().resolve() for value in args.inputs]
        index_inputs(
            db_path,
            inputs,
            embedding_config=build_embedding_config(args),
            chunk_size=args.chunk_size,
            chunk_overlap=args.chunk_overlap,
        )
        return

    if args.command == "search":
        search_index(
            db_path,
            args.query,
            embedding_config_override=build_embedding_config(args) if args.embedding_provider != "local" else None,
            limit=args.limit,
        )
        return

    if args.command == "list":
        list_documents(db_path)
        return

    raise ValueError(f"Unhandled command: {args.command}")


if __name__ == "__main__":
    main()

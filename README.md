# Document Vectorizer

`document_vectorizer.py` indexes documents into a SQLite database and stores one vector per text chunk.

Supported input types:

- `pdf`
- `docx`
- `xlsx`
- `md`
- `txt`
- `zip` archives containing supported files in nested directories
- directories that themselves contain supported files and/or `zip` archives

## Embedding backends

The script supports three embedding modes:

- `local`: built-in hash-based embeddings with no external service dependency
- `ollama`: calls your Ollama server for embeddings
- `openai`: calls the OpenAI embeddings API

The SQLite schema stays the same across all three, so you can re-index with a different provider when you want better retrieval quality.

## Why the built-in vectorizer exists

The script uses a hash-based embedding model built into the file, so it works with standard Python plus common document libraries and does not require a separate vector database. It is fast and portable, but less semantically rich than a transformer or API-backed embedding model.

## Usage

Index a folder with the built-in local vectorizer:

```bash
python3 document_vectorizer.py --db document_vectors.sqlite3 index /path/to/folder
```

Index with your Ollama server:

```bash
python3 document_vectorizer.py \
  --db document_vectors.sqlite3 \
  --embedding-provider ollama \
  --ollama-url http://192.168.1.249:11434 \
  --ollama-model nomic-embed-text \
  index /path/to/folder
```

Index with OpenAI:

```bash
export OPENAI_API_KEY=your_key_here
python3 document_vectorizer.py \
  --db document_vectors.sqlite3 \
  --embedding-provider openai \
  --openai-model text-embedding-3-small \
  index /path/to/folder
```

Index a ZIP archive:

```bash
python3 document_vectorizer.py --db document_vectors.sqlite3 index /path/to/archive.zip
```

Index multiple inputs at once:

```bash
python3 document_vectorizer.py --db document_vectors.sqlite3 index /path/to/docs /path/to/file.pdf /path/to/bundle.zip
```

Search:

```bash
python3 document_vectorizer.py --db document_vectors.sqlite3 search "quarterly revenue by region"
```

Search with an explicit backend override:

```bash
python3 document_vectorizer.py \
  --db document_vectors.sqlite3 \
  --embedding-provider ollama \
  --ollama-url http://192.168.1.249:11434 \
  --ollama-model nomic-embed-text \
  search "quarterly revenue by region"
```

If no override is passed to `search`, the script uses the embedding settings stored in the database from the last indexing run.

List indexed documents:

```bash
python3 document_vectorizer.py --db document_vectors.sqlite3 list
```

## SQLite schema

The script creates two tables:

- `documents`: one row per logical document
- `chunks`: one row per chunk, including the JSON-encoded vector

ZIP members are stored with logical paths like:

```text
/absolute/path/to/archive.zip::nested/folder/file.md
```

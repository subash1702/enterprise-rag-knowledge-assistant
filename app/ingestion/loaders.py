from __future__ import annotations

import csv
from pathlib import Path
from typing import Any
import re

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf", ".csv"}
FRONT_MATTER_PATTERN = re.compile(r"^---\n(.*?)\n---\n", re.DOTALL)


def parse_front_matter(text: str) -> tuple[str, dict[str, str]]:
    match = FRONT_MATTER_PATTERN.match(text)
    if not match:
        return text, {}
    metadata: dict[str, str] = {}
    for line in match.group(1).splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            metadata[key.strip()] = value.strip()
    return text[match.end():], metadata


def read_text_file(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def read_pdf(path: Path) -> str:
    reader = PdfReader(str(path))
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n".join(pages)


def read_csv(path: Path) -> str:
    rows: list[str] = []
    with path.open("r", encoding="utf-8", errors="ignore", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            rows.append(" | ".join(f"{key}: {value}" for key, value in row.items()))
    return "\n".join(rows)


def load_single_file(path: Path, metadata: dict[str, Any] | None = None) -> Document:
    extension = path.suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type: {extension}")

    if extension in {".txt", ".md"}:
        text = read_text_file(path)
    elif extension == ".pdf":
        text = read_pdf(path)
    else:
        text = read_csv(path)

    text, front_matter = parse_front_matter(text)
    document_metadata = {
        "source": str(path),
        "file_name": path.name,
        "extension": extension,
    }
    parts = path.parts
    if len(parts) >= 3 and "raw" in parts:
        raw_index = parts.index("raw")
        if len(parts) > raw_index + 1:
            document_metadata.setdefault("department", parts[raw_index + 1])
        if len(parts) > raw_index + 2:
            document_metadata.setdefault("document_type", parts[raw_index + 2])
    document_metadata.update(front_matter)
    if metadata:
        document_metadata.update(metadata)

    return Document(page_content=text, metadata=document_metadata)


def load_documents(directory: Path) -> list[Document]:
    documents: list[Document] = []
    if not directory.exists():
        return documents

    for path in sorted(directory.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            documents.append(load_single_file(path))
    return documents


def chunk_documents(documents: list[Document], chunk_size: int = 900, chunk_overlap: int = 140) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = splitter.split_documents(documents)
    for index, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = f"chunk-{index:06d}"
    return chunks

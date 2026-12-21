from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import json
import re

import yaml


@dataclass
class ParsedDocument:
    doc_id: str
    title: str
    category: str
    source: str
    content: str
    file_path: str
    metadata: dict = field(default_factory=dict)


def _doc_id_from_path(path: Path) -> str:
    return path.stem.replace(" ", "_")


def _parse_frontmatter(text: str) -> tuple[dict, str]:
    match = re.match(r"^---\s*\n(.*?)\n---\s*\n(.*)$", text, re.DOTALL)
    if not match:
        return {}, text.strip()
    meta = yaml.safe_load(match.group(1)) or {}
    return meta, match.group(2).strip()


def parse_markdown(path: Path) -> ParsedDocument:
    raw = path.read_text(encoding="utf-8")
    meta, body = _parse_frontmatter(raw)
    return ParsedDocument(
        doc_id=meta.get("doc_id") or _doc_id_from_path(path),
        title=meta.get("title", path.stem),
        category=meta.get("category", "未分类"),
        source=meta.get("source", ""),
        content=body,
        file_path=str(path),
        metadata=meta,
    )


def parse_json(path: Path) -> ParsedDocument:
    data = json.loads(path.read_text(encoding="utf-8"))
    parts = [
        f"【医案】{data.get('title', '')}",
        f"主诉：{data.get('patient', {}).get('chief_complaint', '')}",
        f"病史：{data.get('history', '')}",
        f"诊断：{data.get('diagnosis', '')}",
        f"辨证分析：{data.get('analysis', '')}",
    ]
    prescription = data.get("prescription", {})
    if prescription:
        herbs = prescription.get("herbs", [])
        herb_str = "、".join(f"{h['name']}{h.get('dose', '')}" for h in herbs)
        parts.append(f"处方：{prescription.get('formula', '')}（{herb_str}）")
    parts.append(f"疗效：{data.get('outcome', '')}")
    parts.append(f"心得：{data.get('lesson', '')}")
    return ParsedDocument(
        doc_id=data.get("doc_id", _doc_id_from_path(path)),
        title=data.get("title", path.stem),
        category=data.get("category", "医案"),
        source=data.get("source", ""),
        content="\n".join(parts),
        file_path=str(path),
        metadata=data,
    )


def parse_pdf(path: Path) -> ParsedDocument:
    import fitz

    doc = fitz.open(path)
    text_parts = []
    for page in doc:
        text_parts.append(page.get_text())
    doc.close()
    content = "\n".join(text_parts).strip()
    return ParsedDocument(
        doc_id=_doc_id_from_path(path),
        title=path.stem,
        category="PDF",
        source=str(path),
        content=content,
        file_path=str(path),
        metadata={"pages": len(text_parts)},
    )


def parse_file(path: Path) -> ParsedDocument | None:
    suffix = path.suffix.lower()
    if suffix in {".md", ".markdown"}:
        return parse_markdown(path)
    if suffix == ".json":
        return parse_json(path)
    if suffix == ".pdf":
        return parse_pdf(path)
    return None


def load_all_documents(raw_dir: Path) -> list[ParsedDocument]:
    documents: list[ParsedDocument] = []
    for path in sorted(raw_dir.rglob("*")):
        if path.is_file() and path.suffix.lower() in {".md", ".markdown", ".json", ".pdf"}:
            parsed = parse_file(path)
            if parsed and parsed.content:
                documents.append(parsed)
    return documents

#!/usr/bin/env python3
"""Export a normalized SQLite knowledge base into size-capped Markdown shards for RAG ingestion."""
from __future__ import annotations

import argparse
import sqlite3
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_MAX_PART_BYTES = 1_800_000


def write_sharded(
    out_dir: Path,
    prefix: str,
    header: str,
    sections: list[str],
    max_part_bytes: int = DEFAULT_MAX_PART_BYTES,
) -> list[Path]:
    """Write Markdown sections into one or more files bounded by max_part_bytes."""
    written: list[Path] = []
    part = 1
    buf = [header]
    size = len(header.encode("utf-8"))
    for sec in sections:
        sec_bytes = len(sec.encode("utf-8"))
        if len(buf) > 1 and size + sec_bytes > max_part_bytes:
            path = out_dir / f"{prefix}_part{part:02d}.md"
            path.write_text("\n".join(buf), encoding="utf-8")
            written.append(path)
            part += 1
            buf = [header]
            size = len(header.encode("utf-8"))
        buf.append(sec)
        size += sec_bytes
    if len(buf) > 1:
        name = f"{prefix}.md" if part == 1 else f"{prefix}_part{part:02d}.md"
        path = out_dir / name
        path.write_text("\n".join(buf), encoding="utf-8")
        written.append(path)
    return written


def export_sqlite_kb(
    db_path: Path,
    out_dir: Path,
    max_part_bytes: int = DEFAULT_MAX_PART_BYTES,
    primary_domain_hint: str = "monash.edu.my",
) -> list[Path]:
    """Export qa, qa_phrase, article, and chunk tables into categorized Markdown shards."""
    if not db_path.exists():
        raise FileNotFoundError(f"Database not found: {db_path}")

    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.md"):
        old.unlink()

    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    written: list[Path] = []

    try:
        tables = {
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }

        if "qa" in tables:
            phrases_by_qa: dict[int, list[str]] = defaultdict(list)
            if "qa_phrase" in tables:
                for row in conn.execute("SELECT qa_id, text FROM qa_phrase ORDER BY id"):
                    phrases_by_qa[row["qa_id"]].append(row["text"])
            qa_sections: list[str] = []
            for row in conn.execute("SELECT id, answer, url, hits FROM qa ORDER BY hits DESC, id ASC"):
                qs = phrases_by_qa.get(row["id"], [])
                title = qs[0] if qs else f"QA #{row['id']}"
                aliases = " / ".join(qs[1:8])
                lines = [f"## Q#{row['id']}: {title}"]
                if aliases:
                    lines.append(f"- Aliases: {aliases}")
                if row["url"]:
                    lines.append(f"- Source: {row['url']}")
                lines.append(f"\n{(row['answer'] or '').strip()}\n")
                qa_sections.append("\n".join(lines))
            written.extend(
                write_sharded(
                    out_dir,
                    "01_curated_qa",
                    f"# Curated Q&A Knowledge Base ({len(qa_sections)} items, exported {ts})\n",
                    qa_sections,
                    max_part_bytes,
                )
            )

        if "article" in tables:
            art_sections: list[str] = []
            for row in conn.execute("SELECT id, title, url, digest, content, published_at FROM article ORDER BY id"):
                body = (row["content"] or row["digest"] or "").strip()
                art_sections.append(
                    f"## {row['title']}\n- URL: {row['url']}\n- Published: {row['published_at'] or 'unknown'}\n\n{body}\n"
                )
            written.extend(
                write_sharded(
                    out_dir,
                    "02_articles",
                    f"# Curated Articles ({len(art_sections)} articles, exported {ts})\n",
                    art_sections,
                    max_part_bytes,
                )
            )

        if "chunk" in tables:
            by_source: dict[str, dict[str, list[sqlite3.Row]]] = defaultdict(lambda: defaultdict(list))
            for row in conn.execute(
                "SELECT source, ref_id, part, title, url, text FROM chunk ORDER BY source, ref_id, part"
            ):
                by_source[row["source"]][row["ref_id"]].append(row)

            faq_sections: list[str] = []
            for ref_id, rows in by_source.get("hub_faq", {}).items():
                title = rows[0]["title"] or ref_id
                url = rows[0]["url"] or ""
                body = "\n\n".join(r["text"].strip() for r in rows if r["text"])
                faq_sections.append(f"## {title}\n- Source: {url}\n\n{body}\n")
            written.extend(
                write_sharded(
                    out_dir,
                    "03_official_faq",
                    f"# Official FAQ ({len(faq_sections)} entries, exported {ts})\n",
                    faq_sections,
                    max_part_bytes,
                )
            )

            primary_guides: list[str] = []
            secondary_guides: list[str] = []
            for ref_id, rows in by_source.get("hub_guide", {}).items():
                title = rows[0]["title"] or ref_id
                url = rows[0]["url"] or ""
                body = "\n\n".join(r["text"].strip() for r in rows if r["text"])
                sec = f"## {title}\n- Source: {url}\n\n{body}\n"
                if primary_domain_hint in url:
                    primary_guides.append(sec)
                else:
                    secondary_guides.append(sec)

            written.extend(
                write_sharded(
                    out_dir,
                    "04_guides_primary",
                    f"# Primary Campus Guides ({len(primary_guides)} docs, exported {ts})\n",
                    primary_guides,
                    max_part_bytes,
                )
            )
            written.extend(
                write_sharded(
                    out_dir,
                    "05_guides_general",
                    f"# General Official Guides ({len(secondary_guides)} docs, exported {ts})\n",
                    secondary_guides,
                    max_part_bytes,
                )
            )
    finally:
        conn.close()

    return written


def main() -> None:
    parser = argparse.ArgumentParser(description="Export SQLite KB into sharded Markdown files for RAG.")
    parser.add_argument("--db", required=True, type=Path, help="Path to SQLite knowledge base")
    parser.add_argument("--out", required=True, type=Path, help="Output directory for Markdown shards")
    parser.add_argument("--max-bytes", type=int, default=DEFAULT_MAX_PART_BYTES, help="Max bytes per shard")
    parser.add_argument("--primary-domain", default="monash.edu.my", help="URL substring for primary guide split")
    args = parser.parse_args()

    files = export_sqlite_kb(args.db, args.out, args.max_bytes, args.primary_domain)
    total_kb = sum(p.stat().st_size for p in files) / 1024
    print(f"Exported {len(files)} file(s) ({total_kb:.1f} KB) to {args.out}")
    for p in files:
        print(f"  - {p.name} ({p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()

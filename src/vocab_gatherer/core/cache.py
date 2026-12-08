"""SQLite persistence layer enabling two-stage cached ingestion, processing, and export."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from vocab_gatherer.core.interfaces import LanguageProcessor
from vocab_gatherer.core.models import (
    ExtractedTerm,
    ExportFilter,
    ExportRow,
    LexiconEntry,
    SourceDocument,
)

DEFAULT_CACHE_PATH = Path(".cache/vocab_cache.sqlite")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class VocabCache:
    """SQLite cache storing ingested documents, extracted per-doc terms, and lexicon definitions."""

    def __init__(self, db_path: Path | str = DEFAULT_CACHE_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path))
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA foreign_keys=ON;")
        self._init_schema()

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> VocabCache:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS documents (
                doc_id TEXT PRIMARY KEY,
                source_type TEXT NOT NULL,
                source_group TEXT NOT NULL,
                uri TEXT NOT NULL,
                lang TEXT NOT NULL,
                content_hash TEXT NOT NULL,
                raw_text TEXT NOT NULL,
                metadata_json TEXT NOT NULL DEFAULT '{}',
                status TEXT NOT NULL DEFAULT 'ok',
                error TEXT,
                processed_hash TEXT,
                updated_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_documents_lang_status
                ON documents (lang, status);

            CREATE TABLE IF NOT EXISTS doc_terms (
                doc_id TEXT NOT NULL,
                lang TEXT NOT NULL,
                term TEXT NOT NULL,
                reading TEXT NOT NULL DEFAULT '',
                term_type TEXT NOT NULL,
                pos TEXT NOT NULL DEFAULT '',
                frequency INTEGER NOT NULL DEFAULT 1,
                sample_sentence TEXT NOT NULL DEFAULT '',
                PRIMARY KEY (doc_id, lang, term),
                FOREIGN KEY (doc_id) REFERENCES documents(doc_id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_doc_terms_lang_term
                ON doc_terms (lang, term);

            CREATE TABLE IF NOT EXISTS lexicon (
                lang TEXT NOT NULL,
                term TEXT NOT NULL,
                reading TEXT NOT NULL DEFAULT '',
                definition TEXT NOT NULL DEFAULT '',
                level TEXT NOT NULL DEFAULT '',
                level_rank INTEGER NOT NULL DEFAULT 0,
                in_dictionary INTEGER NOT NULL DEFAULT 1,
                metadata_json TEXT NOT NULL DEFAULT '{}',
                updated_at TEXT NOT NULL,
                PRIMARY KEY (lang, term)
            );

            CREATE INDEX IF NOT EXISTS idx_lexicon_lang_rank
                ON lexicon (lang, level_rank, in_dictionary);
            """
        )
        self._conn.commit()

    def get_document(self, doc_id: str) -> SourceDocument | None:
        row = self._conn.execute(
            "SELECT * FROM documents WHERE doc_id = ?", (doc_id,)
        ).fetchone()
        if row is None:
            return None
        return self._row_to_document(row)

    @staticmethod
    def _row_to_document(row: sqlite3.Row) -> SourceDocument:
        return SourceDocument(
            doc_id=row["doc_id"],
            source_type=row["source_type"],
            source_group=row["source_group"],
            uri=row["uri"],
            lang=row["lang"],
            content_hash=row["content_hash"],
            raw_text=row["raw_text"],
            metadata=json.loads(row["metadata_json"] or "{}"),
            status=row["status"],
            error=row["error"],
        )

    def upsert_document(self, doc: SourceDocument) -> None:
        existing = self._conn.execute(
            "SELECT content_hash, processed_hash FROM documents WHERE doc_id = ?",
            (doc.doc_id,),
        ).fetchone()
        processed_hash = None
        if existing is not None and existing["content_hash"] == doc.content_hash and doc.status == "ok":
            processed_hash = existing["processed_hash"]

        self._conn.execute(
            """
            INSERT INTO documents (
                doc_id, source_type, source_group, uri, lang,
                content_hash, raw_text, metadata_json, status, error,
                processed_hash, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(doc_id) DO UPDATE SET
                source_type = excluded.source_type,
                source_group = excluded.source_group,
                uri = excluded.uri,
                lang = excluded.lang,
                content_hash = excluded.content_hash,
                raw_text = excluded.raw_text,
                metadata_json = excluded.metadata_json,
                status = excluded.status,
                error = excluded.error,
                processed_hash = excluded.processed_hash,
                updated_at = excluded.updated_at
            """,
            (
                doc.doc_id,
                doc.source_type,
                doc.source_group,
                doc.uri,
                doc.lang,
                doc.content_hash,
                doc.raw_text,
                json.dumps(doc.metadata, ensure_ascii=False),
                doc.status,
                doc.error,
                processed_hash,
                _utc_now(),
            ),
        )
        self._conn.commit()

    def iter_unprocessed_documents(
        self, lang: str, force: bool = False
    ) -> list[SourceDocument]:
        if force:
            rows = self._conn.execute(
                "SELECT * FROM documents WHERE lang = ? AND status = 'ok' ORDER BY doc_id",
                (lang,),
            ).fetchall()
        else:
            rows = self._conn.execute(
                """
                SELECT * FROM documents
                WHERE lang = ? AND status = 'ok'
                  AND (processed_hash IS NULL OR processed_hash != content_hash)
                ORDER BY doc_id
                """,
                (lang,),
            ).fetchall()
        return [self._row_to_document(r) for r in rows]

    def replace_doc_terms(
        self,
        doc_id: str,
        lang: str,
        terms: list[ExtractedTerm],
        content_hash: str,
    ) -> None:
        with self._conn:
            self._conn.execute(
                "DELETE FROM doc_terms WHERE doc_id = ? AND lang = ?",
                (doc_id, lang),
            )
            self._conn.executemany(
                """
                INSERT INTO doc_terms (
                    doc_id, lang, term, reading, term_type, pos, frequency, sample_sentence
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        doc_id,
                        lang,
                        t.term,
                        t.reading,
                        t.term_type,
                        t.pos,
                        t.frequency,
                        t.sample_sentence,
                    )
                    for t in terms
                ],
            )
            self._conn.execute(
                "UPDATE documents SET processed_hash = ?, updated_at = ? WHERE doc_id = ?",
                (content_hash, _utc_now(), doc_id),
            )

    def clear_lexicon(self, lang: str) -> None:
        with self._conn:
            self._conn.execute("DELETE FROM lexicon WHERE lang = ?", (lang,))

    def get_missing_lexicon_terms(self, lang: str) -> list[tuple[str, str]]:
        """Return (term, reading) pairs present in doc_terms but absent from lexicon."""
        rows = self._conn.execute(
            """
            SELECT dt.term, MAX(dt.reading) AS reading
            FROM doc_terms dt
            LEFT JOIN lexicon l ON l.lang = dt.lang AND l.term = dt.term
            WHERE dt.lang = ? AND l.term IS NULL
            GROUP BY dt.term
            ORDER BY dt.term
            """,
            (lang,),
        ).fetchall()
        return [(r["term"], r["reading"] or "") for r in rows]

    def upsert_lexicon_entries(self, entries: list[LexiconEntry]) -> None:
        if not entries:
            return
        now = _utc_now()
        with self._conn:
            self._conn.executemany(
                """
                INSERT INTO lexicon (
                    lang, term, reading, definition, level, level_rank,
                    in_dictionary, metadata_json, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(lang, term) DO UPDATE SET
                    reading = excluded.reading,
                    definition = excluded.definition,
                    level = excluded.level,
                    level_rank = excluded.level_rank,
                    in_dictionary = excluded.in_dictionary,
                    metadata_json = excluded.metadata_json,
                    updated_at = excluded.updated_at
                """,
                [
                    (
                        e.lang,
                        e.term,
                        e.reading,
                        e.definition,
                        e.level,
                        e.level_rank,
                        1 if e.in_dictionary else 0,
                        json.dumps(e.metadata, ensure_ascii=False),
                        now,
                    )
                    for e in entries
                ],
            )

    def query_vocab(
        self,
        export_filter: ExportFilter,
        processor: LanguageProcessor,
    ) -> list[ExportRow]:
        """Aggregate cached terms + lexicon and filter by proficiency level, frequency, and source."""
        where_clauses = [
            "dt.lang = ?",
            "d.status = 'ok'",
            "l.in_dictionary = 1",
            "l.definition != ''",
        ]
        params: list[Any] = [export_filter.lang]

        if export_filter.term_types:
            placeholders = ",".join("?" for _ in export_filter.term_types)
            where_clauses.append(f"dt.term_type IN ({placeholders})")
            params.extend(export_filter.term_types)

        if export_filter.source_types:
            placeholders = ",".join("?" for _ in export_filter.source_types)
            where_clauses.append(f"d.source_type IN ({placeholders})")
            params.extend(export_filter.source_types)

        if export_filter.source_groups:
            placeholders = ",".join("?" for _ in export_filter.source_groups)
            where_clauses.append(f"d.source_group IN ({placeholders})")
            params.extend(export_filter.source_groups)

        # Term type priority when a term appears with multiple types across documents
        sql = f"""
            SELECT
                l.term AS word,
                l.reading AS reading,
                l.definition AS raw_definition,
                l.level AS level,
                l.level_rank AS level_rank,
                CASE
                    WHEN MAX(CASE dt.term_type WHEN 'phrase' THEN 3 WHEN 'compound' THEN 2 ELSE 1 END) = 3 THEN 'phrase'
                    WHEN MAX(CASE dt.term_type WHEN 'phrase' THEN 3 WHEN 'compound' THEN 2 ELSE 1 END) = 2 THEN 'compound'
                    ELSE 'word'
                END AS term_type,
                SUM(dt.frequency) AS total_frequency,
                COUNT(DISTINCT dt.doc_id) AS doc_count
            FROM doc_terms dt
            JOIN documents d ON d.doc_id = dt.doc_id
            JOIN lexicon l ON l.lang = dt.lang AND l.term = dt.term
            WHERE {' AND '.join(where_clauses)}
            GROUP BY l.term, l.reading, l.definition, l.level, l.level_rank
            HAVING SUM(dt.frequency) >= ? AND COUNT(DISTINCT dt.doc_id) >= ?
        """
        params.extend([export_filter.min_frequency, export_filter.min_doc_count])

        rows = self._conn.execute(sql, params).fetchall()

        results: list[ExportRow] = []
        for r in rows:
            if not processor.level_scale.matches(r["level"], export_filter):
                continue
            entry = LexiconEntry(
                lang=export_filter.lang,
                term=r["word"],
                reading=r["reading"],
                definition=r["raw_definition"],
                level=r["level"],
                level_rank=r["level_rank"],
                in_dictionary=True,
            )
            formatted_def = processor.format_definition(
                entry, include_reading=export_filter.include_reading_in_definition
            )
            results.append(
                ExportRow(
                    word=r["word"],
                    definition=formatted_def,
                    reading=r["reading"],
                    level=r["level"],
                    level_rank=r["level_rank"],
                    term_type=r["term_type"],
                    total_frequency=int(r["total_frequency"]),
                    doc_count=int(r["doc_count"]),
                )
            )

        if export_filter.sort_by == "level_desc":
            results.sort(key=lambda x: (-x.level_rank, -x.total_frequency, x.word))
        elif export_filter.sort_by == "level_asc":
            results.sort(key=lambda x: (x.level_rank, -x.total_frequency, x.word))
        elif export_filter.sort_by == "alpha":
            results.sort(key=lambda x: x.word)
        else:  # frequency_desc
            results.sort(key=lambda x: (-x.total_frequency, -x.doc_count, -x.level_rank, x.word))

        if export_filter.limit is not None and export_filter.limit > 0:
            results = results[: export_filter.limit]

        return results

    def stats(self) -> dict[str, Any]:
        doc_rows = self._conn.execute(
            """
            SELECT lang, source_type, status, COUNT(*) AS cnt,
                   SUM(CASE WHEN processed_hash = content_hash AND status = 'ok' THEN 1 ELSE 0 END) AS processed_cnt
            FROM documents
            GROUP BY lang, source_type, status
            ORDER BY lang, source_type, status
            """
        ).fetchall()

        lex_rows = self._conn.execute(
            """
            SELECT lang, level, level_rank, COUNT(*) AS cnt
            FROM lexicon
            WHERE in_dictionary = 1
            GROUP BY lang, level, level_rank
            ORDER BY lang, level_rank
            """
        ).fetchall()

        term_type_rows = self._conn.execute(
            """
            SELECT dt.lang, dt.term_type, COUNT(DISTINCT dt.term) AS unique_terms
            FROM doc_terms dt
            JOIN lexicon l ON l.lang = dt.lang AND l.term = dt.term
            WHERE l.in_dictionary = 1
            GROUP BY dt.lang, dt.term_type
            ORDER BY dt.lang, dt.term_type
            """
        ).fetchall()

        return {
            "documents": [dict(r) for r in doc_rows],
            "lexicon_by_level": [dict(r) for r in lex_rows],
            "terms_by_type": [dict(r) for r in term_type_rows],
        }

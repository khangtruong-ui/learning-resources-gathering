"""SQLite persistence layer enabling two-stage cached ingestion, processing, and export."""

from __future__ import annotations

import json
import random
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
                name_signal_count INTEGER NOT NULL DEFAULT 0,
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
                is_proper_name INTEGER NOT NULL DEFAULT 0,
                metadata_json TEXT NOT NULL DEFAULT '{}',
                updated_at TEXT NOT NULL,
                PRIMARY KEY (lang, term)
            );

            CREATE INDEX IF NOT EXISTS idx_lexicon_lang_rank
                ON lexicon (lang, level_rank, in_dictionary);
            """
        )
        self._ensure_column("doc_terms", "name_signal_count", "INTEGER NOT NULL DEFAULT 0")
        self._ensure_column("lexicon", "is_proper_name", "INTEGER NOT NULL DEFAULT 0")
        self._conn.commit()

    def _ensure_column(self, table: str, column: str, definition: str) -> None:
        cols = {
            row["name"]
            for row in self._conn.execute(f"PRAGMA table_info({table})").fetchall()
        }
        if column not in cols:
            self._conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")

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
                    doc_id, lang, term, reading, term_type, pos, frequency,
                    sample_sentence, name_signal_count
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                        t.name_signal_count,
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
                    in_dictionary, is_proper_name, metadata_json, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(lang, term) DO UPDATE SET
                    reading = excluded.reading,
                    definition = excluded.definition,
                    level = excluded.level,
                    level_rank = excluded.level_rank,
                    in_dictionary = excluded.in_dictionary,
                    is_proper_name = excluded.is_proper_name,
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
                        1 if e.is_proper_name else 0,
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

        base_where = " AND ".join(where_clauses)

        # Compute per-term source-group concentration to distinguish character names from cross-corpus words
        group_rows = self._conn.execute(
            f"""
            SELECT dt.term, d.source_group, SUM(dt.frequency) AS group_freq
            FROM doc_terms dt
            JOIN documents d ON d.doc_id = dt.doc_id
            JOIN lexicon l ON l.lang = dt.lang AND l.term = dt.term
            WHERE {base_where}
            GROUP BY dt.term, d.source_group
            """,
            params,
        ).fetchall()
        max_group_freq_by_term: dict[str, int] = {}
        active_groups: set[str] = set()
        for gr in group_rows:
            active_groups.add(gr["source_group"])
            term_key = gr["term"]
            gf = int(gr["group_freq"])
            if gf > max_group_freq_by_term.get(term_key, 0):
                max_group_freq_by_term[term_key] = gf
        total_corpus_groups = len(active_groups)

        # Term type priority when a term appears with multiple types across documents
        sql = f"""
            SELECT
                l.term AS word,
                l.reading AS reading,
                l.definition AS raw_definition,
                l.level AS level,
                l.level_rank AS level_rank,
                l.is_proper_name AS is_proper_name,
                CASE
                    WHEN MAX(CASE dt.term_type WHEN 'phrase' THEN 3 WHEN 'compound' THEN 2 ELSE 1 END) = 3 THEN 'phrase'
                    WHEN MAX(CASE dt.term_type WHEN 'phrase' THEN 3 WHEN 'compound' THEN 2 ELSE 1 END) = 2 THEN 'compound'
                    ELSE 'word'
                END AS term_type,
                SUM(dt.frequency) AS total_frequency,
                COUNT(DISTINCT dt.doc_id) AS doc_count,
                COUNT(DISTINCT d.source_group) AS group_count,
                SUM(dt.name_signal_count) AS total_name_signals
            FROM doc_terms dt
            JOIN documents d ON d.doc_id = dt.doc_id
            JOIN lexicon l ON l.lang = dt.lang AND l.term = dt.term
            WHERE {base_where}
            GROUP BY l.term, l.reading, l.definition, l.level, l.level_rank, l.is_proper_name
            HAVING SUM(dt.frequency) >= ?
               AND COUNT(DISTINCT dt.doc_id) >= ?
               AND COUNT(DISTINCT d.source_group) >= ?
        """
        query_params = [
            *params,
            export_filter.min_frequency,
            export_filter.min_doc_count,
            export_filter.min_source_groups,
        ]

        rows = self._conn.execute(sql, query_params).fetchall()

        results: list[ExportRow] = []
        for r in rows:
            word = r["word"]
            if word in export_filter.exclude_words:
                continue
            if not processor.level_scale.matches(r["level"], export_filter):
                continue

            total_freq = int(r["total_frequency"])
            total_name_signals = int(r["total_name_signals"] or 0)
            is_proper_name = bool(r["is_proper_name"])
            max_group_freq = max_group_freq_by_term.get(word, total_freq)
            max_group_share = max_group_freq / max(total_freq, 1)

            if self._should_filter_as_name(
                word=word,
                level=r["level"],
                total_freq=total_freq,
                total_name_signals=total_name_signals,
                is_proper_name=is_proper_name,
                max_group_share=max_group_share,
                total_corpus_groups=total_corpus_groups,
                export_filter=export_filter,
                processor=processor,
            ):
                continue

            entry = LexiconEntry(
                lang=export_filter.lang,
                term=word,
                reading=r["reading"],
                definition=r["raw_definition"],
                level=r["level"],
                level_rank=r["level_rank"],
                in_dictionary=True,
                is_proper_name=is_proper_name,
            )
            formatted_def = processor.format_definition(
                entry,
                include_reading=export_filter.include_reading_in_definition,
                include_sino_vietnamese=export_filter.include_sino_vietnamese,
            )
            results.append(
                ExportRow(
                    word=word,
                    definition=formatted_def,
                    reading=r["reading"],
                    level=r["level"],
                    level_rank=r["level_rank"],
                    term_type=r["term_type"],
                    total_frequency=total_freq,
                    doc_count=int(r["doc_count"]),
                    raw_definition=r["raw_definition"],
                    extra_fields=processor.extra_export_fields(entry),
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

        if export_filter.shuffle:
            rng = random.Random(export_filter.shuffle_seed)
            rng.shuffle(results)

        return results

    @staticmethod
    def _should_filter_as_name(
        *,
        word: str,
        level: str,
        total_freq: int,
        total_name_signals: int,
        is_proper_name: bool,
        max_group_share: float,
        total_corpus_groups: int,
        export_filter: ExportFilter,
        processor: LanguageProcessor,
    ) -> bool:
        if not export_filter.filter_names or export_filter.name_filter_strength == "off":
            return False

        is_unlisted = processor.level_scale.parse(level).is_unlisted
        name_ratio = total_name_signals / max(total_freq, 1)
        strength = export_filter.name_filter_strength

        # Contextual honorific / person-name signals
        if (total_name_signals >= 2 and name_ratio >= 0.03) or (
            is_unlisted and total_name_signals >= 1 and name_ratio >= 0.50
        ):
            if not is_unlisted:
                if name_ratio >= 0.35:
                    return True
            else:
                if total_corpus_groups <= 1 or max_group_share >= 0.85 or name_ratio >= 0.35:
                    return True

        # JMnedict / dictionary proper-name overlap
        if is_proper_name:
            if total_name_signals >= 1 and (
                name_ratio >= 0.03 or total_corpus_groups <= 1 or max_group_share >= 0.90
            ):
                return True
            if total_corpus_groups >= 2 and max_group_share >= 0.90 and total_freq >= 10:
                return True
            if strength == "strict" and is_unlisted:
                return True

        # Single-source bursty katakana names without honorific hits (e.g. シード)
        if is_unlisted and total_corpus_groups >= 2 and processor.is_likely_proper_name_burst(word):
            if max_group_share >= 0.98 and total_freq >= 100:
                return True
            if strength == "strict" and max_group_share >= 0.95 and total_freq >= 30:
                return True

        if strength == "strict" and is_unlisted and total_name_signals >= 1 and name_ratio >= 0.02:
            return True

        return False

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

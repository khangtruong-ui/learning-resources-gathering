"""Typer CLI for vocab-gatherer."""

from __future__ import annotations

import random
import re
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from vocab_gatherer.core.cache import DEFAULT_CACHE_PATH, VocabCache
from vocab_gatherer.core.models import (
    ExportFilter,
    ExportRow,
    NameFilterStrength,
    SortOrder,
    TermType,
)
from vocab_gatherer.core.pipeline import VocabPipeline
from vocab_gatherer.core.registry import get_default_registry
from vocab_gatherer.exporters.csv_exporter import (
    HeaderlessCsvExporter,
    resolve_shard_target,
)
from vocab_gatherer.shared.sino_vietnamese import (
    get_sino_vietnamese_lookup,
    is_cjk_ideograph,
)

app = typer.Typer(
    name="vocab-gather",
    help="Gather and filter vocabulary from documents and YouTube with cached processing.",
    no_args_is_help=True,
)
console = Console()

SORT_ALIASES: dict[str, SortOrder] = {
    "freq": "frequency_desc",
    "frequency": "frequency_desc",
    "frequency_desc": "frequency_desc",
    "level": "level_desc",
    "level_desc": "level_desc",
    "level_asc": "level_asc",
    "alpha": "alpha",
}


def _split_csv_arg(value: str | None) -> list[str] | None:
    if not value:
        return None
    items = [item.strip() for item in value.split(",") if item.strip()]
    return items or None


def _parse_term_types(value: str | None) -> list[TermType] | None:
    raw = _split_csv_arg(value)
    if not raw:
        return None
    valid = {"word", "compound", "phrase"}
    out: list[TermType] = []
    for item in raw:
        low = item.lower()
        if low not in valid:
            raise typer.BadParameter(f"Invalid term type {item!r}. Choose from: word, compound, phrase")
        out.append(low)  # type: ignore[arg-type]
    return out


def _parse_name_filter(value: str) -> NameFilterStrength:
    low = value.strip().lower()
    if low not in {"off", "balanced", "strict"}:
        raise typer.BadParameter(
            f"Invalid --name-filter {value!r}. Choose from: off, balanced, strict"
        )
    return low  # type: ignore[return-value]


def _load_exclude_words(exclude: str | None, exclude_file: Path | None) -> set[str]:
    words: set[str] = set()
    if exclude:
        for item in exclude.split(","):
            cleaned = item.strip()
            if cleaned:
                words.add(cleaned)
    if exclude_file is not None:
        if not exclude_file.exists():
            raise typer.BadParameter(f"Stoplist file not found: {exclude_file}")
        for line in exclude_file.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if stripped and not stripped.startswith("#"):
                words.add(stripped)
    return words


@app.command("list-languages")
def list_languages() -> None:
    """List supported language codes, names, proficiency levels, and export formats."""
    registry = get_default_registry()
    table = Table(title="Supported Languages")
    table.add_column("Code", style="cyan")
    table.add_column("Name", style="green")
    table.add_column("Aliases")
    table.add_column("Proficiency Levels")
    table.add_column("Export Columns")
    table.add_column("Presets")

    for code, name, aliases in registry.list_languages():
        proc = registry.create_language_processor(code)
        levels = " < ".join(lvl.name for lvl in proc.level_scale.levels)
        cols = ", ".join(proc.supported_export_columns())
        presets = ", ".join(
            f"{k}=({','.join(v)})" for k, v in proc.export_presets().items()
        )
        table.add_row(code, name, ", ".join(aliases), levels, cols, presets)
    console.print(table)


@app.command()
def ingest(
    sources: list[str] = typer.Argument(..., help="Local files/folders or YouTube URLs."),
    lang: str = typer.Option("ja", "--lang", "-l", help="Target language code (e.g. ja)."),
    cache_db: Path = typer.Option(DEFAULT_CACHE_PATH, "--cache-db", help="SQLite cache path."),
    max_videos: int = typer.Option(15, "--max-videos", help="Max videos per YouTube channel/playlist."),
    youtube_delay: float = typer.Option(1.0, "--youtube-delay", help="Seconds between YouTube fetches."),
    youtube_ocr: bool = typer.Option(False, "--youtube-ocr", help="Enable opt-in video frame OCR."),
    ocr_interval: float = typer.Option(4.0, "--ocr-interval", help="Seconds between sampled OCR frames."),
    skip_kepub_duplicates: bool = typer.Option(True, "--skip-kepub/--include-kepub", help="Skip duplicate .kepub.epub files."),
    force_refetch: bool = typer.Option(False, "--force-refetch", help="Re-ingest even if cached."),
    retry_failed: bool = typer.Option(False, "--retry-failed", help="Retry previously failed URLs/files."),
) -> None:
    """Ingest raw text from local documents or YouTube into the SQLite cache."""
    registry = get_default_registry()
    with VocabCache(cache_db) as cache:
        pipeline = VocabPipeline(cache, registry)
        summary = pipeline.ingest(
            sources,
            lang,
            max_videos=max_videos,
            youtube_delay=youtube_delay,
            youtube_ocr=youtube_ocr,
            ocr_interval=ocr_interval,
            skip_kepub_duplicates=skip_kepub_duplicates,
            force_refetch=force_refetch,
            retry_failed=retry_failed,
            on_document=lambda doc_id, status: console.log(f"[{status}] {doc_id}"),
        )
    console.print(
        f"[bold green]Ingest complete:[/bold green] {summary.total_seen} updated "
        f"({summary.succeeded} ok, {summary.failed} failed)."
    )


@app.command()
def process(
    lang: str = typer.Option("ja", "--lang", "-l", help="Target language code (e.g. ja)."),
    cache_db: Path = typer.Option(DEFAULT_CACHE_PATH, "--cache-db", help="SQLite cache path."),
    force_reprocess: bool = typer.Option(False, "--force-reprocess", help="Re-tokenize cached documents."),
    refresh_lexicon: bool = typer.Option(False, "--refresh-lexicon", help="Recompute cached definitions & levels."),
    level_list: Optional[Path] = typer.Option(None, "--level-list", help="Optional custom TSV/CSV proficiency list."),
) -> None:
    """Tokenize cached documents, extract words/compounds/phrases, and enrich definitions."""
    registry = get_default_registry()
    with VocabCache(cache_db) as cache:
        pipeline = VocabPipeline(cache, registry)
        summary = pipeline.process(
            lang,
            force_reprocess=force_reprocess,
            refresh_lexicon=refresh_lexicon,
            custom_level_file=level_list,
            on_document=lambda doc_id, count: console.log(f"Processed {doc_id} ({count} terms)"),
        )
    console.print(
        f"[bold green]Process complete:[/bold green] {summary.documents_processed} docs, "
        f"{summary.term_records_written} term occurrences, {summary.lexicon_entries_added} new lexicon entries."
    )


@app.command()
def export(
    output: Path = typer.Option(Path("output/vocab.csv"), "--output", "-o", help="Output CSV path."),
    lang: str = typer.Option("ja", "--lang", "-l", help="Target language code."),
    cache_db: Path = typer.Option(DEFAULT_CACHE_PATH, "--cache-db", help="SQLite cache path."),
    min_level: Optional[str] = typer.Option("N2", "--min-level", help="Minimum proficiency level (e.g. N2, N1)."),
    max_level: Optional[str] = typer.Option(None, "--max-level", help="Maximum proficiency level."),
    levels: Optional[str] = typer.Option(None, "--levels", help="Explicit comma-separated levels (e.g. N2,N1)."),
    strict_levels: bool = typer.Option(False, "--strict-levels", help="Exclude unlisted/BEYOND_N1 terms when using --min-level."),
    min_freq: int = typer.Option(1, "--min-freq", help="Minimum total occurrence count."),
    min_docs: int = typer.Option(1, "--min-docs", help="Minimum distinct source documents."),
    min_groups: int = typer.Option(1, "--min-groups", help="Minimum distinct source folders/channels."),
    term_types: Optional[str] = typer.Option(None, "--term-types", help="Comma-separated: word,compound,phrase."),
    source_types: Optional[str] = typer.Option(None, "--source-types", help="Comma-separated: epub,youtube,txt,..."),
    source_groups: Optional[str] = typer.Option(None, "--source-groups", help="Comma-separated source folder/channel names."),
    filter_names: bool = typer.Option(True, "--filter-names/--no-filter-names", help="Filter likely character/person names."),
    name_filter: str = typer.Option("balanced", "--name-filter", help="Name filter strength: off, balanced, strict."),
    exclude: Optional[str] = typer.Option(None, "--exclude", help="Comma-separated words to exclude."),
    exclude_words: Optional[Path] = typer.Option(None, "--exclude-words", help="Path to newline-separated stoplist file."),
    columns: Optional[str] = typer.Option(None, "--columns", help="Comma-separated CSV columns (e.g. romaji,kanji,meaning)."),
    preset: Optional[str] = typer.Option(None, "--preset", help="Named column preset (e.g. default, romaji, romaji-only)."),
    header: bool = typer.Option(False, "--header/--no-header", help="Include header row in CSV output."),
    shard_size: int = typer.Option(2000, "--shard-size", help="Max rows per CSV shard inside an output folder (0 disables sharding)."),
    shuffle: bool = typer.Option(False, "--shuffle/--no-shuffle", help="Shuffle exported rows before writing/sharding."),
    seed: Optional[int] = typer.Option(None, "--seed", help="Optional RNG seed for reproducible --shuffle."),
    limit: Optional[int] = typer.Option(None, "--limit", help="Maximum number of exported rows."),
    sort: str = typer.Option("freq", "--sort", help="Sort order: freq, level, level_asc, alpha."),
    no_reading: bool = typer.Option(False, "--no-reading", help="Omit [reading] prefix in definitions."),
    sino_vn: bool = typer.Option(True, "--sino-vn/--no-sino-vn", help="Include (SINO VN) reading in definitions."),
    bom: bool = typer.Option(False, "--bom", help="Write UTF-8 BOM for Excel."),
) -> None:
    """Export filtered vocabulary from cache to CSV (2000-row sharded folders by default)."""
    sort_key = sort.strip().lower()
    if sort_key not in SORT_ALIASES:
        raise typer.BadParameter(f"Invalid --sort {sort!r}. Choose from: freq, level, level_asc, alpha")

    strength = _parse_name_filter(name_filter)
    excluded = _load_exclude_words(exclude, exclude_words)
    parsed_columns = _split_csv_arg(columns)
    effective_shard_size = shard_size if shard_size > 0 else None

    registry = get_default_registry()
    export_filter = ExportFilter(
        lang=lang,
        min_level=min_level,
        max_level=max_level,
        levels=_split_csv_arg(levels),
        include_unlisted=not strict_levels,
        min_frequency=min_freq,
        min_doc_count=min_docs,
        min_source_groups=min_groups,
        term_types=_parse_term_types(term_types),
        source_types=_split_csv_arg(source_types),
        source_groups=_split_csv_arg(source_groups),
        filter_names=filter_names,
        name_filter_strength=strength,
        exclude_words=excluded,
        limit=limit,
        sort_by=SORT_ALIASES[sort_key],
        shuffle=shuffle,
        shuffle_seed=seed,
        include_reading_in_definition=not no_reading,
        include_sino_vietnamese=sino_vn,
    )

    try:
        with VocabCache(cache_db) as cache:
            pipeline = VocabPipeline(cache, registry)
            count = pipeline.export(
                export_filter,
                output,
                exporter_name="csv",
                preset=preset,
                columns=parsed_columns,
                include_header=header,
                shard_size=effective_shard_size,
                bom=bom,
            )
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc

    if effective_shard_size is not None:
        shard_dir, prefix = resolve_shard_target(output)
        shards = (count + effective_shard_size - 1) // effective_shard_size if count else 0
        console.print(
            f"[bold green]Exported {count} rows[/bold green] across {shards} shard(s) in {shard_dir}/{prefix}_*.csv"
        )
    else:
        console.print(f"[bold green]Exported {count} rows[/bold green] to {output}")


@app.command()
def run(
    sources: list[str] = typer.Argument(..., help="Local files/folders or YouTube URLs."),
    output: Path = typer.Option(Path("output/vocab.csv"), "--output", "-o", help="Output CSV path."),
    lang: str = typer.Option("ja", "--lang", "-l", help="Target language code."),
    cache_db: Path = typer.Option(DEFAULT_CACHE_PATH, "--cache-db", help="SQLite cache path."),
    min_level: Optional[str] = typer.Option("N2", "--min-level", help="Minimum proficiency level (e.g. N2, N1)."),
    max_level: Optional[str] = typer.Option(None, "--max-level", help="Maximum proficiency level."),
    levels: Optional[str] = typer.Option(None, "--levels", help="Explicit comma-separated levels."),
    strict_levels: bool = typer.Option(False, "--strict-levels", help="Exclude unlisted/BEYOND_N1 terms."),
    min_freq: int = typer.Option(1, "--min-freq", help="Minimum total occurrence count."),
    min_docs: int = typer.Option(1, "--min-docs", help="Minimum distinct source documents."),
    min_groups: int = typer.Option(1, "--min-groups", help="Minimum distinct source folders/channels."),
    term_types: Optional[str] = typer.Option(None, "--term-types", help="Comma-separated: word,compound,phrase."),
    filter_names: bool = typer.Option(True, "--filter-names/--no-filter-names", help="Filter likely character/person names."),
    name_filter: str = typer.Option("balanced", "--name-filter", help="Name filter strength: off, balanced, strict."),
    exclude: Optional[str] = typer.Option(None, "--exclude", help="Comma-separated words to exclude."),
    exclude_words: Optional[Path] = typer.Option(None, "--exclude-words", help="Path to newline-separated stoplist file."),
    columns: Optional[str] = typer.Option(None, "--columns", help="Comma-separated CSV columns (e.g. romaji,kanji,meaning)."),
    preset: Optional[str] = typer.Option(None, "--preset", help="Named column preset (e.g. default, romaji, romaji-only)."),
    header: bool = typer.Option(False, "--header/--no-header", help="Include header row in CSV output."),
    shard_size: int = typer.Option(2000, "--shard-size", help="Max rows per CSV shard inside an output folder (0 disables sharding)."),
    shuffle: bool = typer.Option(False, "--shuffle/--no-shuffle", help="Shuffle exported rows before writing/sharding."),
    seed: Optional[int] = typer.Option(None, "--seed", help="Optional RNG seed for reproducible --shuffle."),
    limit: Optional[int] = typer.Option(None, "--limit", help="Maximum number of exported rows."),
    sort: str = typer.Option("freq", "--sort", help="Sort order: freq, level, level_asc, alpha."),
    no_reading: bool = typer.Option(False, "--no-reading", help="Omit [reading] prefix in definitions."),
    sino_vn: bool = typer.Option(True, "--sino-vn/--no-sino-vn", help="Include (SINO VN) reading in definitions."),
    max_videos: int = typer.Option(15, "--max-videos", help="Max videos per YouTube channel/playlist."),
    youtube_delay: float = typer.Option(1.0, "--youtube-delay", help="Seconds between YouTube fetches."),
    youtube_ocr: bool = typer.Option(False, "--youtube-ocr", help="Enable opt-in video frame OCR."),
    force_refetch: bool = typer.Option(False, "--force-refetch", help="Re-ingest even if cached."),
    force_reprocess: bool = typer.Option(False, "--force-reprocess", help="Re-tokenize cached documents."),
    level_list: Optional[Path] = typer.Option(None, "--level-list", help="Optional custom TSV/CSV proficiency list."),
) -> None:
    """One-shot cached workflow: ingest -> process -> export."""
    ingest(
        sources=sources,
        lang=lang,
        cache_db=cache_db,
        max_videos=max_videos,
        youtube_delay=youtube_delay,
        youtube_ocr=youtube_ocr,
        ocr_interval=4.0,
        skip_kepub_duplicates=True,
        force_refetch=force_refetch,
        retry_failed=False,
    )
    process(
        lang=lang,
        cache_db=cache_db,
        force_reprocess=force_reprocess,
        refresh_lexicon=False,
        level_list=level_list,
    )
    export(
        output=output,
        lang=lang,
        cache_db=cache_db,
        min_level=min_level,
        max_level=max_level,
        levels=levels,
        strict_levels=strict_levels,
        min_freq=min_freq,
        min_docs=min_docs,
        min_groups=min_groups,
        term_types=term_types,
        source_types=None,
        source_groups=None,
        filter_names=filter_names,
        name_filter=name_filter,
        exclude=exclude,
        exclude_words=exclude_words,
        columns=columns,
        preset=preset,
        header=header,
        shard_size=shard_size,
        shuffle=shuffle,
        seed=seed,
        limit=limit,
        sort=sort,
        no_reading=no_reading,
        sino_vn=sino_vn,
        bom=False,
    )


def _parse_two_col_cjk_csv(input_csv: Path) -> list[tuple[str, str]]:
    """Parse a 2-column CJK CSV tolerating unquoted commas and wrapped continuation lines."""
    raw_lines = input_csv.read_text(encoding="utf-8-sig").splitlines()
    records: list[list[str]] = []
    for line in raw_lines:
        s = line.strip()
        if not s:
            continue
        if "," in s:
            head, rest = s.split(",", 1)
            head_clean = head.strip().strip('"').strip()
            # Start a new record when column 1 begins with a CJK ideograph (or non-continuation token)
            starts_with_cjk = bool(head_clean) and is_cjk_ideograph(head_clean[0])
            looks_like_continuation = bool(
                records
                and not starts_with_cjk
                and (s.startswith("(") or head_clean[:1].islower())
            )
            if head_clean and not looks_like_continuation:
                rest_clean = rest.strip()
                if len(rest_clean) >= 2 and rest_clean[0] == '"' and rest_clean[-1] == '"':
                    rest_clean = rest_clean[1:-1].replace('""', '"')
                records.append([head_clean, rest_clean.strip()])
                continue

        if records:
            extra = s.strip('"').strip()
            if extra:
                records[-1][1] = f"{records[-1][1]} {extra}".strip()

    return [(w, d) for w, d in records if w and d]


@app.command("enrich-csv")
def enrich_csv(
    input_csv: Path = typer.Argument(..., help="Existing 2-column CJK CSV to enrich with Sino-Vietnamese."),
    output: Path = typer.Option(..., "--output", "-o", help="Output CSV path or shard folder."),
    shard_size: int = typer.Option(2000, "--shard-size", help="Max rows per CSV shard inside an output folder (0 disables sharding)."),
    shuffle: bool = typer.Option(False, "--shuffle/--no-shuffle", help="Shuffle rows before writing/sharding."),
    seed: Optional[int] = typer.Option(None, "--seed", help="Optional RNG seed for reproducible --shuffle."),
    delete_input: bool = typer.Option(False, "--delete-input", help="Delete the input CSV after successful export."),
    bom: bool = typer.Option(False, "--bom", help="Write UTF-8 BOM for Excel."),
) -> None:
    """Enrich an existing 2-column CJK CSV by adding Sino-Vietnamese readings to column 2."""
    if not input_csv.exists():
        raise typer.BadParameter(f"Input CSV not found: {input_csv}")

    pairs = _parse_two_col_cjk_csv(input_csv)
    sv_lookup = get_sino_vietnamese_lookup()
    sv_prefix_re = re.compile(r"^\([A-ZÀ-Ỹ\s]+\)\s+")

    export_rows: list[ExportRow] = []
    for word, definition in pairs:
        clean_def = " ".join(definition.split())
        sv = sv_lookup.lookup_word(word, pinyin_hint=clean_def)
        if sv and not sv_prefix_re.match(clean_def):
            enriched_def = f"({sv}) {clean_def}"
        else:
            enriched_def = clean_def
        export_rows.append(
            ExportRow(
                word=word,
                definition=enriched_def,
                reading="",
                level="",
                level_rank=0,
                term_type="word",
                total_frequency=1,
                doc_count=1,
                raw_definition=enriched_def,
            )
        )

    if shuffle:
        random.Random(seed).shuffle(export_rows)

    effective_shard_size = shard_size if shard_size > 0 else None
    exporter = HeaderlessCsvExporter()
    count = exporter.export(
        export_rows,
        output,
        columns=("word", "definition"),
        shard_size=effective_shard_size,
        bom=bom,
    )

    if effective_shard_size is not None:
        shard_dir, prefix = resolve_shard_target(output)
        shards = (count + effective_shard_size - 1) // effective_shard_size if count else 0
        console.print(
            f"[bold green]Enriched {count} rows[/bold green] across {shards} shard(s) in {shard_dir}/{prefix}_*.csv"
        )
    else:
        console.print(f"[bold green]Enriched {count} rows[/bold green] to {output}")

    if delete_input and count > 0:
        input_csv.unlink()
        console.print(f"Deleted original file: {input_csv}")


@app.command()
def stats(
    cache_db: Path = typer.Option(DEFAULT_CACHE_PATH, "--cache-db", help="SQLite cache path."),
) -> None:
    """Display summary statistics for the local SQLite cache."""
    if not cache_db.exists():
        console.print(f"[yellow]No cache database found at {cache_db}[/yellow]")
        raise typer.Exit(code=0)

    with VocabCache(cache_db) as cache:
        data = cache.stats()

    doc_table = Table(title="Cached Documents")
    doc_table.add_column("Lang", style="cyan")
    doc_table.add_column("Source Type")
    doc_table.add_column("Status")
    doc_table.add_column("Docs", justify="right")
    doc_table.add_column("Processed", justify="right")
    for row in data["documents"]:
        doc_table.add_row(
            row["lang"],
            row["source_type"],
            row["status"],
            str(row["cnt"]),
            str(row["processed_cnt"]),
        )
    console.print(doc_table)

    lex_table = Table(title="Lexicon Terms by Level")
    lex_table.add_column("Lang", style="cyan")
    lex_table.add_column("Level", style="green")
    lex_table.add_column("Unique Terms", justify="right")
    for row in data["lexicon_by_level"]:
        lex_table.add_row(row["lang"], row["level"], str(row["cnt"]))
    console.print(lex_table)

    type_table = Table(title="Extracted Terms by Type")
    type_table.add_column("Lang", style="cyan")
    type_table.add_column("Type", style="magenta")
    type_table.add_column("Unique Terms", justify="right")
    for row in data["terms_by_type"]:
        type_table.add_row(row["lang"], row["term_type"], str(row["unique_terms"]))
    console.print(type_table)


if __name__ == "__main__":
    app()

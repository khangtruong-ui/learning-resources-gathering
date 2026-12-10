# learning-resources-gathering (`vocab-gather`)

An extensible, multi-language vocabulary gathering pipeline that extracts words, compound words, and multi-word phrases from local documents and YouTube channels/videos, caches raw texts and dictionary enrichments in SQLite, and exports **headerless 2-column CSVs** (`word,definition`) filtered by customizable proficiency levels.

Currently ships with **Japanese (`ja`)** (JLPT `N5`–`N1` + `BEYOND_N1` via SudachiPy + offline JMdict), and is architected around clean plugin interfaces so new languages (Chinese/HSK, Korean/TOPIK, German/CEFR, etc.) and new sources can be added without modifying the core pipeline or cache.

---

## Architecture & Extensibility

```
src/vocab_gatherer/
├── core/
│   ├── models.py        # Domain models: LevelScale, SourceDocument, ExtractedTerm, LexiconEntry, ExportFilter
│   ├── interfaces.py    # ABCs: SourceIngestor, LanguageProcessor, VocabExporter
│   ├── registry.py      # Plugin registry decoupling CLI/pipeline from implementations
│   ├── cache.py         # SQLite two-stage cache (documents, doc_terms, lexicon)
│   └── pipeline.py      # Orchestrates ingest -> process -> export
├── sources/
│   ├── epub_reader.py   # EPUB/KEPUB parser (reads OPF spine order & strips <rt>/<rp> ruby furigana)
│   ├── text_reader.py   # .txt, .md, .srt, .vtt, .pdf, .docx
│   ├── local_folder.py  # Recursive directory/file ingestor with KEPUB deduplication & mtime/size skip
│   └── youtube.py       # Channel/playlist/video ingestor (transcripts, descriptions, optional frame OCR)
├── languages/
│   ├── base.py
│   └── japanese/
│       ├── dictionary.py # Offline JMdict index (via jamdict-data)
│       ├── jlpt.py       # Bundled N5-N1 classifier + JMdict variant cross-referencing
│       ├── tokenizer.py  # SudachiPy Mode B/C words/compounds + conjugated n-gram phrase matcher
│       ├── processor.py  # JapaneseProcessor implementing LanguageProcessor
│       └── data/         # jlpt_vocab.tsv + ATTRIBUTION.md
├── exporters/
│   └── csv_exporter.py  # Headerless 2-column CSV exporter (word, definition)
└── cli.py               # Typer + Rich CLI (`vocab-gather`)
```

### How to Add a New Language

1. Create `src/vocab_gatherer/languages/<lang>/processor.py` implementing `LanguageProcessor`:
   - Define `code`, `aliases`, `name`, and `level_scale = LevelScale([...])` (e.g., `HSK1`..`HSK6` or `A1`..`C2`).
   - Implement `extract_terms(text)` returning `ExtractedTerm` items (`word`, `compound`, `phrase`).
   - Implement `lookup_and_classify(term, reading="")` returning a `LexiconEntry`.
2. Register the factory in `src/vocab_gatherer/core/registry.py` via `registry.register_language(...)`.
3. Core caching, multi-level filtering, CLI flags, and CSV export automatically work for the new language.

### How to Add a New Source

1. Subclass `SourceIngestor` in `src/vocab_gatherer/sources/` (`can_handle(target)` and `ingest(target, lang, cache, **options)`).
2. Register it in `get_default_registry()`.

---

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[all,dev]"
```

Optional extras:
- `.[ja]` — Japanese morphology & dictionary (`sudachipy`, `sudachidict-core`, `jamdict-data`)
- `.[youtube]` — YouTube transcripts & channel enumeration (`youtube-transcript-api`, `yt-dlp`)
- `.[docs]` — PDF & DOCX extraction (`pypdf`, `python-docx`)
- `.[ocr]` — Opt-in video frame OCR (`opencv-python-headless`, `rapidocr-onnxruntime`)

---

## Usage (Two-Stage Cached Workflow)

Processing happens **once** and is persisted in `.cache/vocab_cache.sqlite`. You can then re-export at any proficiency level, frequency threshold, or term type instantaneously without re-scraping or re-tokenizing.

### 1. Ingest sources into the cache

```bash
# Local folder of EPUBs / TXT / MD / SRT / VTT / PDF / DOCX
vocab-gather ingest --lang ja ./jap

# YouTube channel, playlist, or video (cautious rate-limited transcript + description extraction)
vocab-gather ingest --lang ja "https://www.youtube.com/@nihongo_kiki_hajime/videos" --max-videos 10 --youtube-delay 1.5
```

> **Note on YouTube & OCR:** YouTube may rate-limit or block automated requests depending on your IP. Failed videos are recorded cleanly in the cache (`status="failed"`) without halting the run and can be retried later with `--retry-failed`. If a channel displays burned-in scripts on screen without usable captions, pass `--youtube-ocr` (requires `pip install -e ".[ocr]"`).

### 2. Process & enrich cached texts

```bash
vocab-gather process --lang ja
# Optional: supply custom TSV/CSV level overrides (columns: expression, reading, level, meaning)
vocab-gather process --lang ja --level-list my_levels.tsv
```

### 3. Export with customizable level filters, sharding & shuffling (instant from cache)

By default, `export` splits results into **2,000-row CSV shards** inside an output folder (`--shard-size 2000`; pass `--shard-size 0` to write a single file). Use `--shuffle` (and optional `--seed`) to randomize rows across shards:

```bash
# N2 and above (N2, N1, and BEYOND_N1 dictionary words), shuffled into 2,000-row shards
vocab-gather export --lang ja --min-level N2 --min-freq 2 --shuffle --seed 42 --shard-size 2000 --output output/japanese_n2_plus

# N1 and above (N1 + BEYOND_N1), shuffled into 2,000-row shards with name filtering
vocab-gather export --lang ja --min-level N1 --min-freq 2 --shuffle --seed 42 --shard-size 2000 --output output/japanese_n1_plus

# Strict N1 only (excludes BEYOND_N1), single-file CSV (--shard-size 0)
vocab-gather export --lang ja --min-level N1 --strict-levels --shard-size 0 --output output/japanese_n1_only.csv

# Only idioms/phrases and compounds at N2+
vocab-gather export --lang ja --min-level N2 --term-types phrase,compound --output output/japanese_phrases

# Only YouTube-sourced terms
vocab-gather export --lang ja --min-level N2 --source-types youtube --output output/youtube_n2_plus
```

#### Proper Name Filtering

By default (`--filter-names --name-filter balanced`), likely character and person names (detected via contextual honorifics, JMnedict person-name forms, and single-source bursts) are filtered out at export time from the cache:

```bash
# Strict name filtering (drops any unlisted JMnedict person-name overlaps)
vocab-gather export --lang ja --min-level N2 --name-filter strict -o output/vocab.csv

# Disable name filtering or require cross-source appearance + manual stoplist
vocab-gather export --lang ja --min-level N2 --no-filter-names -o output/vocab_all.csv
vocab-gather export --lang ja --min-level N2 --min-groups 2 --exclude "シード,アクア" --exclude-words stoplist.txt -o output/vocab.csv
```

#### Japanese Romaji & Optional-Kanji Formats

Export Japanese vocabulary with Modified Hepburn `romaji`, optional `kanji` (empty when the word is kana-only), and `meaning`:

```bash
# 3 headerless columns: romaji, kanji (blank if kana-only), meaning
vocab-gather export --lang ja --min-level N1 --strict-levels --preset romaji -o output/japanese_n1_romaji.csv

# 2 headerless columns: romaji, meaning
vocab-gather export --lang ja --min-level N1 --preset romaji-only -o output/japanese_n1_romaji_only.csv

# Custom column selection and optional header row
vocab-gather export --lang ja --min-level N2 --columns romaji,kana,kanji,meaning --header -o output/custom.csv
```

### One-shot convenience & diagnostics

```bash
vocab-gather run --lang ja ./jap --min-level N2 --output output/vocab.csv
vocab-gather stats
vocab-gather list-languages
```

---

## Output CSV Format

By default, the exported CSV has **no header row** and strictly **2 columns**:

1. **Column 1:** Scraped word, compound word, or dictionary-normalized phrase
2. **Column 2:** `[reading] English glosses` (or glosses only when kana-only or `--no-reading` is passed)

Example rows (default 2-column format):
```csv
魔法,[まほう] magic; witchcraft; sorcery; spell
スイッチが入る,[スイッチがはいる] to (suddenly) get into a specific mood; to get switched on
夏季休暇,[かききゅうか] summer vacation
```

Example rows (`--preset romaji` -> `romaji,kanji,meaning`, headerless with optional kanji):
```csv
yashiki,屋敷,residence; estate; grounds; premises; mansion
megumi,,blessing; grace
shinario,,script; screenplay; scenario
```

---

## Sample Outputs Included

Shuffled 2,000-row sharded exports (with proper-name filtering enabled) generated from local Japanese light novels and 20 videos from `@nihongo_kiki_hajime`:
- [`output/japanese_n2_plus/`](output/japanese_n2_plus/) (`9` shards, `16,940` rows)
- [`output/japanese_n1_plus/`](output/japanese_n1_plus/) (`8` shards, `15,653` rows)
- [`output/japanese_n1_only/`](output/japanese_n1_only/) (`2` shards, `2,346` rows)
- [`output/japanese_n1_romaji/`](output/japanese_n1_romaji/) (`2` shards, `2,346` rows, `romaji,kanji,meaning`)

---

## Testing

```bash
pytest -v
```

---

## Attribution

- **JMdict / EDICT2**: Bundled offline via `jamdict-data` (EDRDG, CC BY-SA 4.0).
- **SudachiDict**: Morphological dictionary via `sudachidict-core` (Apache 2.0).
- **JLPT Vocabulary Lists**: Derived from [open-anki-jlpt-decks](https://github.com/jamsinclair/open-anki-jlpt-decks) (MIT License).

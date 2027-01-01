# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]
### Added

- **Optional re-read of scanned tables.** On a scanned page the table add-on
  could only return the text the scanner's OCR left behind, and on old scans
  its numbers are often wrong. Set `[tables] reread = true` (or
  `PDF_MCP_TABLE_REREAD=1`) with the table add-on on, and `pdf_read_pages`
  reads each numeric cell again from the page image. Each add-on table on a
  scanned page gains `reread`: the re-read grid, and a status per cell
  (`confirmed`, `unconfirmed` or `none`). `header` and `rows` keep the stored
  text, so nothing you already read changes. A confirmed value can still be
  wrong, and unconfirmed values should be checked against the page. Scans
  with no text layer get their tables from the re-read alone. Numbers only,
  off by default, and cached per page. `pdf-mcp-warm --table-models` now
  fetches the two reader models (about 28 MB) as well
  ([#117](https://github.com/jztan/pdf-mcp/issues/117)).

## [3.10.2] - 2027-01-02
### Security

- **Corpus tools no longer reveal PDF names that your `[paths]` rules deny.**
  `pdf_corpus_overview`, `pdf_corpus_warm` and `pdf_corpus_search` could be
  pointed at a directory outside the allow list and returned the full paths
  of the PDFs in it. File contents were never exposed. A directory outside
  the allow list is now refused before it is read, with the same error
  whether or not it exists. PDFs denied inside a directory you may read are
  reported as a count, without names. If you passed the parent of an allowed
  directory, pass the allowed directory itself (GHSA-qx7r-85g7-6pqj).

### Contributors

- @RoshiniMlakshmana: reported the corpus tools naming PDFs outside the `[paths]` allow list (GHSA-qx7r-85g7-6pqj)

## [3.10.1] - 2026-12-26
### Fixed

- **Remote embedding responses with duplicate, out-of-range, or non-finite values are now rejected.**
  Duplicate or out-of-range `index` values now raise `RemoteEmbeddingError`; before, they could silently misalign cached vectors. Empty and non-finite (`NaN`/`inf`) vectors raise it too. A server that returns `index: 0` for every item is now rejected even when its vectors are in order, which used to work: each item needs its own `index`, starting at 0. Numeric `Retry-After` delays on retryable responses also ignore non-finite values and are capped at 60 seconds ([#115](https://github.com/jztan/pdf-mcp/pull/115)).

### Security

- **pdf-mcp now requires pypdf 7.2.0 or later** (was 6.21.4). Earlier
  versions can use excessive memory parsing a crafted CMap
  (CVE-2026-150312), and pdf-mcp reads page content streams through pypdf.
- Bumped transitive `docutils` 0.22.4 → 0.23.2 (CVE-2026-144963,
  CVE-2026-144966; reached via `fastmcp`). pdf-mcp never renders
  reStructuredText, so the affected writers were not reachable.
  Lockfile-only; the Claude Desktop bundle installs the locked versions.

### Contributors

- @TheCaptainUniverse: strict validation of remote embedding responses and a guard on non-finite `Retry-After` delays ([#115](https://github.com/jztan/pdf-mcp/pull/115))

## [3.10.0] - 2026-12-20
### Added

- **A drop folder for files from another machine.** When an agent elsewhere
  (for example a cloud Claude session through a remote-devices connector)
  drives pdf-mcp on your machine, a PDF uploaded to its chat now has
  somewhere to go: `server_info` names a folder on this machine
  (`documents.inbox`, default `~/pdf-mcp-inbox`, set with `[paths] inbox` or
  `PDF_MCP_INBOX`), and the "PDF file not found" hint names it too. It never
  widens access: it is off over HTTP and whenever your `[paths]` rules would
  refuse it ([#111](https://github.com/jztan/pdf-mcp/issues/111)).
  Over `pdf-mcp-http` the same error says paths resolve on the server and
  names the folders it can read, plus the `https://` URL route
  ([#112](https://github.com/jztan/pdf-mcp/issues/112)).

- **Optional table add-on for tables without ruling lines.** Most tables in
  annual reports and 10-K filings have no ruling lines, and the built-in
  finder misses them. Install `pdf-mcp[tables]` and set
  `[tables] layout_model = true` (or `PDF_MCP_TABLE_MODEL=1`), and
  `pdf_read_pages` adds the tables two small layout models find, each with
  its rows and resolved column headers. On born-digital pages every printed
  line of a table lands in exactly one row, so a value never shows up under
  another row's label. On a scan, a slightly tilted line can come back as
  two partial rows. `pdf_search` table context uses them too. The models (about 290 MB) download on first use and are checked
  against pinned SHA-256 digests; `pdf-mcp-warm --table-models` fetches them
  ahead of time. `server_info` reports whether the add-on is on and whether
  its models are downloaded (`features.extraction.table_addon`). Off by
  default, and with it off nothing changes. See
  THIRD_PARTY_NOTICES.md for the model licences (Apache-2.0 and MIT).

## [3.9.0] - 2026-12-12
### Fixed

- **Keyword search on Hindi and other Indic scripts finds the right words.**
  The keyword index split words at every vowel sign, so a search for `की`
  also matched pages that only had `के` or `का`, and a word inside text that
  lost its spaces in the PDF (common with Devanagari) was often missed.
  Indic text now goes through the same syllable-level index Chinese,
  Japanese and Korean use: a page matches when it contains the word as
  written.
- **Arabic and Hebrew keyword search ignores vowel marks.** A search for
  `قال` now finds `قَالَ`, and the reverse, and Hebrew with and without
  points match each other. Excerpts and section titles still show the text
  exactly as it is in the PDF.
- Existing caches pick this up on the first start after upgrading: the
  keyword index is rebuilt from the cached text (about a third of a second
  for 5,000 pages), with no re-extraction and no re-embedding. A rebuild cut
  short resumes on the next start.
- **Chinese, Japanese, Korean and Indic queries in `pdf_corpus_search` no
  longer take seconds.** On a 3,000-page English folder, a short Japanese
  query spent about 3.5 seconds in the keyword step of the default mode and
  7 seconds in `mode="keyword"`, more than every other query put together.
  It now takes about a tenth of a second in either mode, with the same
  results: documents that contain no such text are skipped instead of
  re-indexed for every query.

## [3.8.3] - 2026-12-05
### Security

- **pdf-mcp now requires filelock 4.3.0 or later** (was 4.2.1). filelock,
  which the embedding model download uses for its cache locks, published
  30 security advisories against versions below 4.3.0 (5 moderate, 25
  low). Most let another local user who can write to the lock directory
  make two processes hold one lock, stall a lock wait, or make filelock
  change or delete files it should not touch.
  Upgrading pulls in the fixed version; nothing else changes.

## [3.8.2] - 2026-12-05
### Fixed

- **A hung Tesseract no longer freezes the server.** OCR of a single page
  (`pdf_read_pages` with `ocr=True` on one page) ran Tesseract with no time
  limit while holding the server's PDF lock, so a page that sent Tesseract
  into an endless loop blocked every later tool call until the server was
  restarted. Every Tesseract run is now stopped after 10 minutes, the same
  limit multi-page OCR already had, and that page comes back as
  `source: "ocr_failed"` (not cached, so a later call retries it)
  ([#107](https://github.com/jztan/pdf-mcp/issues/107)).
- **The remote embedding backend now handles long pages.** With
  `[embedding] backend = "openai"`, text longer than 512 tokens was sent
  to the endpoint as is, and servers such as llama-server reject it, so
  indexing failed on any document with a long page (no semantic index at
  all on a set of SEC 10-K filings). pdf-mcp now cleans each text the
  way the local model does (some PDFs extract with stray control
  characters, which servers split words on) and cuts it to the same 512
  tokens the local model embeds, so remote and local vectors still match
  ([#108](https://github.com/jztan/pdf-mcp/issues/108)).

### Security

- **The zero-install OCR fallback now uses Tesseract 5.5.5** (was 5.5.2).
  Tesseract 5.5.3 to 5.5.5 fix 29 security advisories, including memory
  errors and endless loops on crafted images in its layout analysis,
  which a scanned page of an untrusted PDF can reach. This affects only
  bundle installs that fetched pdf-mcp's portable Tesseract; a Tesseract
  you installed yourself is used as before. The new copy downloads on the
  first OCR call after upgrading, and OCR output on the test scans is
  unchanged word for word.

## [3.8.1] - 2026-11-28
### Fixed

- **`pdf_corpus_search` ranks image-cover PDFs at the document level.**
  Hybrid mode (`mode="auto"`) profiled each PDF from page 1 only, so a
  PDF whose first page has no text (a scanned or image cover) got no
  `doc_score` and lost the document-level boost. It now profiles from the
  first page with text, and `doc_score` is `null` when the document has
  no text on any page or has not been profiled yet. A cached profile is rebuilt on the next hybrid
  search or embedding warm when OCR later adds text to an earlier page;
  existing caches upgrade in place with no re-extraction.

## [3.8.0] - 2026-11-14
### Added

- **`pdf_corpus_warm` OCRs scanned folders.** Pages with no text but an
  image are OCR'd in the server between calls (`ocr="auto"`, the default,
  when Tesseract is available; `ocr_lang` picks the language), and
  `warm_complete` stays false until they are done. Before, a folder of
  scans warmed to zero characters, reported `warm_complete: true`, and
  every corpus search came back empty. A new `ocr` field reports
  progress, or why OCR could not run; `ocr="on"` makes missing Tesseract
  an error and `ocr="off"` keeps the old behaviour
  ([#103](https://github.com/jztan/pdf-mcp/issues/103))

### Changed

- **`low_confidence` now fires when nothing matches.** The semantic cosine
  floor behind `low_confidence` and `all_results_low_confidence` rises from
  0.5 to 0.65, measured for the default `BAAI/bge-small-en-v1.5`. At 0.5
  almost every hit scored above it, gibberish included. At 0.65 off-topic,
  gibberish and wrong-folder queries are mostly flagged while answerable ones
  almost never are. `all_results_low_confidence: true` usually means the
  documents do not cover the query; the per-hit flag still cannot tell a
  right hit from a wrong one
  ([#101](https://github.com/jztan/pdf-mcp/issues/101))

### Fixed

- **`pdf_search` auto mode no longer trusts a page for holding one common
  word.** When no page held every query term, pages found by the any-term
  retry counted as keyword hits and were never flagged `low_confidence`, so
  an off-topic question nearly always looked confident. They now count as no
  match, as they already did in `pdf_corpus_search`. Ranking is unchanged
  ([#101](https://github.com/jztan/pdf-mcp/issues/101))

### Security

- Bumped transitive `dnspython` 2.9.0 → 2.9.2 (CVE-2026-128089; reached
  via `pydantic[email]`) and `opentelemetry-api` 1.45.1 → 1.45.2
  (CVE-2026-126360; reached via `mcp` and `fastmcp`). Lockfile-only; the
  Claude Desktop bundle installs the locked versions.

## [3.7.0] - 2026-11-07
### Fixed

- **A file that isn't a readable PDF now gets a normal error back.** A damaged,
  truncated or fake `.pdf` made the single-document tools fail the whole call
  with raw engine text. They now return the usual inline `error`, with
  `error_code: "pdf_unreadable"` and a `hint`. A failed check on a downloaded
  PDF is called corrupt only when the PDF engine rejected the file
  ([#95](https://github.com/jztan/pdf-mcp/issues/95))
- **`pdf-mcp-warm` now says why it rejected a whole batch.** When no file in a
  batch could be used, for example because a `[paths]` rule refused them all,
  it printed only `No PDF files found in corpus`. It now also prints the reason
  for each file

### Changed

- **Corpus tools name more documents by their real title.** When a PDF's
  embedded title is empty or junk, `pdf_corpus_overview` and
  `pdf_corpus_search` now use the largest text at the top of page 1 if it
  reads like a title, and only then the filename. A journal name or section
  label above the title (`BMC Genetics`, `ARTICLE`) is passed over. arXiv stamps, Word export
  names, SEC accession numbers, print-driver names, source file names and
  typesetter page ranges (`gkm094 1..11`) now count as junk. Documents already in the cache get the new title on first
  use, without being warmed again ([#94](https://github.com/jztan/pdf-mcp/issues/94), [#98](https://github.com/jztan/pdf-mcp/issues/98))

- **The cache no longer forgets an unchanged PDF after a day.** A
  document used to drop out of the cache 24 hours after its last use, so
  a 500-PDF folder warmed with embeddings (about 27 minutes) had to be
  warmed again after any idle day. A document now stays cached while its
  PDF exists unchanged. It is removed when the PDF changes, once the PDF
  has been missing for 7 days (an unplugged external or network drive
  keeps its cache for a week), or, with the cache over
  `PDF_MCP_CACHE_MAX_MB` (2048 by default, `0` for no cap), least recently
  used first. `PDF_MCP_CACHE_TTL` still sets a time expiry, but only when
  it is set. `server_info` reports the cap as `config.cache_max_mb`, and
  `config.cache_ttl_hours` is `null` unless a TTL is set. These rules also
  cover documents cached only by `pdf_read_pages`, `pdf_search` or
  `pdf_render_pages`, whose rows used to stay in the cache indefinitely
  because no expiry ever saw them. Removing a document now also clears its
  layout and Chinese/Japanese/Korean keyword rows, which used to stay behind
  ([#88](https://github.com/jztan/pdf-mcp/issues/88))
- **pdf-mcp now speaks MCP 2026-07-28 as well as the older protocol versions.**
  The server moves to FastMCP 4 and MCP SDK 2. Clients on the new sessionless
  protocol, which has no `initialize` handshake or session id, can connect over
  STDIO and HTTP; a client on an older version, Claude Desktop included,
  negotiates as before and gets the same tools and results. The Claude Desktop
  bundle still answers with handshake versions while it starts. Reading a
  resource that does not exist now returns error `-32602` instead of `-32002`,
  and a cancelled tool call now gets no response at all, as the protocol
  requires, rather than an error ([#92](https://github.com/jztan/pdf-mcp/issues/92))

## [3.6.0] - 2026-10-31
### Added

- **Embeddings keep going between corpus calls.** Embedding used to stop
  whenever a call returned, so a 500-PDF folder needed 35 `pdf_corpus_warm`
  calls (about 27 minutes) for its embeddings, and any pause between calls
  was lost. Documents a call leaves with text but no embeddings now keep
  embedding in the server after it returns, and the next call finds them
  cached. `pdf_corpus_warm` reports how many in `embedding_in_background`,
  and `pdf_corpus_search`'s `embeddings_pending` carries `in_background`.
  On 500 PDFs, one embedding call followed by no further calls finished
  every document in about 27 minutes, the same time the 35 back-to-back
  calls took before. The work runs only while no tool call is running or
  waiting; a call that arrives mid-way waits for the current encode step
  (up to about half a second measured). It stops for the next embedding
  warm call, `pdf_cache_clear` and server exit.
  `PDF_MCP_BACKGROUND_EMBED=0` turns it off
  ([#89](https://github.com/jztan/pdf-mcp/issues/89))
- **`pdf_read_pages` points at the cells a scan's OCR layer probably
  misread.** Many scanned PDFs carry text from an OCR pass made when they
  were digitised, and it can be wrong in ways that look like data: in one
  1936 journal table, 51 of 600 decimal marks were misread (`5-4`, `5 4`,
  `54`). With `ocr` off, a response whose pages carry text over a
  full-page image now includes `scan_text_layer_pages` and a `hint`, and
  each such page lists `suspect_cells`: cells in a column of fixed-format
  decimals whose text breaks the column's format, each with a `clip` to
  render. On that table it named all 51 and none of the 548 correct cells;
  a wrong digit in a well-formed cell (there was one) is not caught
  ([#76](https://github.com/jztan/pdf-mcp/issues/76),
  [#79](https://github.com/jztan/pdf-mcp/issues/79), reported by
  @phinnphace)
- **`pdf_read_pages(force_ocr=true)` re-OCRs a page that already has a
  text layer.** `ocr=true` only OCRs pages without one, so a page whose
  embedded text does not decode could not be OCR'd. `force_ocr` runs
  Tesseract anyway, returns `source="ocr"`, and caches the result for
  `pdf_search`. It is not a fix for scanned tables, which Tesseract can
  drop entirely. The default is unchanged.

### Changed

- **`pdf_corpus_warm` lists only the documents a call changed.**
  Already-cached documents are now counted in `cached_docs` (with
  `cached_without_embeddings`) instead of returned as one row each, so the
  calls that resume a large warm stay small: warming 500 PDFs took 37
  calls, and each returned a row for every document (73 to 124 KB, about
  3.7 MB in all). A cached document with no extractable text is still
  listed, since it needs OCR. `detail=true` returns the full list.
  `warm_complete`, `unwarmed`, `unprocessed` and `skipped` are unchanged
  ([#86](https://github.com/jztan/pdf-mcp/issues/86))
- **Corpus tools take up to 500 PDFs per call, up from 100.**
  `pdf_corpus_warm`, `pdf_corpus_overview` and `pdf_corpus_search` now
  accept a folder or list of up to 500 files, so a corpus of a few hundred
  documents is ranked in one call instead of being split into calls whose
  scores cannot be compared. A corpus that size warms over several calls
  (for 500 documents, text took about 90 s and embeddings about 27 minutes); the over-cap error,
  the tool descriptions and the tool reference now say so, and say to
  re-issue `pdf_corpus_warm` until `warm_complete` is true rather than
  until `unprocessed` is empty. Search time grows with corpus size: about
  0.3 s per hybrid query at 100 documents and about 0.9 s at 500.
  `pdf-mcp-warm`'s default `--batch-size` follows the cap

### Removed

- **Python 3.10 is no longer supported; pdf-mcp now needs Python 3.11 or
  later.** 3.10 reached end of life on 2026-10-01 and gets no more
  security fixes, and the fixes for 44 dependency advisories (Pillow
  13.0.0, filelock 4.2.1) no longer install on it. The Claude Desktop
  bundle runs Python 3.11 to 3.13.

### Fixed

- **Installing on an Intel Mac no longer compiles `cryptography` from
  source.** cryptography stopped shipping Intel-Mac wheels at 49.0.0, so
  the Claude Desktop bundle (and `pip install` on an Intel Mac) built it
  from source, which needs a Rust toolchain: it failed on a Mac without
  one and took about three minutes on a Mac with one. Intel Macs now get
  cryptography 48.0.1, the last release with those wheels. Its known
  advisories are in PKCS#7 decryption and certificate path validation,
  which pdf-mcp does not use. Every other platform gets 50.0.2
  ([#81](https://github.com/jztan/pdf-mcp/issues/81)).
- **A cancelled tool call no longer crashes the server.** When a client
  cancelled a call that was still running (Claude Desktop does this after
  4 minutes), the call's late result made the MCP SDK fail with
  `AssertionError: Request already responded to`, and the server process
  exited, taking every queued call with it. The late result is now
  dropped ([#82](https://github.com/jztan/pdf-mcp/issues/82), reported
  by @HillsCloud).
- **Corpus calls return at `budget_seconds` even when a document is slow
  to extract.** A long scanned PDF used to hold `pdf_corpus_warm`,
  `pdf_corpus_overview` or `pdf_corpus_search` past its budget until the
  extraction finished, and calls queued behind it waited out that time
  before their own budget started. Now the call returns at the deadline
  with the slow document in `unprocessed`, the extraction carries on in
  the background, and the next corpus call picks up its result instead
  of starting over. Time spent waiting behind another corpus call comes
  out of the budget, and a call that waits out its whole budget returns
  an inline error asking to retry
  ([#82](https://github.com/jztan/pdf-mcp/issues/82)).
- **A bookmark with no destination no longer breaks section search on its
  PDF.** Since 3.0.0, one such bookmark made section detection fail for the
  whole document: `pdf_search(granularity="section")` raised an error
  instead of returning sections, and corpus warming logged `section
  detection failed for <file>: -2` and indexed no sections for it.
  Bookmarks that point outside the document are now skipped, and a PDF
  whose bookmarks all do falls back to heading detection
  ([#82](https://github.com/jztan/pdf-mcp/issues/82), reported by
  @HillsCloud).

### Security

- Bumped dependencies to clear newly published advisories: Pillow 12.3.0
  to 13.0.0 (41 advisories in its image parsers and encoders), pypdf
  6.19.0 to 6.21.2 (11), filelock 3.25.2 to 4.2.4 (3, reached via
  `huggingface-hub`), certifi to 2026.10.23, and one each in fastmcp
  (3.2.4 to 3.4.11), mcp (1.28.1 to 1.30.0) and opentelemetry-api (1.40.0
  to 1.45.1). fastembed moves from 0.8.0 to 0.9.1 to allow Pillow 13; it
  produces byte-identical embeddings, so search results do not change.
  The Claude Desktop bundle installs the locked versions.
- Bumped transitive `fsspec` 2026.3.0 → 2026.9.0 (CVE-2026-104851;
  reached via `huggingface-hub`). Lockfile-only.
- Bumped transitive `authlib` 1.7.2 to 1.9.1 (8 advisories, reached via
  `fastmcp`) and `dnspython` 2.8.0 to 2.9.0 (1, reached via
  `email-validator`), with minimum versions so a fresh resolve cannot fall
  back to them.
- Bumped `pypdf` 6.21.2 to 6.21.4 (7 advisories) and transitive `joserfc`
  1.7.1 to 1.7.7 (2, reached via `fastmcp`), with minimum versions so a
  fresh resolve cannot fall back to them.

### Contributors

- @HillsCloud: reported the server crash on a cancelled tool call, the corpus calls that ran past their budget, and the bookmark that broke section search ([#82](https://github.com/jztan/pdf-mcp/issues/82))
- @phinnphace: reported the scanned table whose OCR layer misread decimal marks ([#76](https://github.com/jztan/pdf-mcp/issues/76))

## [3.5.0] - 2026-10-03
### Added

- **Keyword searches say when they matched only part of the query.** A
  keyword query of three or more words that no page fully matches is
  retried with its words OR-joined, and until now nothing in the response
  said so: hits for "Microsoft cloud revenue zyzzyvaword" looked exactly
  like hits that held every word. Every keyword-mode response from
  `pdf_search` and `pdf_corpus_search` now carries `keyword_match`:
  `"full"`, `"partial"` (hits may lack some of the words) or `"none"`. It
  appears whenever `search_mode` is `"keyword"`, including `mode="auto"`
  answered by keyword. Ranking is unchanged.

### Changed

- **Paragraph excerpts keep the answer when it sits in a list.** With
  `excerpt_style="paragraph"` (the default for `pdf_search` and
  `pdf_corpus_search`), a question answered by one bullet often got the
  sentence that introduces the list instead, because that sentence shares
  more of the query's words. A list's lead-in and its items now count as
  one unit: when the lead-in wins, or the list as a whole matches the
  query better than the block that won, the excerpt is the lead-in plus
  the items, with one `bbox` covering them. A single matching item is
  still returned alone. On 22 list questions over public-domain government
  reports, paragraph excerpts held the answer for 17 instead of 13, with no
  question lost; those excerpts are longer, since they carry the whole
  list.
- **A first `pdf_corpus_search` over a new folder searches every
  document.** It used to search only the documents whose embeddings
  finished inside the time budget: on a 100-PDF test set, a cold first
  call took about 50 s and searched 42 of the 100. Text is now warmed for
  every document before any is embedded, and while embeddings are still
  pending, `mode="auto"` answers by keyword across all of them, in about
  23 s. On the 184-query corpus benchmark that first answer's page
  NDCG@10 rose from 0.260 to 0.468 (+0.208, CI [+0.150, +0.266]) and
  doc-hit@3 from 0.446 to 0.777. The response says so: `semantic_pending`,
  `keyword_match` (whether any document holds every query term), a
  one-line `hint`, `embeddings_pending`, and `next_call`, the
  `pdf_corpus_warm` call that finishes the embeddings. Once every document
  is embedded the ranking is the same hybrid one as before, and
  `warm_complete` stays `false` until then. `pdf_corpus_warm` reports a
  document whose embeddings have not started as `"text_only"`
  ([#73](https://github.com/jztan/pdf-mcp/issues/73)).
- **`pdf_corpus_search` ranks keyword hits across the whole corpus.** The
  keyword arm used to rank pages inside each document and interleave the
  lists, so the top of the ranking held one page per document and a
  document that clearly matched best could not take a second slot. It now
  runs one BM25 ranking over every page of the corpus: pages holding the
  query as a phrase first, then pages holding every term, and, only when
  no document holds every term, pages holding some of them. On the
  184-query corpus benchmark, hybrid page NDCG@10 went from 0.408 to 0.462
  (+0.054, CI [+0.030, +0.080]) with document routing unchanged (doc-hit@3
  0.848 vs 0.842, CI includes zero); keyword mode went from 0.338 to 0.465.
  The evidence an agent reads moved less: with the default paragraph
  excerpts at a 2,000-token budget, answer-span recall rose on
  question-shaped queries (0.289 to 0.313) and exact-term queries (0.806 to
  0.839) and held on the other two classes, all within noise. Queries are
  faster (0.31 to 0.20 s/query hybrid on 100 documents), and keyword
  `score` is now comparable across documents. In hybrid mode a page the
  keyword arm found on partial matches alone counts as a semantic hit for
  its excerpt and `low_confidence`. CJK queries and German FTS mode keep
  the per-document ranking. ([#70](https://github.com/jztan/pdf-mcp/issues/70))
- **`pdf_corpus_search` hybrid mode trusts a full keyword match more.** When
  the keyword arm matched the query as a phrase or every term, its ranking
  now counts double in fusion. Before, each document's best semantic page
  outranked the keyword arm's top page, even when semantic search found
  nothing relevant, so a page matching every term could fall to eighth.
  Partial keyword matches keep equal weight, so question-shaped queries rank
  exactly as before. On the 184-query corpus benchmark, page NDCG@10 rose
  +0.022 (CI [+0.011, +0.034]) and +0.073 on multi-document queries (CI
  [+0.039, +0.109]); with 400 extra distractor documents, +0.023 overall,
  +0.058 multi-document and +0.065 exact-term, all with CIs excluding zero.
  Answer-span recall in the default excerpts rose on multi-document queries
  (0.622 to 0.689) and no query lost evidence. ([#72](https://github.com/jztan/pdf-mcp/issues/72))

### Fixed

- **The server no longer exits at startup when a second instance starts
  on the same cache.** Claude Desktop launches the server twice at once.
  On Windows, when both removed the same expired image files, the one
  that lost the race got `PermissionError` and exited before answering
  `initialize`, so the client reported "Couldn't start". Removing a cached
  image or render file is now best-effort everywhere (a file that cannot
  be deleted is left behind while its cache rows still go), and a failed
  cleanup at startup is logged instead of stopping the server
  ([#74](https://github.com/jztan/pdf-mcp/issues/74)).
- **`hidden_text` no longer fires on ordinary visible text.** Since 3.0.0
  the flag (and `hidden_text_detected`, and the `pdf_info(content_trust=true)`
  counts) was true on most pages of many documents: every hit for "total
  revenue" in Microsoft's FY2024 10-K, and every page of some federal
  reports. Four causes are fixed: a font set at 1 pt and scaled up read as
  unreadably small, white text on a coloured band was compared against a
  white page because fill shapes were never read, a header drawn twice
  (once visible, once invisible) counted as hidden, and runs of blank
  spaces counted as off-page text. Across 27 real PDFs (24 10-K filings,
  an annual report, a Federal Reserve report and a statute), flagged pages
  fell from 1,092 to 37. Every hidden-text attack in the test corpus is still
  caught. Cached flags are recomputed on first use.

### Security

- Bumped transitive `urllib3` 2.7.0 → 2.8.0 (CVE-2026-97687, -97688,
  -97689; reached via `requests` and `fastembed`) and `pyjwt` 2.13.0 →
  2.15.1 (CVE-2026-101917, -101918, -102265 to -102274; reached via
  `mcp[crypto]`). Lockfile-only, no change to `pyproject.toml`
  constraints; the Claude Desktop bundle installs the locked versions.
- Bumped `pypdf` 6.16.1 → 6.19.0 (PYSEC-2026-4153 to -4160; a direct
  dependency, used to read content streams on tiling-pattern pages).
  Lockfile-only, the `pyproject.toml` floor (`>=5.0`) is unchanged.

### Contributors

- @bbulkow: reported the startup crash when two instances clean one cache, with a reproduction script ([#74](https://github.com/jztan/pdf-mcp/issues/74))


## [3.4.0] - 2026-09-26
### Added

- **Search hits say where they sit.** `pdf_search` and `pdf_corpus_search`
  hits now carry `section_path`, the PDF's own outline entries enclosing the
  hit, and `lead_in`, the sentence printed just above a table or list that
  introduces it. A bare table row no longer reads like the headline figure
  when it is a segment result or a pro forma number: the JPMorgan segment
  page reads `CONSUMER & COMMUNITY BANKING`, the consolidated statement
  reads `Consolidated statements of income`, and Microsoft's pro forma table
  carries its "on an unaudited pro forma basis" sentence. Both fields are
  absent when they do not apply (no outline, a prose hit).
  ([#66](https://github.com/jztan/pdf-mcp/issues/66))

### Changed

- **A folder over the corpus cap can now be split without a shell.** When a
  directory passed to `pdf_corpus_warm`, `pdf_corpus_overview` or
  `pdf_corpus_search` holds more than 100 PDFs, the error lists them
  (`root`, `files`, plus `subfolders` counts on recursive calls) so an agent
  can pass a subset back, and it says that scores from separate calls
  cannot be compared. ([#68](https://github.com/jztan/pdf-mcp/issues/68))
- **`tools/list` order: `pdf_get_toc` is now listed second, right after
  `pdf_info`** (it was fifth). Tool names, descriptions, input and output
  schemas, and responses are unchanged, so a client that picks tools by name
  sees no difference; one that relies on list position sees the new order.

- **Log records now come from per-module loggers.** Records that used to be
  emitted under `pdf_mcp.server` come from `pdf_mcp._core` or
  `pdf_mcp.tools.<module>` (for example `pdf_mcp.tools.search`). A filter or
  level set on the `pdf_mcp.server` logger no longer matches them; set it on
  `pdf_mcp` to cover every module.

### Fixed

- **Tables no longer put a value under the wrong column while reporting
  `columns_reliable: true`.** A single value in a cell merged across two
  columns came back under the first column rather than the one it is printed
  under (the TI LM555 18 V supply limit read as MIN instead of MAX); it now
  lands in the printed column. A table whose header row holds money amounts
  (its real header sits above the detected region, so the first row returned
  is data) is now flagged `columns_reliable: false`, in `pdf_read_pages`
  tables and in `pdf_search` `table_context`. Cached tables re-extract once
  on the next read. ([#63](https://github.com/jztan/pdf-mcp/issues/63))

- **Parallel tool calls no longer crash the server.** Since 3.0.0, two tool
  calls running at the same time could crash the server or leave it unable
  to open any PDF until it was restarted, because the PDF engine is not safe
  to use from several threads at once. Calls that open a PDF now take turns
  on the engine instead of running at the same time. Long calls (corpus
  warms, a cold search of a large document, `pdf_read_all`) let waiting calls
  run between documents or pages, so a quick call does not wait for a long
  one to finish. A corpus warm's time budget includes the time it spends
  letting other calls run, so under heavy parallel use it can return more
  documents in `unprocessed`.
  ([#61](https://github.com/jztan/pdf-mcp/issues/61))

## [3.3.0] - 2026-09-19
### Added

- **Remote GPU embedding for bge-small (opt-in).** `[embedding].backend =
  "openai"` sends semantic-search embedding to a self-hosted,
  OpenAI-compatible `/v1/embeddings` server (ollama, llama-server, vLLM,
  lemonade), so a GPU that onnxruntime can't use, such as an AMD iGPU over
  Vulkan, does the work: 4.2 to 4.8x faster than the CPU path on one.
  It serves the same bge-small model and shares the local vector cache. At
  startup the server checks the endpoint's vectors against local bge-small
  and falls back to CPU with a warning if they don't match. If the endpoint
  goes down mid-session, `mode="semantic"` returns an error and
  `mode="auto"` falls back to keyword search. `base_url` must resolve to a
  loopback or private address (LAN, Docker, Tailscale). See
  [docs/configuration.md](docs/configuration.md).
  ([#42](https://github.com/jztan/pdf-mcp/issues/42))

- **`pdf-mcp-warm`: an offline entry point that warms a whole corpus to
  completion, outside any MCP client.** `pdf_corpus_warm` (the tool) caps
  at 100 files and 300 seconds per call by design, so a folder that does
  not fit either limit needs the same call re-issued by hand, and a query
  against a still-partly-warm corpus times out in the meantime. Installed
  alongside `pdf-mcp` (same package, a second console script), it walks a
  folder (`--recursive`), warms embeddings *and* the section-granularity
  search index by default (`--no-embeddings` / `--no-sections` opt out),
  and writes to the exact cache the server reads — already-cached
  documents are free, so re-running after an interrupt resumes rather
  than redoing work. See
  [docs/configuration.md](docs/configuration.md#offline-prewarm-pdf-mcp-warm) ([#41](https://github.com/jztan/pdf-mcp/pull/41)).

- **`pdf_corpus_warm(paths, sections=True)`: warm the section-granularity
  search index ahead of query time.** Previously, a corpus warmed with
  `pdf_corpus_warm` (any combination of text/embeddings) still left
  `pdf_search(granularity="section")` to build that document's section
  index from scratch, in full, serially, on the first section-mode
  query — for a heuristic-fallback document with no TOC, measured at
  ~32ms/page, enough on its own to time out a timeout-bounded MCP client
  on a large document even though the rest of the corpus was fully warm.
  `sections=True` (default `False`, to stay budget-conscious like
  `embeddings`) builds it during warm instead, in the same parallel
  worker pool that already extracts text — including backfilling it for
  documents that were already fully cached before this flag was first
  requested. That backfill is itself budgeted: a doc the deadline cuts
  off joins `unprocessed` (`warm_complete: false`) instead of running
  past `budget_seconds`, and finishes on a later call. See
  [docs/tool-reference.md](docs/tool-reference.md#pdf_corpus_warm) and
  [benchmark_data/warm_parallelism_strix.md](benchmark_data/warm_parallelism_strix.md) ([#41](https://github.com/jztan/pdf-mcp/pull/41)).

- **OCR and page rendering now use up to 16 parallel workers on many-core
  hosts, up from a flat cap of 8.** Re-measured on a 24-thread host: OCR
  and render dispatch were both still gaining at 16 workers (8.09x /
  6.04x), not yet plateaued, so the old flat cap left real throughput
  idle on many-core machines. Below 16 cores this is unchanged from
  before (worker count was already governed by the core count, not the
  cap); the new ceiling of 16 stands pending a benchmark past that.
  `PDF_MCP_MAX_WORKERS` still only clamps the worker count down, same as
  before. Note for CPU-limited containers: worker count is sized from
  the host's total logical CPUs, not a cgroup quota, so this can double
  oversubscription under `docker run --cpus=N`; set
  `PDF_MCP_MAX_WORKERS` explicitly there. See
  [benchmark_data/warm_parallelism_strix.md](benchmark_data/warm_parallelism_strix.md) ([#41](https://github.com/jztan/pdf-mcp/pull/41)).

- **One-click install for Claude Desktop.** Every release now ships a
  `pdf-mcp-<version>.mcpb` bundle. Download it and drag it onto Claude
  Desktop's Settings > Extensions page; nothing needs to be installed
  first, not Python and not uv. The first start downloads pdf-mcp's
  components (about 250 MB) into `~/.cache/pdf-mcp` and can take a few
  minutes; Claude sees the tools right away and they start answering once
  setup finishes. Later starts take seconds, and installing a newer
  bundle replaces the old one in place, even while it is running. Works
  in Claude Desktop's Chat, on Windows 10+, Intel Macs with macOS 13+, and
  Apple Silicon Macs with macOS 14+. If setup cannot finish (for example the
  computer is offline), Claude is told why in plain words instead of
  seeing a disconnected server. Each release also carries the bundle as
  `pdf-mcp.mcpb`, so
  https://github.com/jztan/pdf-mcp/releases/latest/download/pdf-mcp.mcpb
  always downloads the newest one.

- **Bundle installs learn about new versions.** Once a day the bundle asks
  PyPI whether a newer pdf-mcp exists, and Claude mentions it once, on the
  first result after it is found; `server_info` reports it under `update`.
  Turn it off in the extension settings, with `PDF_MCP_UPDATE_CHECK=0`, or
  with `[updates] check = false`. pip and uvx installs never check.

- **German-aware keyword search (opt-in).** `[fts] language = "de"` in
  `config.toml` turns on a German-stemmed mirror index for keyword and hybrid
  search, so a query like `kündigen` now also finds pages using `Kündigung`
  or the common ASCII-transliteration spellings (`Kuendigung`, `Strasse` for
  `Straße`), none of which the default English/porter index could match.
  Turning it on for the first time stems the whole existing cache once,
  before the server accepts requests. Off by default; see
  [docs/configuration.md](docs/configuration.md).
  ([#43](https://github.com/jztan/pdf-mcp/issues/43))

- **OCR with nothing to install (Claude Desktop bundle).** On Windows and
  Macs, the first OCR call on a computer with no Tesseract downloads a
  portable, English-only Tesseract (about 14 MB), checks it against a
  SHA-256 shipped in pdf-mcp, and uses it. A Tesseract you installed
  always wins. If the download takes longer than about 20 seconds, Claude
  is told OCR is being set up and to try again shortly. `server_info`
  reports where OCR comes from under `ocr.source`. Turn it off with
  `[ocr] auto_install = false`; pip and uvx installs never download it
  unless that is set to `true`.

### Changed

- **Password-protected PDFs return a clear error.** A PDF that needs a
  password to open used to fail with raw PDFium text (most tools raised
  `Incorrect password error`). Every single-file tool now returns
  `error_code: "password_required"` with a hint to pass an unlocked copy,
  and corpus tools skip the file with reason `password_required` instead of
  `unreadable: ...`. Owner-password-only PDFs are unaffected.
  ([#59](https://github.com/jztan/pdf-mcp/issues/59))

- **Corpus search no longer re-verifies the whole corpus on every call.**
  Each `pdf_corpus_search` used to re-check that every document was fully
  warm, re-chunking every page to compare the stored embedding layout, and
  re-read every embedding vector from the cache. The warm verdict is now
  remembered per document for the life of the process (keyed on the file's
  modification time, the cache and the embedding model, forgotten when the
  document is re-warmed or the cache is cleared), and each document's
  vectors are kept in memory as one matrix, bounded by
  `PDF_MCP_VECTOR_CACHE_MB` (default 256, `0` disables). The text of each
  page's best-matching window, which the excerpt anchors on, is now looked
  up only for the pages a search returns rather than for every page on
  every query. On a 100-document corpus, hybrid search went from about 1.0
  to 0.3 s per query and semantic from 0.8 to 0.1, with identical results.
  ([#55](https://github.com/jztan/pdf-mcp/issues/55), [#57](https://github.com/jztan/pdf-mcp/issues/57))

### Fixed

- **A page could be read as another page's text.** Since 3.0.0, once a
  server process had extracted more than 256 pages, a later page could
  occasionally come back carrying the text of a page extracted earlier,
  from the same PDF or a different one. Search, read, excerpts, bounding
  boxes and chart labels all used that text, and it was saved to the
  cache, where it stayed until the PDF changed. Nothing in a response
  showed it. Cached text, search indexes, embeddings and chart results
  from 3.0.0 to 3.2.0 are discarded on first start and rebuilt on next
  use, so the first searches after upgrading re-extract and re-embed.
  ([#52](https://github.com/jztan/pdf-mcp/issues/52))

- **OCR finds Tesseract installed outside `PATH`.** The Windows
  installer's default folder, and Homebrew on macOS when Claude Desktop
  starts the server, were invisible, so OCR reported Tesseract missing
  after a normal install. `server_info` now re-checks OCR on every call, so
  installing Tesseract mid-session works without a restart.

- **OCR works with a Tesseract unpacked anywhere.** A Tesseract without a
  built-in install path (a portable or unzipped copy on macOS or Linux)
  reports "./" as its language-data folder; pdf-mcp accepted that and OCR
  failed with "Error opening data file ./eng.traineddata". pdf-mcp now uses a
  reported folder only if it holds language data, and otherwise the
  `tessdata` folder next to the Tesseract program.

- **The missing-Tesseract error gives one install step for your OS.** The
  Windows command is now `winget install -e --id UB-Mannheim.TesseractOCR`;
  the old one failed with "Multiple packages found".

- **pdf-mcp no longer prints fastmcp's startup banner,** which also checked
  PyPI for fastmcp updates on every start.

- **`PDF_MCP_CUDA=1` now falls back to CPU when the GPU session cannot
  actually encode.** onnxruntime can load the CUDA provider and still fail
  on the first batch (a cuDNN or cuBLAS series that does not match the
  onnxruntime-gpu build, or a GPU with no free memory). The server used to
  accept such a session and the failure surfaced inside the first search
  or corpus warm. It now runs one short test encode when the model loads,
  and on failure warns with the error and uses the CPU.

- **Snippet excerpts no longer cut words or numbers in half.** Keyword
  hits could open or close inside a hyphenated word or a decimal, so a
  datasheet value of `0.30` could come back as `30`. Semantic hits ended
  mid-word and carried no `...` markers at all, so one `pdf_search` or
  `pdf_corpus_search` response mixed two excerpt shapes. Every snippet
  excerpt now starts and ends on a whole word and carries `...` exactly
  where page text was cut. On the 20-document excerpt benchmark,
  mid-word cuts in `mode="auto"` snippets fell from 135 of 425 to 1 (a
  URL longer than the widening limit), and wrong or missing markers from
  283 to 0.

### Security

- `100.64.0.0/10` (CGNAT, also used by Tailscale) joined the URL fetcher's
  SSRF deny list, alongside RFC 1918/loopback/link-local. It also feeds the
  `[embedding].base_url` private-address check above, so a Tailscale-reached
  endpoint is treated the same as any other private address.

- Bumped transitive `anyio` 4.13.0 → 4.15.1 to clear CVE-2026-64847 and
  CVE-2026-63374. Reached via `fastmcp`, `mcp` and `httpx`, none of which cap
  it, so the bump is lockfile-only with no change to `pyproject.toml`
  constraints. The Claude Desktop bundle installs the locked versions, so
  bundle installs of 3.3.0 already carry the fix.

### Contributors

- @janLo — `pdf-mcp-warm` offline prewarm, section-index warming in `pdf_corpus_warm`, and a core-scaled OCR/render worker pool, benchmarked on a 24-thread host ([#41](https://github.com/jztan/pdf-mcp/pull/41)), opt-in German-aware keyword search ([#44](https://github.com/jztan/pdf-mcp/pull/44)), and remote GPU embedding for bge-small ([#47](https://github.com/jztan/pdf-mcp/pull/47))

## [3.2.0] - 2026-09-12
### Added

- **Optional CUDA acceleration for embedding, off by default.** Set
  `PDF_MCP_CUDA=1` with the CUDA build of onnxruntime installed and the
  embedding pass runs on the GPU (one to two orders of magnitude faster on
  an NVIDIA card; vectors match the CPU path). Set without a usable GPU,
  the server warns with the provider it got and falls back to CPU rather
  than running slower in silence. `PDF_MCP_CUDA=0` pins the CPU; unset
  leaves fastembed's auto-detect in charge, which is the CPU on a plain
  install. No dependency changes; setup per CUDA series and the measured
  behaviour are in `docs/configuration.md`
  ([#39](https://github.com/jztan/pdf-mcp/pull/39)).

### Changed

- **CPU embedding is faster and uses far less memory.** On a CPU session
  the encoder now sorts each batch of texts by length and embeds them in
  small sub-batches, so onnxruntime pads every sub-batch to a near
  neighbour instead of the longest page in the group. Measured on an
  M4 Pro over 778 real page units: 25.9 s to 18.9 s (1.37x), transient
  encode memory 2.8 GB to 0.67 GB, vectors identical. Corpus warm with
  embeddings and the on-demand re-embed in `pdf_search` both benefit.
  The CUDA path is unchanged: a GPU wants the large batch.

- **`pdf_corpus_warm` embedding progress now commits in durable page
  batches.** A document too large to embed within one `budget_seconds`
  reports `status: "partial"` with `embedded_pages`, stays in
  `unprocessed`, and resumes from committed progress on the next call;
  previously such a document lost all embedding work every call and could
  never warm through a timeout-bounded MCP client.

### Fixed

- **Semantic snippet excerpts now open at the matching passage in every
  mode.** `pdf_search(mode="semantic")`, semantic-only hits in
  `pdf_search(mode="auto")`, and `pdf_corpus_search(mode="semantic")`
  returned the top of the page as the `excerpt_style="snippet"` excerpt,
  so a hit on a prefaced page showed boilerplate while the matching text
  sat further down. All three now anchor on the page's best-scoring
  passage, as corpus hybrid mode already did. The span costs an encode,
  so semantic-mode `excerpt_style="paragraph"` and `"window"` searches
  are slower than in 3.1.0: corpus semantic paragraph search measured
  0.81 s to 1.37 s per query on the pure-semantic benchmark. The span is
  computed only where those styles fall back to it (scanned or
  block-less pages, or no block holding a query term).

### Contributors

- @TheSOV — optional CUDA acceleration for embedding, benchmarked on Windows and Linux across CUDA 12 and 13 ([#39](https://github.com/jztan/pdf-mcp/pull/39))

## [3.1.0] - 2026-09-05
### Added

- **Search responses now say when a document has no searchable text.** A
  scanned, never-OCR'd PDF used to search cleanly and return zero hits,
  indistinguishable from a true "term not found". `pdf_search` now returns
  `text_coverage` (`"full"`/`"partial"`/`"none"`), `pdf_corpus_search`
  returns `low_text_coverage` (`{path: label}` for searched documents that
  are not fully extractable), and `pdf_corpus_warm` doc rows carry the same
  label. Zero hits alongside a non-`"full"` label mean "unknown — OCR with
  `pdf_read_pages(ocr=True)` first", not "absent".

- **`excerpt_style="auto"` on `pdf_corpus_search`** (opt-in, `mode="auto"`
  only). Picks the excerpt unit per query — paragraph, a `window_tokens`
  window, or snippets — from how many documents match the keywords, so
  broad questions cover more documents and pinpoint questions carry more
  context. The response reports the choice in `excerpt_routing`; ranking
  and the paragraph default are unchanged. On the 184-query corpus
  benchmark this is the one configuration ahead of both Bedrock Knowledge
  Base anchors with confirmed margins and no confirmed loss.

- **`excerpt_style="window"` on `pdf_search` and `pdf_corpus_search`.**
  Returns the anchor block plus its contiguous neighbours up to
  `window_tokens` (default 600), with the same `bbox`/`clip` geometry as
  paragraph excerpts — for when one call must carry the evidence in
  context (a title above a matching abstract, a value beside its label).
  A trade, not an upgrade: fewer results fit a fixed budget and paraphrase
  queries do worse, so paragraph stays the default.

- **`pdf_corpus_search` hybrid mode now ranks documents, not only pages.**
  A cached per-document head vector joins the keyword and semantic arms,
  so a relevant document whose pages missed the page shortlist can still
  surface (described-query doc-hit@3 0.48 → 0.68 on a 500-document
  corpus; needle and trap unchanged). Hybrid matches carry `doc_score`;
  profiles backfill from cached text, so existing caches need no re-warm.

- **`pdf_corpus_overview` cards carry `about`**: up to eight of the
  document's most distinctive terms relative to the corpus.

- **`warm_complete` and `unwarmed` on every corpus tool.** `warm_complete`
  is true only when every file is verified present in the cache — the
  field to loop on when warming a corpus across several calls; an empty
  `unprocessed` only answers "did the budget run out".

### Changed

- **Semantic and hybrid search score sub-page windows, not only whole
  pages**, sharpening paraphrase queries (span recall on the described
  class doubled; needle and trap unchanged). Existing caches re-embed once
  on first use and a cold warm with embeddings takes roughly twice as
  long; response shapes are unchanged.

- **Browser demo redesigned** (pdf-mcp.jztan.com): a single demo stage for
  your PDF, a URL, or the sample corpus, beside a "What your agent would
  see" panel whose JSON stays field-for-field with the server. PDFs still
  never leave the tab.

### Fixed

- **`server_info` no longer claims OCR is automatic.** OCR runs only when
  `pdf_read_pages` is called with `ocr=true`; the old "auto-detected and
  OCR'd" description steered callers into trusting empty search results
  over scanned corpora.

- **Hybrid snippet excerpts for semantically-matched pages now open at the
  page's best-matching passage** instead of the top of the page, which
  could have no relation to the query. Keyword-hit snippets are unchanged.

- **`ff` and `ffi` ligatures no longer lose a letter** (`diferent`,
  `efective`), which made keyword search miss those words — 853 of 2,211
  pages on the benchmark corpus carried at least one. Cached text is
  re-extracted on first use.

- **Full-width lines on two-column pages are no longer cut at the
  gutter.** A title, abstract, or caption spanning both columns now reads
  as whole lines in order instead of splitting into halves interleaved
  with the columns, which search could not match. Cached text is
  re-extracted on first use.

- **`pdf_corpus_warm` could report a complete warm while documents were
  missing from the cache.** Every doc row is now verified against the
  cache before the response is built (~0.9 ms per document); a `docs` row
  now means the cache actually holds that document.

- Closing a document could raise `RuntimeError: Set changed size during
  iteration` from inside pypdfium2 when the garbage collector ran
  mid-close (intermittent on Python 3.14).

## [3.0.0] - 2026-08-29
### Changed

- **pdf-mcp no longer depends on PyMuPDF at runtime, so the declared MIT
  license is now true of the whole install.** PyMuPDF is dual-licensed
  AGPL-3.0 / Artifex Commercial, and every previous install pulled AGPL
  code into the process (an operator running `pdf-mcp-http` was running a
  network service containing it). The runtime engine is now a permissive
  stack: pypdfium2 (Apache-2.0/BSD-3) for documents, text, drawings and
  rendering; pdfplumber (MIT) for table detection; pypdf (BSD-3) for
  content-stream access; pytesseract (Apache-2.0) for OCR. PyMuPDF
  remains a dev-only dependency for test fixtures and differential
  benchmarks; published wheels contain no AGPL code. Verified with
  PyMuPDF actually uninstalled (`uv sync --no-dev`), not merely
  undeclared.

  Quality was gated on the project's full benchmark set before the swap,
  measured end to end against the PyMuPDF baseline: excerpt-quality
  containment 0.773 vs 0.707 (paragraph containment 0.841 vs 0.791, and
  three of the baseline's documented known-failure queries now pass);
  chart extraction 19 emitted series, 0 wrong-emits (identical verdicts
  case for case); hidden-text detection 14/14 on the attack corpus; CJK
  keyword recall 1.000; corpus search doc-NDCG 0.845 vs 0.840; financial
  10-K fidelity 95/100 with 0 document misses and one question improved;
  coherence (LLM-judged) 20/20 pages at baseline verdicts. Reading order
  on two-column documents is 0.795 vs 0.815, within the benchmark's
  noise; one-column improved to 0.857 vs 0.836.

- Column-aware reading order is now built in and no longer needs the
  `[multicolumn]` extra, which removes `pymupdf4llm` and its transitive
  `pymupdf_layout`. That package is licensed Polyform Noncommercial, a use
  restriction rather than copyleft, and it was loaded at server startup and
  installed by `pip install -e '.[dev]'`. Installing `pdf-mcp[multicolumn]`
  still works and is now a no-op, so existing instructions keep working.

  Reading-order quality is close to, but not yet at, the previous path.
  Against READoc ground truth over 44 arXiv documents: two-column 0.795
  versus 0.815, one-column 0.857 versus 0.836. The two-column cost is about 0.02
  and it is not evenly spread: several documents improve substantially
  (up to +0.17) while a few regress, currently because some single-column
  pages are split in error.

  Multi-column extraction is also deterministic now. The previous detector
  could return a different box count across repeated opens of the same
  page, so re-extracting a document could yield different text.

- The SQLite cache now runs in WAL mode with `synchronous=NORMAL`, so a
  reader no longer blocks on a concurrent writer (relevant for the HTTP
  transport serving several clients at once) and page writes avoid the
  rollback journal's per-commit file create/delete. Measured on the real
  cache-write path (CI runners), WAL is faster than the rollback journal on
  every OS tested: about 1.2x on macOS, about 1.5x on Linux, and about 5x on
  Windows, where creating and deleting a journal file on every commit is the
  dominant cost (~57ms per commit under the rollback journal, ~11ms under
  WAL). The write is only a small part of a first-time
  extraction (which is bound by parsing and embedding), so this speeds up
  the cache layer rather than end-to-end warm time. The cache falls back to
  the previous journal mode automatically on filesystems that do not support
  WAL (some network mounts), so nothing is required to opt in. Two sidecar
  files (`cache.db-wal`, `cache.db-shm`) now sit beside `cache.db`; back them
  up or mount them together with it.

- `server_info` gains a `storage` block reporting the SQLite version, the
  cache journal mode, and `keyword_search_ranked`. The last is `false` when
  the SQLite build lacks FTS5, in which case `pdf_search(mode="keyword")`
  falls back to unranked substring matching; a caller can read the flag and
  prefer `mode="semantic"` rather than discovering the degrade downstream.

### Fixed

- `pdf_read_pages` now splits packed table cells into their true columns
  using header geometry, and every `tables[]` entry carries
  `columns_reliable`. On datasheets drawn without vertical rules (e.g. TI
  LM555 p5), a row that read `MIN = "4.5 16"` now reads `MIN 4.5 | MAX 16`;
  cells that cannot be resolved keep `columns_reliable: false` so a caller
  knows to render the region.
- Table extraction is about 3x faster. Tables were extracted in a separate
  Python process, because an old dependency corrupted the table finder
  process-wide and extraction needed an interpreter that had never imported
  it. That dependency is gone, so the extra process was pure overhead:
  reading a ruled table drops from 0.19s to 0.06s, and more than that on
  Windows, where starting a process is dearer. Affects `pdf_read_pages`
  tables and `pdf_search`'s table context.

- **CJK keyword search found nothing in a document warmed through
  `pdf_corpus_warm`, even though its text was cached.** The bulk text-save
  path never populated the char-split CJK index that CJK keyword queries
  read, and the one-time backfill only runs when that index is first
  created. Documents warmed page-by-page through `pdf_read_pages` were
  unaffected, which is why this went unseen. Affected any CJK corpus using
  the corpus tools.
- **OCR returned nothing on Windows for anyone using the default Tesseract
  install.** The tessdata directory was passed as a command-line flag, and
  the default install path `C:\Program Files\Tesseract-OCR` was split at
  the space, so Tesseract reported `Error opening data file
  C:\Program/eng.traineddata` and loaded no language. It is now passed
  through the environment, which carries a spaced path intact.
- **Cold `pdf_search` was disproportionately slow on Windows**: 17.5s on a
  500-page document against 3.2s on Linux, measured on same-spec runners.
  First-time page text was committed once per page, and each commit is a
  disk flush, which costs roughly 28x more on Windows than on Linux. The
  three cold-search paths now write once per document. Repeat searches were
  never affected. Also improves cold search on macOS and Linux.
- A search hit's `bbox` could come back with zero height for a document
  using a font it does not embed, such as a CJK document opened on a
  machine without a matching font. Widths were correct, so the rectangle
  was unusable for cropping or highlighting rather than obviously wrong.
- `pdf_extract_chart` no longer splits a single dashed curve into several
  phantom series when the chart uses dash lengths below 1
  ([#29](https://github.com/jztan/pdf-mcp/issues/29))
- Letter-spaced and small-caps headings stay contiguous on single-column
  pages (`GROWTH AND MIXING`, not `GR/O/WTH/AND/MIXING`). The row-fragment
  merge that fixes this was previously reachable only on pages the old
  detector treated as multi-column.
- Table extraction no longer fails when `pymupdf_layout` is absent. The
  isolated worker exchanges JSON over stdout, and PyMuPDF's advisory
  message about that package landed in the same channel.

## [2.2.1] - 2026-08-22
### Fixed

- OCR text is now cached per page **per language**, so alternating `ocr_lang`
  spellings for the same page no longer evict each other and re-run OCR on
  every call. Case and surrounding whitespace in `ocr_lang` are ignored for
  caching (`KHM` and `khm` are one entry); language order remains significant
  and is cached separately, because Tesseract's output depends on it. Existing
  caches migrate in place on first open
  ([#27](https://github.com/jztan/pdf-mcp/issues/27), reported by @deepdmk)

### Contributors

- @deepdmk — reported the `ocr_lang` cache-key thrash and built the Tesseract
  language-order test rig that ruled out sorting the key
  ([#27](https://github.com/jztan/pdf-mcp/issues/27))

## [2.2.0] - 2026-08-15
### Added

- `pdf_search` now attaches `table_context` to matches a caller cannot
  resolve on their own. An excerpt like `Reset Voltage | 0.4 | 0.5 | 1 | V`
  contains the answer but nothing says which number is the minimum, because
  the header is a separate text block and position is no guide (empty cells
  are elided). Ambiguous matches now carry the table `header`, their own
  `rows` (every table row the hit covers), and `columns_reliable`. When
  `columns_reliable` is false the entry also carries `bbox` and `clip` for
  the table, because columns that cannot be separated in the text layer are
  still legible on the page: the clip goes straight into
  `pdf_render_pages(clip=...)` so a caller can read the table instead of
  trusting a merged cell such as TI's `0.4 0.5 1`.
  Context is attached only when the excerpt holds two or more numbers and
  no column label, or when the match block sits in a table (see below), so
  prose searches are unaffected; extraction is cached per page.
  `columns_reliable` is false when a table's cells hold merged
  values, which happens on datasheets drawn without vertical rules; it is a
  table-level caution, not a judgement on the individual row.
  A match that sits inside, or directly above or below, a detected table
  is associated with it, so a hit landing on a table's caption now carries
  that table. This is geometric: on a table page the query terms cluster in
  the caption or row label while the value sits in a separate block with
  few or no query words, so no keyword ranking can reach it. A bare row
  label carrying no number (for example a datasheet parameter name) is
  reached the same way: when a match block is bracketed by drawn table
  rules above and below, it is extracted as a table row, without any
  subprocess on prose searches. When the real column header sits outside
  the detected table region, the attached `header` is now left empty rather
  than mislabelled with a section row such as `Net revenues:`.
  `pdf_corpus_search` does not attach this field, to protect its latency
  budget.
- `pdf_render_pages` now returns legible scanned pages. A page whose PNG
  exceeds the transport byte budget is re-encoded as JPEG at the full
  requested DPI before any resolution is sacrificed, and lossy pages are
  listed in a new `render_recompressed` field carrying a pointer to the
  lossless PNG on disk. Photographic scans compress about 10x better as JPEG,
  so a phone-scanned page that previously came back at the 72 DPI floor
  (480x720 px, handwriting unreadable) now returns at full resolution for the
  same transport bytes. JPEG is attempted only where PNG already missed the
  budget and kept only if it fits, so born-digital text and line art are
  untouched and stay lossless. Render DPI is additionally capped at a scanned
  page's own raster resolution, reported as `native_dpi_cap`: rendering a
  257 DPI scan at 400 DPI upsampled without adding information. See
  [`docs/tool-reference.md`](docs/tool-reference.md) for the field shapes and
  the interaction between `render_recompressed` and `render_downsampled`.

### Fixed

- `pdf_read_pages` returned corrupted table cells, silently changing numbers.
  Decimal points detached from their values, so a datasheet's `4.5` came back
  as `45`, along with lost spaces inside labels (`TESTCONDITIONS`) and some
  scrambled cells. An agent reading the `tables` field got confidently wrong
  values with nothing to indicate a problem. The cause was import-order, not
  extraction logic: `pymupdf4llm` runs `use_layout(True)` at module level, and
  the resulting `import pymupdf.layout` swaps PyMuPDF's text engine for the
  whole process. The import alone triggers it, and it cannot be undone once
  done, so every `find_tables` call in the server was affected. Table
  extraction now runs in a separate, clean interpreter
  (`python -m pdf_mcp._table_worker`), batched so one subprocess serves a whole
  `pdf_read_pages` call. Extraction that fails is left uncached and retried
  rather than stored as an empty result.
  - **Cached tables from before this fix are discarded.** Those rows hold
    wrong values, not merely stale ones, so `page_tables` entries lacking the
    new extraction version are dropped and re-extracted on next access. Cached
    text, embeddings, and search indexes are untouched, so no re-embedding is
    triggered.
  - Note that the existing `pymupdf4llm<1.28` pin does not protect against
    this. It addresses a different failure, and 1.27.x exhibits this one.

- `pdf_render_pages` downsampled pages now say whether the render is actually
  usable. Each `render_downsampled` entry carries `pixels` (DPI alone is
  uninterpretable: 72 DPI is 480 px wide on a phone-scan page and 612 px on a
  letter page), a `likely_illegible_for_fine_detail` flag, `suggested_clips`
  ready to pass straight back as `clip`, and three suggestions led by the crop
  advice. Previously the entry taught neither `clip` nor the single-page retry,
  so an agent whose large scans fit at the 72 DPI floor got a blurry image with
  no pointer to the sharper options and reasonably concluded the tool had no
  crop support.
- `pdf_render_pages` no longer collapses to the 72 DPI floor after a single
  missed resolution estimate. One fit-by-DPI guess that overshot the per-page
  budget dropped straight to the floor: on a 5-page call over a phone scan the
  estimate landed on 187 DPI and missed by 1.3%, returning 480x720 where
  180 DPI (1200x1800) fit with room to spare. Each attempt now re-anchors on
  the size the previous render measured, capped at three attempts, and that
  call returns 183 DPI.
- `pdf_render_pages(clip=...)` crops go through the same JPEG fallback as
  whole-page renders. Quality may drop on a crop; resolution never does, and a
  crop that fits as PNG stays PNG. Without this a high-DPI crop of a
  photographic page could itself exceed the transport budget and dead-end,
  which is the remedy `suggested_clips` now recommends.

### Security

- `scripts/audit.sh` now queries osv.dev instead of pip-audit's default
  `pypi` advisory service. The PyPI Advisory Database mirrored two authlib
  records with only their 1.6.x affected range, omitting the second range
  (introduced 1.7.0, fixed 1.7.1), so the locked 1.7.0 was affected by both
  and every audit gate still reported clean. All four callers (CI,
  dependency review, PyPI publish, release preflight) share the script and
  pick up the change together.
- Upgraded transitive `authlib` 1.7.0 to 1.7.2, clearing CVE-2026-44681
  and CVE-2026-41479 (both fixed in 1.7.1). Reached via `fastmcp`, which
  constrains it only as `>=1.6.5`.
- Dependency review now also runs weekly on a schedule, plus on demand via
  `workflow_dispatch`. Every other audit gate is change-triggered, so a
  lockfile that stops changing stopped being audited even as new advisories
  landed against the versions it pins.
- Dropped the stale `PYSEC-2025-183` ignore from `scripts/audit.sh`. It
  covered a pyjwt advisory with no fix at the time; the locked 2.13.0 no
  longer matches any advisory, so the entry only risked suppressing a
  future finding.

## [2.1.0] - 2026-08-08
### Added
- HTTP transport entry point `pdf-mcp-http` for remote access, reachable by
  the Anthropic API MCP connector. Single-tenant by contract: one instance
  per user, with the cache and corpus shared across every caller of a
  process. Fails closed without `PDF_MCP_AUTH_TOKEN` and binds `127.0.0.1`
  by default, with TLS left to a reverse proxy.
- Unauthenticated `GET /health` endpoint on the HTTP transport, returning
  the server version for container and load-balancer probes. Not registered
  on the stdio path.
- Docker deployment: multi-stage image with tesseract, column-aware
  extraction, and the embedding model baked in; a Compose stack publishing
  to host loopback only; `deploy/bootstrap.sh` for first-run token
  generation; `deploy.sh`, a one-command deploy wrapper delegating to
  Compose; and `deploy/config.docker.toml`, `deploy/Caddyfile.example`
  as deployment templates.
- Published Docker images at `ghcr.io/jztan/pdf-mcp` for linux/amd64 and
  linux/arm64, built on native runners and tagged per release (`X.Y.Z`,
  `X.Y`, `X`, `latest`). `PDF_MCP_IMAGE_TAG` pins a deployment to a version.

- `server_info` now reports a `documents` block (`access_mode`, `roots`,
  `allow_patterns`, `deny_patterns`) naming the roots the server will open.
  A value in `roots` can be passed straight to `pdf_corpus_overview` or
  `pdf_corpus_warm`, so an agent connecting over HTTP can find a corpus
  without being told a path out of band. `access_mode: "unrestricted"`
  means any readable path, not an empty corpus.

### Changed

- `pdf_read_pages` table entries gain `row_bboxes`, one bounding box per
  row, which `pdf_search` uses to find the rows matching a hit. Cached
  tables re-extract once on first access after upgrade.
- Tables that `find_tables` split into one detection per row are merged
  back into a single table. A single-row detection had its DATA filed as
  the header with `rows: []`, so Starbucks' 2025 annual report reported
  eight tables on one page whose values were all in the wrong field; it
  now reports two tables with their rows populated.
- Documented what each transport is for, rather than presenting HTTP as
  stdio's equivalent. Paths resolve on the server, so an HTTP caller reads
  files already under an allow-listed root or `https://` URLs the server
  fetches, and cannot hand over a file from its own machine. MCP has no
  client-to-server file transfer primitive; a new
  ["Getting documents to the server"](docs/remote-access.md#getting-documents-to-the-server)
  section covers both supported paths (including presigned object-storage
  URLs) and tracks [SEP-2631](https://github.com/modelcontextprotocol/modelcontextprotocol/pull/2631).
- `./deploy.sh` now pulls the published image instead of building locally.
  Use `./deploy.sh --build` for the previous behavior.
- The PyPI upload is now gated on the published Docker image passing smoke
  tests on both architectures, which changes release timing: a release no
  longer reaches PyPI until the image build and smoke tests finish.

### Fixed
- `ocr_lang` is now part of the page-text cache key, so OCR'ing a page in one
  language no longer pins that page to that language forever. Previously the
  first language used won permanently: a later `pdf_read_pages(..., ocr=True,
  ocr_lang="khm")` returned the earlier language's text instantly, labeled
  `source: "ocr"`, with no error to distinguish it from a bad OCR result.
  The language is recorded in a new `page_text.ocr_lang` column rather than
  folded into `source`, which stays the coarse `extracted`/`ocr` label that
  `pdf_search` and `pdf_read_pages` return. Pages OCR'd before this release
  have no recorded language and are re-OCR'd once on the next OCR request.
  Pages with a real text layer are still never OCR'd, whatever language is
  asked for ([#25](https://github.com/jztan/pdf-mcp/issues/25)).

### Security
- Bumped `cryptography` 49.0.0 → 50.0.0 to clear CVE-2026-69247. Transitive
  (via `fastmcp` → `authlib`, `joserfc`, and `mcp[crypto]` → `pyjwt`), so the
  bump is lockfile-only with no change to `pyproject.toml` constraints.
- The HTTP transport refuses to start without a `[paths]` allow list. An
  absent config file makes `PDFConfig` permissive, which is correct for a
  local stdio install and unsafe for a remote endpoint. Override
  deliberately with `PDF_MCP_ALLOW_ANY_PATH=1`. Stdio behaviour is
  unchanged.

### Contributors
- @deepdmk — reported the `ocr_lang` cache-key bug with a full diagnosis and
  reproduction ([#25](https://github.com/jztan/pdf-mcp/issues/25))

## [2.0.0] - 2026-08-01
### Added
- Corpus tools: `pdf_corpus_warm`, `pdf_corpus_overview`, and
  `pdf_corpus_search` work over a folder of local PDFs (cap 100): budgeted
  cache warming with resume, per-document triage cards, and cross-document
  search fusing per-document rankings via RRF, with cross-document ties
  broken by how many distinct query terms a document carries (weighted by
  each term's rarity) rather than by file order. `pdf_corpus_search`
  mirrors `pdf_search` (three modes, paragraph excerpts by default,
  `source` provenance, FTS5 fallback), reports `doc_match_counts` from
  both arms in hybrid mode, and its description directs callers to re-ask
  every matched document on questions spanning several documents.
  Benchmarked: hybrid doc-NDCG@10 0.838 / doc-hit@3 0.899 / page
  NDCG@10 0.541 on a 100-doc corpus (21 labeled documents among 79
  distractors, 89 graded queries); doc-NDCG@10 0.776 / doc-hit@3 0.818
  on 24 financial filings (details in `benchmark_data/`). Warming
  extracts documents concurrently on larger corpora (process pool,
  explicit spawn on every OS; up to 8 workers for text, 4 with
  embeddings), measured ~3.9x faster text warm at the 100-document cap;
  small corpora stay sequential.

### Changed
- Demo page v2.0.0 (versioned in step with the server from this release): interactive corpus flow (warm progress, overview triage cards, cross-document keyword search with the server's RRF fusion and term-coverage tie-break, per-document page grids, corpus-sized token scoreboard), bundled 6-PDF public-domain sample corpus (US federal publications), multi-file drop, and updated copy for semantic-by-default.
- Semantic search is now part of the default install: `fastembed` moved
  from the `[semantic]` extra into core dependencies, so hybrid `auto`
  search and CJK semantic search work on every install channel (PyPI,
  MCP Registry, uvx) without an extra. `[semantic]` and `[cjk]` remain
  as no-op aliases, so existing install instructions keep working.
  Install footprint grows (onnxruntime plus a ~67 MB embedding model
  downloaded on first semantic use). Platform note: onnxruntime has no
  wheels for Intel macOS on Python 3.14+ or Alpine/musl; those
  environments need Python 3.13 or earlier.
- `pdf_search(mode="auto")` without fastembed in the environment no
  longer degrades to keyword-only silently: the response now carries
  `semantic_unavailable: true` and a `semantic_unavailable_reason` with
  an install hint, matching `pdf_corpus_search`'s existing behavior.

### Fixed
- `pdf_cache_clear(expired_only=False)` now clears all four FTS5 index
  tables (previously three kept stale rows) and runs `VACUUM`, so the
  database file shrinks and `cache_size_bytes` no longer reports tens of
  megabytes of residual after a full clear.
- Paragraph-excerpt block scoring is now hyphen-insensitive: a query token
  like `pretraining` matches page text spelled `pre-training` (including
  hyphenated line breaks) in both the block picker and its coverage
  comparison. Previously such blocks scored zero and could never be
  selected. No behavior change on the excerpt-quality gate or either
  fidelity benchmark; the fix removes a latent matching blind spot.
- Keyword queries of 3+ words that match nothing (FTS5 AND-joins every
  term, so one absent word returned zero results) are retried OR-joined.
  On 24 financial filings: zero-result queries 17/45 to 0, keyword
  NDCG@10 0.291 to 0.419. Scoped to keyword mode: hybrid already covers
  this via the semantic arm and is unchanged on both corpora.
- Paragraph excerpts broke block-selection ties by document order,
  favouring prose over the tied block carrying the numbers. Quantitative
  queries now prefer the figures-bearing block on ties; non-numeric
  queries unaffected. Answer-missing excerpts 20 to 17 (semantic),
  20 to 19 (hybrid). No gate regressions.
- Single-doc tools now expand `~` in local paths, matching the corpus
  tools.
- Paragraph excerpts could swap a correct table-cell hit for a prose
  block sharing one query term, moving excerpt and `bbox` geometry off
  the true hit. The short-block retry now keeps the longer block only if
  it covers at least as many query tokens. No gate regressions.

## [1.22.0] - 2026-07-25
### Added
- Python 3.14 support: tested in CI (test matrix extended to 3.14) and
  declared in the PyPI classifiers.

### Fixed
- Multi-column text extraction no longer duplicates text, and its reading
  order is deterministic for a given column layout. The multi-column path
  extracted each detected column with PyMuPDF `get_text(clip=..., sort=True)`,
  which re-read text shared by overlapping column boxes (inflating the output
  with duplicated lines) and was intermittently nondeterministic. Extraction
  now assembles each column from deterministic `rawdict` glyph data, assigning
  every text line to exactly one column, so the output is dedup'd and stable
  given a fixed column layout. Single-column pages are unchanged (byte-for-byte),
  and the coherence corpus shows no reading-order regression. The
  extraction-logic version is bumped, so cached multi-column `page_text`,
  embeddings, and FTS rows re-extract on next read. A rare residual
  nondeterminism remains in the upstream column detector (`pymupdf4llm`), which
  can return a slightly different column set across runs; it is masked by the
  mtime-keyed cache (each page is extracted once) and documented as a known
  limitation, with a deterministic detector tracked as a follow-up.
  Same-row fragments that PyMuPDF splits across multiple rawdict lines
  (letter-spaced or small-caps headings) are re-joined with gap-based spacing,
  so headings extract contiguously instead of newline-fragmented.
- Multi-term CJK keyword queries (e.g. `四十八願 議論 本願`) returned no
  results in both `pdf_search` and `pdf_corpus_search`, even when every term
  was present on the page. The CJK excerpt builder's contiguity post-filter
  concatenated all query terms into a single literal substring, which almost
  never occurs verbatim, so every otherwise-matching hit was dropped. It now
  checks each term's contiguity independently and centers the excerpt on the
  earliest match; single-term CJK queries are unaffected (anchor benchmark
  unchanged: `厚木基地` 3 hits, vertical-jp recall 1.00). On the corpus mode
  benchmark the fix recovers keyword needle NDCG@10 from 0.688 to 0.968,
  exactly matching the design-spike reference.

## [1.21.0] - 2026-07-17
### Added
- `pdf_extract_chart`: extract exact `(x, y)` data tables from born-digital
  vector charts — values are read from the drawing geometry and calibrated
  against tick labels, not estimated. Every emitted chart carries a
  `verification_card` (the reading it made: axis scale/range/ticks and the
  series colour→label map) plus a per-reading `verify` flag on axes it is
  unsure about, so a vision-capable caller can confirm the reading against
  the returned render; ambiguous or unreadable charts decline with a
  rendered image and a reason. Dual-axis / chart-type ambiguity resolves via
  closed-enum hints, and a `p{n}.verify` verdict lets a caller confirm or
  correct a reading. Trust contract: coordinates are exact; readings are
  reliable on standard typography but not guaranteed, and auditable against
  the render ([#23](https://github.com/jztan/pdf-mcp/issues/23)).
- `pdf_read_pages(detect_charts=True)`: opt-in per-page `charts_detected`
  signal so agents notice extractable charts
  ([#23](https://github.com/jztan/pdf-mcp/issues/23)).

### Contributors
- @DerDennisOP — requested chart extraction, provided the decisive sample
  PDFs, and offered nixpkgs packaging ([#23](https://github.com/jztan/pdf-mcp/issues/23))

## [1.20.0] - 2026-07-11
### Added
- `pdf_search` paragraph-style page-mode hits now carry source geometry:
  `bbox` (absolute PDF points), `page_rect`, and a server-computed `clip`
  (page fractions) that can be passed straight to `pdf_render_pages(clip=...)`
  to render just that region — no client-side coordinate math. Snippet-style
  and section hits are unchanged. This closes a gap surfaced while comparing
  pdf-mcp against other PDF-tooling MCP servers: several competitors already
  ship citable source coordinates on search hits.
- `pdf_read_pages` images and tables now carry `bbox` (absolute PDF points)
  and a paste-ready `clip`; each page carries `page_rect`. Image geometry
  comes from placement rectangles (multi-placement images list all rects
  under `placements`). Existing caches re-extract images once to populate
  geometry (a `page_images`-only rebuild; cached text and embeddings are
  untouched).

### Fixed
- Repeated placements of the same embedded image no longer produce duplicate
  extracted files. PyMuPDF's `get_images(full=True)` lists an image once per
  *placement*, so a logo or watermark placed N times on a page came back as N
  identical PNGs — inflating `image_count` / `total_images` in `pdf_read_pages`
  and wasting cache disk. Images are now deduplicated by PDF object reference
  (xref) with contiguous re-indexing, and `pdf_info`'s
  `raster_images_per_page` counts distinct images the same way, keeping the
  two tools consistent. Two *different* images that happen to share identical
  pixels are still reported separately (dedup is by object identity, not
  content).
- Keyword-mode `pdf_search` ranking is now document-local: page and section
  order no longer depends on other PDFs in the cache. Previously FTS5 `bm25()`
  computed IDF over the whole shared index, so the same query on the same PDF
  could rank pages differently as the cache grew ([#17](https://github.com/jztan/pdf-mcp/issues/17)).
- OCR (`pdf_read_pages(ocr=True)`) on scanned PDFs is usable on Windows again —
  four interacting bugs made it return empty text or crash the server
  ([#18](https://github.com/jztan/pdf-mcp/pull/18)). (1) `_resolve_tessdata()`
  only searched `tesseract --list-langs` stderr, but Windows emits the path to
  stdout, so the tessdata path was always `None` and PyMuPDF fell back to its
  fragile `shell=True` auto-discovery (which crashes in spawned Windows worker
  processes); the path is now resolved from both streams and passed explicitly
  to `get_textpage_ocr(tessdata=...)`. (2) `_is_ocr_cache_hit()` treated any
  `source="ocr"` page as a hit even when the cached text was empty, so a single
  failed OCR attempt permanently poisoned the cache; empty OCR results are no
  longer cached and now fall back to native text extraction. (3) `run_pages()`
  replaced the unbounded `pool.map()` with `submit()` + `as_completed(timeout=)`,
  so a crashed or hung worker no longer blocks forever and times out the MCP
  connection; completed pages are kept and only incomplete pages re-run in-parent.
  (4) `url_fetcher` now structurally validates a downloaded PDF (opens cleanly,
  has pages, page content decompresses) with a retry-once loop, so a
  zlib-corrupt download is no longer cached and served indefinitely.
- URL-fetched, password-protected PDFs are no longer false-rejected as
  "truncated". `_validate_pdf_content()` checked the page count before the
  encryption guard, but PDF 1.5+ object-stream layouts report zero pages until
  authenticated, so a genuine encrypted PDF tripped the truncation check. It
  now short-circuits on `doc.needs_pass` (more precise than `is_encrypted` —
  owner-password-only PDFs still get full validation), and closes the document
  via `finally` so the corrupt-PDF path no longer leaks it
  ([#19](https://github.com/jztan/pdf-mcp/issues/19)).
- A hung OCR/render worker can no longer hang `pdf_read_pages`. `run_pages()`
  previously re-ran pages left incomplete by a pool timeout/crash *in the
  parent process with no timeout*, so a page stuck in Tesseract's native call
  blocked forever (and a segfault-on-retry crashed the server). Incomplete
  pages now run in a killable `multiprocessing` child bounded by a per-page
  timeout; on timeout the child is terminated and the page is marked failed
  (empty, retryable). The pool wait is now a per-page budget rather than a flat
  total, and `render_page_as_png` writes atomically so a lingering worker can't
  tear the PNG ([#20](https://github.com/jztan/pdf-mcp/issues/20)).

### Contributors
- @ebbsanchez — confirmed the bug on `develop` and supplied a minimal cache-only reproduction ([#17](https://github.com/jztan/pdf-mcp/issues/17))
- @VooDisss — diagnosed and fixed the Windows OCR failures (tessdata detection, cache poisoning, pool timeout, PDF validation) ([#18](https://github.com/jztan/pdf-mcp/pull/18)); root-caused the encrypted-PDF false-rejection and proposed the `needs_pass` short-circuit ([#19](https://github.com/jztan/pdf-mcp/issues/19)); reported the residual hung-worker case in the #18 review ([#20](https://github.com/jztan/pdf-mcp/issues/20))

## [1.19.1] - 2026-07-04
### Added
- `injection_in_hidden` (content-trust hidden-text hint) is now configurable: add your own, including non-English, prompt-injection phrases via `[content_trust].injection_phrases` in `config.toml`. They extend the built-in English list (never replace it). The count is recomputed from the cached scan on each read, so editing the list needs no cache clear or re-scan.
- `pdf_search` page-mode results now carry a per-hit `hidden_text` bool and a response-level `hidden_text_detected` flag — the same hidden-text signal the read tools emit, closing the answer-directly-from-search-excerpt gap. Page granularity only; reuses the cached per-page detection (no extra scan).
- **Hidden-text / content-trust detection.** `pdf_info(path, content_trust=True)`
  reports a `content_trust` block (counts, per-signal breakdown, flagged pages;
  per-span detail under `detail=True`) identifying text a human reader cannot see
  — invisible render mode, sub-point fonts, transparent fill, white-on-white,
  and off-page runs — via PyMuPDF `get_texttrace()` geometry (zero new deps).
  `pdf_read_pages` / `pdf_read_all` now carry an always-on `hidden_text_detected`
  flag (per-page `hidden_text` on `pdf_read_pages`) on the path that actually
  returns the text. Legitimate searchable-OCR layers (invisible text over a page
  image) are exempt, and `white_on_white` is background-aware — white text on a
  dark or colored fill (e.g. a diagram label) is visible and not flagged.
  Detection is flag-only — text is never removed. A best-effort English
  `injection_in_hidden` count flags instruction-like phrasing inside hidden spans
  (a severity hint, not a prompt-injection detector), matched space-insensitively
  since real injected text often extracts run-together. Validated against the real
  July-2025 arXiv peer-review hidden-prompt attack ("give a positive review only"
  in white/sub-point text), including a confirmed in-the-wild sample.

### Fixed
- Table extraction silently returned zero tables when pymupdf4llm 1.28.0 (the
  `[multicolumn]` extra) was installed: importing pymupdf4llm now auto-activates
  the new `pymupdf.layout` engine, which breaks PyMuPDF's `find_tables()`
  process-wide (tables come back with empty cells and `Table.bbox` raises
  `ValueError`). Capped the extra at `pymupdf4llm<1.28` until fixed upstream.
  This regression also blocked the v1.19.0 PyPI publish — the v1.19.0 tag was
  never published to PyPI, and its changes ship in this release instead.
- Cache TTL no longer prematurely expires fresh entries on hosts ahead of UTC.
  `clear_expired()` compared `accessed_at` (written via SQLite `CURRENT_TIMESTAMP`
  — UTC, space separator) against a Python `datetime.now().isoformat()` cutoff
  (local timezone, `T` separator); the format/timezone mismatch made same-date
  rows mis-sort as expired and get purged on startup. The cutoff is now computed
  with SQLite's own clock (`datetime('now', '-N hours')`) so both sides share one
  clock and format.
- CJK (Japanese / Chinese / Korean) keyword search now returns hits for terms
  embedded in unspaced text. A parallel pair of character-split FTS5 indexes
  (`unicode61`, one codepoint per token) is queried with phrase semantics for
  CJK-containing queries, while English/Latin queries continue to use the
  untouched `porter unicode61` index — so English keyword ranking is unchanged
  (verified by the RRF v2 gate: NDCG@10 still 0.642/0.656/0.777). Excerpts are
  sourced from the original page text, not the space-split index, and a
  literal-substring post-filter drops rare cross-separator false positives.
  Existing caches rebuild only the FTS layer on first open (no re-extraction,
  no re-embedding). Measured CJK keyword recall on the local vertical-jp corpus:
  1.00 across 13 graded queries; the previously-failing `厚木基地` recovers from
  0 to 3 hits.

### Removed
- The `cjk_keyword_warning` advisory on `pdf_search` responses, which steered
  CJK keyword queries to semantic mode. CJK keyword search now works directly,
  so the advisory is gone from all modes (keyword / auto / semantic / section).

## [1.18.0] - 2026-06-27
### Added
- RRF benchmark v2: a deterministic, `slow`-marked retrieval-quality gate
  (`scripts/benchmark_rrf.py --graded`) asserting keyword-mode NDCG@10 against a
  committed pre-CJK baseline, with a stemming/substring-targeted graded corpus.
  Guards the planned CJK FTS5 tokenizer change against silent English keyword
  regression. The gate runs against an isolated corpus-only cache so FTS5
  `bm25()` IDF is hermetic (unrelated cached PDFs no longer shift keyword
  ranking). One-time finding: hybrid/keyword/semantic NDCG = 0.767/0.625/0.656.

### Changed
- `pdf_read_pages` extraction skips the onnxruntime column detector on
  confidently single-column pages via a cheap block-geometry pre-gate, cutting
  the dominant first-extraction cost (~565 ms/216p with `[multicolumn]`) on
  single-column documents. Conservative by design — ambiguous or multi-column
  pages still run the full detector, so reading order is unchanged.

### Fixed
- URL downloads now default to the per-user cache root
  (`~/.cache/pdf-mcp/downloads`) instead of a fixed `/tmp/pdf-mcp/downloads`
  path, and honor `PDF_MCP_CACHE_DIR` like every other cache artifact. On
  shared hosts two local users no longer collide on the same `/tmp` path, and
  the cache-dir permission tightening is now fail-soft so a foreign-owned
  directory can't crash startup ([#15](https://github.com/jztan/pdf-mcp/issues/15)).
  Existing downloads under the old `/tmp` path are simply re-fetched on demand;
  no migration needed.
- URL downloads no longer fail TLS verification when a server issues a
  *relative* HTTP redirect. The IP-pinning path rewrites each request to the
  resolved IP, so httpx resolved a relative `Location` against the IP URL and
  dropped the hostname — the next hop then verified the certificate against the
  IP literal and failed with `CERTIFICATE_VERIFY_FAILED`. The redirect target
  is now resolved against the hostname-based URL; each hop is still
  re-validated and re-pinned, so SSRF / DNS-rebinding protection is unchanged
  ([#16](https://github.com/jztan/pdf-mcp/issues/16)).

### Contributors
- @Summer907 — reported per-user cache directory collision on shared hosts ([#15](https://github.com/jztan/pdf-mcp/issues/15))

## [1.17.0] - 2026-06-20
### Added
- Vertical-script (tategaki / 直排) reading-order reconstruction for Japanese
  and Chinese PDFs. Text laid out top-to-bottom in right-to-left columns is now
  recovered into correct reading order from PyMuPDF glyph geometry (no new
  dependency). Dense multi-article 広報/magazine pages are segmented into
  articles via page-layout rules, and decorative-font mojibake (glyphs with no
  Unicode mapping) is filtered. Works on academic papers, bulletins, and most
  dense layouts; pages delimited only by colored boxes/headers (not rules) and
  whole-page font mojibake remain known limitations. Validated against a
  Japanese coherence corpus (academic, bulletin, and magazine layouts);
  Traditional Chinese vertical is script-agnostic by the same geometry but is
  not yet validated against a corpus. Writing-mode detection short-circuits on a
  cheap CJK pre-gate so horizontal-only (e.g. Latin) PDFs skip the per-glyph
  layout parse this path would otherwise run on every page — the writing-mode
  step is ~2.9× faster on a non-CJK document (≈30% off the full reading-order
  extraction on a 216-page Latin synthetic), with classification unchanged on
  CJK pages.
- CJK (Japanese/Chinese/Korean) keyword-search advisory on `pdf_search`: queries
  containing CJK now carry a `cjk_keyword_warning` steering callers to
  `mode='semantic'` (FTS5 keyword matching is unreliable on unspaced CJK). New
  `pdf-mcp[cjk]` install extra. Warn-only — results, scoring, and mode are
  unchanged.
- `pdf_render_pages` now enforces a per-result transport byte budget: dense
  pages are auto-downsampled to fit (reported in `render_downsampled`), and
  pages that can't fit even at 72 DPI fall back gracefully to a full-res file
  reference (`render_oversized_pages`) instead of an opaque "result too large"
  failure. Each image block now reports its actual render DPI in `_meta.dpi`.
- `pdf_render_pages` region rendering: optional `clip=[x0,y0,x1,y1]` (page
  fractions, 0..1) renders a high-DPI crop of a single page's region — the way
  to read dense magazine pages that exceed the transport cap whole.

### Fixed
- Table detection no longer reports a false-positive "table" on dense prose
  pages. When PyMuPDF's table finder latches onto a page's entire body text
  block — common on vertical-script CJK and academic pages, where it emits
  phantom columns of broken (sometimes reversed) text — the result is now
  suppressed. A detection is dropped only when its bounding box spans at least
  80% of the page in *both* width and height; real tables fill at most one
  dimension, so genuine full-width or full-height tables are unaffected
  (corpus-calibrated: 2 of 96 detected tables dropped, both confirmed false
  positives).
- Embedding vectors are now L2-normalized in `embedder.encode`/`encode_query`
  for all models, restoring the `dot == cosine` contract that semantic-search
  scoring relies on. fastembed 0.8 returns unnormalized vectors for some models
  (e.g. `intfloat/multilingual-e5-large`, norm ~28 after its CLS→mean pooling
  change), which inflated semantic `score` values and left `low_confidence`
  permanently `False` for those models. The default `bge-small-en-v1.5` was
  unaffected (already unit-norm), so its results are unchanged.

### Security
- Floor `pydantic-settings>=2.14.2` (pulled in transitively via `fastmcp` →
  `mcp`) to clear GHSA-4xgf-cpjx-pc3j.

## [1.16.0] - 2026-06-12
### Added
- `server_info` tool: setup-time discovery of which optional features are
  installed (column-aware extraction, OCR, semantic search) and which
  configuration values are active (worker count, byte cap, cache settings).
  Lets callers branch on feature presence before attempting feature-dependent
  calls. Named without the `pdf_` prefix to signal that it operates on the
  server, not on a PDF. See tool description for the recommended call pattern.
- `pdf_read_pages` now parallelizes OCR (and, when it pays end-to-end, page
  rendering) across cache-miss pages with a process pool, controlled by an
  optional `PDF_MCP_MAX_WORKERS` env var (set to `1` to force sequential).
  Worker count is `min(cpu_count, pages, 8)`; SQLite writes stay in the parent.
  Measured OCR speedup is **~2–3x on typical real scanned documents** (UNLV/ISRI
  corpus), up to ~6x on very dense pages and ~1.3x on sparse/light scans —
  scaling with per-page OCR cost. See `benchmark_data/parallel_pages_results.md`.
- `scripts/benchmark_ocr_corpus.py` — parallel-OCR benchmark + accuracy check on
  the canonical UNLV/ISRI Tesseract corpus (downloads on demand into the
  gitignored `benchmark_data/.isri_cache/`); reports per-class speedup,
  parallel-equals-sequential verification, and word-recall vs ground truth.

### Fixed
- Text extraction no longer mis-reads sparse multi-block layouts column-major.
  v1.15.0's column-aware reading order treated *any* page with >1 detected
  column box as multi-column, so an academic paper's author/affiliation grid on
  the title page was read down each column — scrambling author order (e.g. the
  Transformer paper's first author came out as "Niki Parmar" instead of "Ashish
  Vaswani"). The column path now requires ≥2 *tall* boxes (each ≥25% of the
  tallest box's height); genuine text columns run most of the page height, while
  grid cells do not, so such pages fall back to positional sort. Reading-order
  benchmark is unchanged on two-column docs and flat on one-column docs. The
  extraction-logic version is bumped, dropping v1.15.0's scrambled title-page
  text, embeddings, and FTS rows so they re-extract on next read.

### Changed
- `pdf_read_pages` per-page OCR/render failures are now **isolated** instead of
  aborting the whole call: a failed OCR page returns empty `text` with
  `source="ocr_failed"`, and a failed render page is listed in a new
  `render_failed_pages` field with `render_id` omitted. Failures are not cached,
  so the page is retried on a later call.

### Security
- Pinned `pip>=26.1.2` in the `dev` extra to clear PYSEC-2026-196.
  `pip 26.1.1` was pulled into the locked environment transitively
  (`pip-audit` → `pip-api` → `pip`), so CI's `uv sync --frozen` +
  `uv run bash scripts/audit.sh` step kept failing on the seeded pip
  even though a fixed release exists. The explicit constraint forces
  `26.1.2` into `uv.lock`, so local preflight, `ci.yml`, and
  `publish-pypi.yml` all converge on the patched pip without growing
  the audit ignore list (the vuln has a real upstream fix).

## [1.15.0] - 2026-06-06
### Added
- `[multicolumn]` optional install extra
  (`pip install 'pdf-mcp[multicolumn]'`) enabling column-aware reading
  order for multi-column PDFs. It pulls `pymupdf4llm` (and transitively
  `pymupdf_layout` / `onnxruntime`), kept out of the base install to
  keep it light; without the extra, extraction falls back to the
  positional-sort path. The detector wrapper degrades to that fallback
  on any import, version-guard, or detection error, so the server runs
  identically whether or not the extra is installed.
- Reading-order fidelity benchmark
  (`scripts/benchmark_reading_order.py`,
  `benchmark_data/reading_order_corpus.json`): 22 two-column + 22
  one-column arXiv documents scored against READoc ground truth, with a
  PyMuPDF4LLM column-aware upper-bound reference. Committed baseline in
  `benchmark_data/reading_order_results.md`. New deterministic helpers
  (`normalize_tokens`, `reading_order_score`, `classify_columns`) are
  unit-tested.

### Fixed
- Multi-column reading order: `extract_text_from_page` sorted text
  blocks by position (`get_text("blocks", sort=True)`), which
  interleaved columns top-to-bottom on two-column PDFs and scrambled the
  text feeding search, excerpts, and embeddings. It now detects column
  boxes (via the optional `pymupdf4llm` detector) and extracts each
  column in reading order when more than one column is found;
  single-column pages keep the prior positional-sort path byte-for-byte.
  Reading-order fidelity vs READoc ground truth rose from **0.564 to
  0.816** on 22 two-column arXiv papers (one-column unchanged: 0.821 →
  0.836, no regression). Output stays plain text, so FTS / embeddings /
  paragraph-excerpt logic is unaffected; running headers and footers are
  retained (column boxes use zero header/footer margins).
- Cache invalidation on extraction-logic change: a new
  `PRAGMA user_version` marker (`_EXTRACTION_VERSION`) drops cached
  `page_text`, `page_embeddings`, and the FTS tables on upgrade so
  existing caches re-extract with column-aware reading order. Fresh
  databases are marked current immediately to avoid a spurious one-time
  re-extract on the second launch.

### Docs
- Browser demo (`pages/index.html`, served at `pdf-mcp.jztan.com`):
  fixed stale results after "Try another PDF". Reset cleared the input
  fields and payload vars but left the previous PDF's Step 2 (search)
  and Step 3 (read) results painted on screen, and loading a new PDF
  only repainted Step 1 — so the search/read panes and their `{ JSON }`
  panels kept showing the old document until a fresh query ran. A shared
  `resetSteps()` helper now clears both result panes, their JSON panels,
  the suggested chips, and the payload vars whenever a new PDF loads and
  on reset. Demo footer bumped to `v0.6.1`.
- README: appended `utm_source=github&utm_medium=readme&utm_campaign=pdf-mcp`
  to the six `blog.jztan.com` article links so GitHub README clicks are
  attributable in GA4 instead of folding into generic `github.com`
  referral traffic. Mirrors the redmine-mcp-server README convention.

## [1.14.0] - 2026-05-29
### Changed
- `FastMCP(instructions=...)` rewritten to sharpen routing for agents
  that have both pdf-mcp and an interactive PDF-viewer plugin
  installed: leads with the extraction/search niche, explicitly
  steers visual annotation / form-filling / signature workflows away
  to a viewer, surfaces `pdf_search` mode and granularity options,
  and inlines the 1-indexed-pages + mtime-cache + inline-error
  invariants so callers see them on every MCP `initialize` handshake.
  Untrusted-content warning preserved verbatim.
- `pdf_render_pages` now returns `mcp.types.ImageContent` blocks
  (was `fastmcp.utilities.types.Image`). Each block carries
  `_meta={"page": N}` so consumers can correlate images to pages
  without relying on positional alignment with
  `summary["pages_rendered"]`. Wire format is unchanged
  (`type=image`, `data=base64`, `mimeType=image/png`).
- Path/URL failures from `pdf_info`, `pdf_read_pages`, `pdf_read_all`,
  `pdf_search`, `pdf_get_toc`, and `pdf_render_pages` are now returned
  as inline `{"error", "hint"}` payloads in the tool result instead of
  raising `ValueError` / `FileNotFoundError` / `ConnectionError`.
  **Protocol-level behavior change:** the MCP response now carries
  `isError: false` (the tool call succeeded; the dict communicates the
  failure) where previously these errors produced `isError: true`.
  Agents that branched on `isError` for path/URL failures will silently
  see a "successful" response and must inspect `result.get("error")`
  instead. This aligns the path/URL path with the existing inline-error
  contract already used by other validators — callers should check
  `result.get("error")` on every tool response regardless of `isError`.
  `pdf_render_pages` wraps its error dict in a single-element list to
  match its list return type.
- **BREAKING**: `pdf_search` default `excerpt_style` changed from
  `"snippet"` to `"paragraph"`. Excerpts are now structural text blocks
  (the bullet, paragraph, or section that matched) instead of
  fixed-width windows. Callers that depend on the previous windowed
  snippet behavior should pass `excerpt_style="snippet"` explicitly.
  Benchmark: 97% vs 80% answer containment (n=30, 5 PDFs — research
  papers, surveys, exam guide), zero regressions.

### Added
- `pdf_search` gains an `excerpt_style` parameter: `"paragraph"`
  (default; see Changed) or `"snippet"` (legacy fixed-width window).
  Paragraph mode returns the PyMuPDF text block
  containing each hit instead of a fixed-width snippet window. On
  structured documents (bullets, numbered lists, headings), the result
  is typically more focused than snippet mode — just the unit that
  matched, not adjacent content. On long-form prose, the result may be
  longer than snippet mode, capped at 2000 chars with snippet fallback.
  Best results in `keyword` and `auto` (hybrid) modes; in hybrid mode,
  the FTS5 keyword excerpt anchors block selection via direct
  containment check, falling back to query-token overlap when the
  snippet text doesn't appear verbatim in any block. Pure `semantic`
  mode uses token overlap only, which may not align with the snippet a
  keyword search would highlight. Short blocks under 80 chars
  (headings, figure captions) are skipped in favor of substantive
  body blocks when available. On prose pages with prominent figure
  captions, the caption may be preferred over the body paragraph when
  both contain the query terms — the caption is orientational; for
  deeper context, use a follow-up `pdf_read_pages` call. Matches
  landing in the same text block are deduplicated (highest score kept).
  Response carries `"excerpt_style": "paragraph"` when paragraph mode
  is active; absent when `excerpt_style="snippet"` is passed explicitly.
  `granularity="section"` ignores the parameter.

### Security
- Bumped transitive `starlette` from 1.0.0 to 1.1.0 to address
  PYSEC-2026-161 (CI `pip-audit` failure).

## [1.13.1] - 2026-05-21
### Changed
- Release automation (`scripts/release.py`) reordered: the GitHub
  release is now created only after the `publish-pypi.yml` workflow
  reports success and the version is live on PyPI, so the `pip install`
  line in the release notes is never a lie. A new preflight step runs
  the same `pip-audit` invocation CI uses, so a vulnerability that
  would block publishing is caught locally before the tag is pushed.
  When the publish step does fail post-tag, the script now prints the
  exact recovery steps (rerun the workflow vs. burn the version)
  instead of exiting silently.
- The `pip-audit` ignore list now lives in a single
  `scripts/audit.sh`, invoked by `ci.yml`,
  `dependency-review.yml`, `publish-pypi.yml`, and the release
  preflight, so the four call sites cannot drift.

### Security
- Bumped `idna` 3.11 → 3.15 to clear CVE-2026-45409.
- Added `PYSEC-2025-183` (pyjwt, transitive via `mcp`, no upstream
  fix yet) to the pip-audit ignore list, alongside the existing
  `CVE-2026-4539` (pygments, dev-only) and `CVE-2026-3219` (pip,
  build-time only) entries.

### BREAKING
- `pdf_read_pages` response shape: per-image dicts now carry `image_id`
  (content-addressed basename) instead of `path` (absolute filesystem
  path), and the per-page `render_path` field is replaced by
  `render_id`. Rationale: API hygiene. The previous `path` field
  embedded the current cache directory, so the value was unstable
  across runs and across `PDF_MCP_CACHE_DIR` changes; the new IDs are
  stable opaque tokens. Callers that need bytes resolve the ID against
  `images_dir` / `renders_dir` from `pdf_cache_stats`, or call
  `pdf_render_pages` (which inlines PNG content blocks for vision
  models). No compatibility shim, since these keys have never
  appeared in a released version.

### Added
- `pdf_cache_stats` response now includes `images_dir` and
  `renders_dir` so callers can resolve the opaque `image_id` /
  `render_id` returned by `pdf_read_pages` to disk paths when they
  need to read bytes directly. The tool description marks
  `pdf_cache_stats` as cache diagnostics.
- `[limits].max_response_bytes` config option (default 200 KB, max 2 MB)
  capping `pdf_read_all` and section-granularity `pdf_search` response
  payloads. New response fields: `truncated`, `truncated_pages`,
  `truncated_bytes`, `bytes_returned`, `bytes_available`, `next_page`
  (on `pdf_read_all`) and `matches_omitted` (on section search).
- Untrusted-content security preamble on every MCP tool that returns
  PDF-derived text/OCR/section content, visible to non-Claude-Code
  clients via the tool `description` field.

### Security
- `url_fetcher` now rejects non-PDF content-types (`text/*`,
  `application/json`, image/audio/video, etc.) before buffering bytes.
- Expanded IPv6 SSRF deny list: `::ffff:0:0/96` (IPv4-mapped),
  `64:ff9b::/96`, `100::/64`, `2001:db8::/32`, `fd00:ec2::254/128`
  (AWS IMDS over IPv6), and `::/128` (unspecified). IPv4-mapped IPv6
  addresses are unwrapped and re-tested against the IPv4 deny list.
- `url_fetcher` now pins the DNS-resolved IP per redirect hop,
  closing the TOCTOU gap between SSRF validation and TCP connect.
- Cache directory is now `chmod 0o700` after creation (defense-in-
  depth). pdf-mcp's supported deployment is single-user, so this
  does not patch an in-scope threat — it tightens permissions to
  match `images/` and `renders/` which were already 0o700, and
  reduces blast radius if the supported model ever expands.

### Changed
- `PDF_MCP_CACHE_DIR` and `PDF_MCP_CACHE_TTL` environment variables
  are now honored at server startup (previously declared in the MCP
  registry manifest but not wired into the Python code). `CACHE_TTL`
  must parse as an integer in `[0, 8760]` hours (up to one year) —
  bad values fail loud at startup rather than silently falling back
  to the default.
- `pdf_read_all` now accepts `start_page: int` (default `1`) and
  echoes the post-clamp value in the response. The pre-existing
  `next_page` field in the response is now consumable: pass it back
  as `start_page` to resume the read on a clean page boundary.
  Previously `next_page` named a continuation cursor the tool had
  no parameter to accept, forcing callers to fall back to
  `pdf_read_pages` for the resume. A regression test enforces the
  invariant that iterating `start_page=next_page` covers every page
  exactly once.
- The MCP `initialize` handshake now reports pdf-mcp's `__version__`
  as `serverInfo.version`. Previously the field carried FastMCP's
  framework version (e.g. `3.2.4`) because no explicit `version=`
  was passed to `FastMCP(...)`, so MCP clients could not tell
  pdf-mcp releases apart from the handshake alone.
- SSRF rejection now surfaces a self-describing error
  ("URL host resolves to a blocked IP on the SSRF deny list (loopback /
  RFC 1918 / link-local / IMDS / IPv6 ULA): …") instead of the previous
  generic "URL does not point to a valid PDF file" wrapper, so security
  blocks are no longer indistinguishable from format problems or
  filesystem 404s.
- `URLFetcher.is_url` now recognises `http://` URLs as well as
  `https://`, routing them through the validator so callers get a clear
  "Only HTTPS URLs are supported" error rather than the misleading
  "PDF file not found" path-resolution error.
- `pdf_search` section-mode docstring clarifies that `matches_omitted`
  counts byte-cap drops only — drops caused by a low `max_results` are
  not counted there (re-query with a higher `max_results` to see them).
- `pdf_info` docstring clarifies that the `toc` field is gated by
  `toc_entry_count <= 50`, independent of the `detail` flag (which only
  controls per-page `text_coverage` arrays).
- `pdf_search` `@mcp.tool` description corrected from "keyword,
  semantic, or hybrid (RRF) modes" to "keyword, semantic, or auto
  (hybrid RRF) modes" — the public mode name is `auto`, `hybrid` is
  rejected. The runtime always accepted only `auto/keyword/semantic`;
  the description was wrong, so a caller reading the tool description
  would try `mode="hybrid"` and get an inline error.
- `pdf_search` and `pdf_info` tool descriptions now carry the
  `matches_omitted` byte-cap-only semantics and the `toc` ≤50 gating
  note. Previously these clarifications lived only in function
  docstrings, which FastMCP does not surface as `description=` on the
  wire — so LLM callers couldn't see them.

### Documentation
- Clarified `[limits].max_response_bytes` docstring: the cap bounds
  the text content field (`full_text` on `pdf_read_all`; section
  titles + overhead on section-mode `pdf_search`), not the wire-
  level MCP TextContent envelope. The envelope adds ~300–500 bytes
  of other response fields and JSON framing on top of the cap.

## [1.12.1] - 2026-05-12
### Fixed
- `pdf_search` `total_matches` in keyword mode could disagree with `len(matches)` after the 1.12.0 tokenisation fix — multi-word queries like `pgvector latency` returned 4 matches with `total_matches: 0` because the literal phrase didn't appear anywhere even though both tokens did. `total_matches` now equals `len(matches)` in every mode, and `get_fts_page_counts` counts token occurrences (not literal-phrase) so `page_match_counts` keeps its per-page intensity signal in keyword mode.
- Heuristic section detector emitted body paragraphs that started with a heading-shaped prefix (e.g. "Section 2: This paragraph discusses ...") as the section title, because the regex fired on the prefix even when the rest of the line was prose. A stricter `_looks_like_clean_heading` shape check (≤120 chars, no mid-string `. ` or `; `) now runs after the scored signals; candidates that fail it still produce a section boundary but with `title: None`.
- `pdf_search` section-mode previously inferred `title_source` from cached PDF metadata at response time, which meant a section search called before `pdf_info` populated the metadata cache reported `title_source: "heading_detected"` for every match — even when `derive_sections` actually took the TOC path. `title_source` is now set at detection time on the `Section` dataclass and persisted on the FTS row, so the field is correct regardless of call order.

### Added
- `pdf_search` hybrid-mode matches now carry per-match `low_confidence` (true when there's no keyword hit on the page AND the underlying semantic cosine is below `confidence_threshold` — pages with literal-term hits stay confident regardless of cosine) plus `semantic_score`, mirroring the semantic-mode flag added in 1.12.0. Response-level `all_results_low_confidence` and `confidence_threshold` are present in both modes. Matches are NOT dropped when low-confidence — agents decide whether to surface "couldn't find it but here's the closest" vs "couldn't find it."
- `pdf_search` section-mode matches now carry a `title_source` field: `"toc"`, `"heading_detected"`, or `null`. Sections with `title_source: null` also have `title: null` so agents can show the page range without rendering a synthesised label.
- Property test `test_total_matches_equals_len_matches_property` asserts the invariant `len(matches) == total_matches` across all modes × queries (including multi-word tokenised queries), so a future regression fails CI.

### Changed
- Semantic-mode `all_low_confidence` renamed to `all_results_low_confidence` for parity with the new hybrid-mode field.
- New `title_source UNINDEXED` column on `pdf_section_fts`. Pre-1.12.1 section indexes are dropped and recreated on first launch (FTS5 does not support `ALTER ADD COLUMN`); sections re-index lazily on the next section-mode call per PDF.

### Docs
- Browser demo (`pages/index.html`, served at `pdf-mcp.jztan.com`): search mock now tokenises queries (whitespace AND), counts token occurrences for `page_match_counts`, and sets `total_matches = matches.length` to mirror the server's 1.12.1 keyword path. Demo footer bumped to `v0.4`.

## [1.12.0] - 2026-05-12
### Fixed
- `pdf_search` hybrid mode used to return a stale, pre-fusion `total_matches` (and `page_match_counts`) alongside the post-RRF matches array, producing self-contradicting payloads like `matches=[5 items], total_matches=0`. Both fields are now recomputed from the fused result set. Semantic mode now includes `total_matches`/`page_match_counts` so the schema is consistent across all three modes.
- `pdf_search` keyword mode was effectively phrase-only because `_escape_fts5_query` wrapped the entire query in double-quotes. Multi-word queries like `"pgvector latency"` returned zero matches when the words appeared on the same page but non-contiguously. Queries are now tokenised; pages must contain all tokens (implicit FTS5 AND) and BM25 still ranks by combined frequency.
- `pdf_search` auto mode crashed with a `ToolError` when fastembed was installed but the embedding model could not be loaded (offline machine, HF outage, etc.). It now degrades to keyword and surfaces `semantic_unavailable=true` plus a `semantic_unavailable_reason` string.
- Heuristic section detector emitted body-paragraph snippets as section titles when a line started with a heading-shaped prefix (e.g. "Section 2: This paragraph discusses ..."). Lines longer than 200 chars are now rejected as heading candidates so no spurious sections are produced.

### Changed
- **BREAKING**: `pdf_info.text_coverage` shape changed from `list[{page, text_chars, raster_images}]` to a compact dict. By default it now contains only a constant-size `summary` (page-count rollups + truncated OCR candidate list) so payload size stays bounded regardless of page count — a 3000-page PDF no longer ships ~6000 ints just for coverage. Pass `pdf_info(path, detail=True)` to opt into the per-page parallel arrays `text_chars_per_page` and `raster_images_per_page`.

### Added
- Per-match `low_confidence` flag plus response-level `all_low_confidence` and `confidence_threshold` on `pdf_search` semantic-mode responses, so agents can decide whether to trust top-k semantic results below the cosine threshold.

### Docs
- README: updated the `pdf_info` description to reflect the new `text_coverage` shape (summary by default, per-page arrays under `detail=True`).
- Browser demo (`pages/index.html`, served at `pdf-mcp.jztan.com`): mock response and coverage visualizations migrated to the new compact `text_coverage` shape; demo footer bumped to `v0.3`.

## [1.11.0] - 2026-05-09

### Added
- **Bring Your Own Model (BYOM)** — embedding model is now configurable via the `[embedding] model = "..."` setting. Four models validated: `BAAI/bge-small-en-v1.5` (default), `BAAI/bge-large-en-v1.5`, `mixedbread-ai/mxbai-embed-large-v1`, and `nomic-ai/nomic-embed-text-v1.5`. See `docs/embedding-models.md` for MTEB scores and trade-offs.
- `model_name` threaded through `pdf_search` and `pdf_cache_stats` responses so agents can verify which embedding model produced a given result.
- `model` column on `page_embeddings` cache table — switching models evicts stale rows automatically (no manual cache clear needed).
- Embedding-model benchmark script (`scripts/bench_embedding_models.py`) with MRR + latency gate, summary tables, and markdown export. Used to validate the four supported models before shipping.
- `embedding_model` property on `Config` (renamed `MODEL_NAME` → `DEFAULT_MODEL`).

### Fixed
- `embedder` batch_size lowered to 8 (fastembed default is 256) to prevent OOM and hang on long-context models like `nomic-embed-text-v1.5` (8192-token window) when processing 75-page PDFs. First capped at 16 (68772e1), then lowered to 8 after 16 still hung nomic (17db1ef).

### Changed
- Bumped `pip` to 26.1.1 and `python-multipart` to 0.0.27 (transitive dep updates).

## [1.10.0] - 2026-05-03
### Added
- `pdf_search` gains `granularity="section"` parameter — returns matching *sections* instead of pages, ranked by BM25 over section text. Section boundaries come from the PDF's TOC when present (~95% of academic PDFs); otherwise from a new 7-signal heuristic detector that combines font-face delta, bold detection, vertical whitespace gap, top-of-page position, heading regex, capitalization, and line length. Default `granularity="page"` preserves existing behaviour byte-for-byte. Response shape: `{"sections": [{"section_id", "title", "start_page", "end_page", "score"}], "search_mode": "section", "total_sections": int}`.
- `pdf_mcp.section_detector` module — new public module exposing `Section` dataclass, `detect_boundaries(pdf_path)` (heuristic detector), `extract_toc_sections(doc)` (TOC-derived), and `derive_sections(pdf_path)` (TOC-first dispatcher with heuristic fallback). Validated on three real arxiv PDFs: F1 0.80–0.94 detector quality; page-mode agents save 1–9 `pdf_read_pages` tool calls per query on multi-page sections (9.46 average on a 75-page paper).
- `pdf_section_fts` virtual table in SQLite cache, parallel to `pdf_search_fts`. Section indexing is lazy: populated on the first `pdf_search(granularity="section")` call per PDF, reused across subsequent calls.
- Cache methods: `index_sections(path, sections)`, `search_section_fts(path, query, max_results)`, `get_section_fts_coverage(path)`.

## [1.9.0] - 2026-04-19
### Added
- `pdf_render_pages(path, pages, dpi=200)` — new MCP tool that renders PDF pages as PNG images returned inline as MCP image content blocks; intended for vision-capable models that need to *see* page content (diagrams, handwriting, scanned pages). First element of the response is always a JSON summary block; subsequent elements are one image per page. DPI clamped to `[72, 400]`; up to 5 pages inline per call (`truncated_render: true` when truncated). Does not run OCR — tools are orthogonal.
- `pdf_read_pages` gains `ocr=True` / `ocr_lang="eng"` parameters — runs Tesseract OCR on pages that have no extractable text; OCR'd text is written to cache with `source='ocr'` and becomes instantly searchable via `pdf_search`. Requires system Tesseract (`brew install tesseract` / `apt install tesseract-ocr`). Pre-flight check returns a clean error with install hint if Tesseract is missing. Capped at 20 pages per call (`truncated_ocr: true` when truncated).
- `pdf_read_pages` gains `render_dpi` parameter — attaches a `render_path` (PNG on disk) alongside extracted text for each page; uses the same `page_renders` cache as `pdf_render_pages` (bidirectional: either tool populates the cache, either reads it).
- `pdf_info` gains `text_coverage` field — per-page `{page, text_chars, raster_images}` list letting agents identify OCR candidates without reading page content. Computed in the same parse pass as metadata; zero additional cost on cached calls. Pre-v1.9.0 cached rows are backfilled lazily on the next `pdf_info` call without requiring a cache clear.
- `pdf_search` matches now include a `source` field (`"extracted"` or `"ocr"`) so agents can tell when a match came from OCR text (lower confidence, worth cross-checking with `pdf_render_pages`).
- `page_renders` table in SQLite cache — stores rendered PNGs keyed on `(file_path, page_num, dpi)` with mtime-based invalidation and orphan guard (old PNG unlinked on path change). `renders_dir` (`~/.cache/pdf-mcp/renders/`) kept separate from `images_dir`.
- `source` column on `page_text` — `'extracted'` (default) or `'ocr'`; schema migration is additive (existing rows get `'extracted'` via `DEFAULT`).
- OCR requires only system Tesseract — no additional Python packages (`brew install tesseract` / `apt install tesseract-ocr` / [Windows installer](https://github.com/UB-Mannheim/tesseract/wiki)).

### Fixed
- `pdf_render_pages` raised `Output validation error: outputSchema defined but no structured output returned` in FastMCP 3.x when deployed to Claude Desktop. FastMCP infers an `outputSchema` from `list[Any]` and then rejects `ImageContent` blocks as non-serializable JSON. Fixed by setting `output_schema=None` on the decorator to opt out of schema generation for tools that return mixed content types.

### Changed
- `pdf_cache_stats` now includes `total_renders` count and adds render PNG sizes to `cache_size_bytes`.
- Cache housekeeping (`_invalidate_file`, `clear_expired`, `clear_all`) extended to delete render PNGs and `page_renders` rows.

### Tests
- 87 new unit tests across `test_pdf_reader.py` and `test_server.py` covering: `page_renders` cache CRUD + housekeeping, `source` column on `page_text`, `text_coverage_json` on `pdf_metadata` (including lazy backfill), `render_page_as_png` extractor (dimensions, permissions, orphan guard), `check_tesseract_available` (mock subprocess), `pdf_info` text_coverage shape + caching + 500-page performance bound (<2 s), `pdf_read_pages` render path (cache hit, DPI clamp, bidirectional), `pdf_render_pages` (summary block, image blocks, truncation, orthogonality with OCR, error in summary), `pdf_read_pages` OCR path (Tesseract pre-flight, cache hit, empty result, native-text skip, `MAX_OCR_PAGES_LIMIT`, lang forwarding, FTS integration), `pdf_search` source field (all return paths).
- New `tests/test_integration.py` — end-to-end tests using a synthetically scanned PDF (Pillow-rendered text embedded as raster): scan detection runs unconditionally; OCR extraction, FTS searchability, and render validity tests skip gracefully when Tesseract is not installed.

### Security
- URL fetching is now HTTPS-only — `http://` URLs are rejected with an actionable error message. Previously both schemes were accepted.
- SSRF private-IP check replaced with an explicit, auditable CIDR block list (`127.0.0.0/8`, `10.0.0.0/8`, `172.16.0.0/12`, `192.168.0.0/16`, `169.254.0.0/16`, `0.0.0.0/8`, `::1/128`, `fc00::/7`, `fe80::/10`) checked with IP-version-aware matching. Previously used Python's `is_private`/`is_loopback` properties whose semantics shifted between Python versions.
- New optional access-control config at `~/.config/pdf-mcp/config.toml` — `[paths]` allow/deny rules for local file sources and `[urls]` allow/deny rules for URL hosts. Rules use shell-glob patterns; deny wins on conflict; `~` is expanded; path matching operates on the real (symlink-resolved) path to prevent traversal bypasses. The SSRF floor (HTTPS-only + CIDR blocks) is always enforced regardless of config. Missing config = permissive; malformed config = server refuses to start (never silently falls back to permissive).
- CI now installs via `uv sync --frozen` (replacing `pip install -e .[dev]`) so the committed `uv.lock` is enforced on every build — dependency drift fails loudly.

---

## [1.8.0] - 2026-04-16
### Changed
- `pdf_search` gains a `mode` parameter: `"keyword"` (default, existing behaviour), `"semantic"` (embedding-based), or `"auto"` (hybrid RRF — runs both and fuses results)
- In hybrid mode (`mode="auto"`), keyword and semantic results are fused via Reciprocal Rank Fusion (RRF, k=60); `search_mode` field in the response reflects which path ran (`"keyword"`, `"semantic"`, or `"hybrid"`)
- `index_used` boolean replaced by `search_mode` string across all `pdf_search` response shapes
- Semantic-only and hybrid responses omit `total_matches`/`page_match_counts` (FTS5 counts are not meaningful for embedding-ranked results)
- `pdf_semantic_search` tool removed — all search modes are now available through `pdf_search`; tool count is 7

### Added
- `_rrf_fuse()` helper in `server.py` — merges two ranked lists using RRF scoring; covered by unit tests
- Hybrid mode falls back to keyword-only when `fastembed` is not installed, with `search_mode: "keyword"` in the response
- `scripts/benchmark_rrf.py` — agentic benchmark verifying hybrid search quality on real public PDFs (arXiv 1706.03762, 2005.14165), organized into 3 task groups mirroring how AI agents use search: Q&A (metric: MRR; scenarios 1a precise factual, 1b conceptual, 1c mixed/router-trap), Context Building (metric: Recall@K; scenarios 2a clustered pages, 2b scattered pages / true fusion), and Navigation (metric: Recall@1; scenarios 3a exact section heading, 3b cross-reference by concept); every scenario includes a router comparison column; latency measured per task group (3 warm-cache runs, median); k-sensitivity sweep on scenario 1b (k=10,30,60,120); outputs JSON + plain-text reports to `benchmark_results/`
- `benchmark_data/ground_truth.json` — manually annotated ground truth (PDF URLs, queries, relevant page sets) for all 7 benchmark scenarios; stable across runs

### Tests
- 204 new server tests covering `mode="keyword"`, `mode="semantic"`, `mode="auto"` paths, RRF fusion correctness, fastembed-absent fallback, and `_rrf_fuse()` unit tests
- `pdf_semantic_search` test class removed (functionality now tested via `pdf_search` mode tests)

---

## [1.7.0] - 2026-04-05
### Changed
- `pdf_info` no longer returns the full `toc` array when a document has more than 50 TOC entries (~1000 token budget); instead returns `toc_entry_count` and `toc_truncated: true` — call `pdf_get_toc` to retrieve the full outline. PDFs with ≤50 entries continue to include `toc` inline. This prevents PowerPoint-exported PDFs (one bookmark per slide) from producing 10k+ token responses.

### Added
- `pdf_semantic_search(path, query, top_k=5)` — new MCP tool that finds the most relevant PDF pages by meaning, not keywords; searching "revenue growth" matches pages about "sales increase" or "financial performance"
- Embeddings generated locally using `BAAI/bge-small-en-v1.5` (384-dim, ONNX Runtime via `fastembed`) — no external API or GPU required
- Embeddings cached in SQLite as raw `float32` BLOBs; first call for a document indexes all pages (e.g. ~291 ms for a 200-page PDF); subsequent queries rank in under 5 ms
- Response includes `results` (page, score, snippet), `total_pages_searched`, `embedding_cache_hits`, `embedding_cache_misses`, and `model` fields
- `embedding_pages` field in `pdf_cache_stats` response
- `[semantic]` optional install extra: `pip install 'pdf-mcp[semantic]'`; server starts and all existing tools work without it
- Clear `ImportError` with install hint returned from `pdf_semantic_search` when `fastembed` is not installed

### Fixed
- Automatic SQLite schema migration on startup: stale `page_tables`, `pdf_metadata`, and `page_text` tables (created by versions before v1.5.0) are silently dropped and recreated, preventing `no such column: data` errors for users upgrading from v1.4.0 or earlier
- `page_embeddings` is protected from unnecessary drops during migration — only dropped if its own schema is broken, preserving cached embeddings across upgrades

### Changed
- Cache invalidation, `clear_all()`, and `clear_expired()` now also remove stale `page_embeddings` rows

### Tests
- 22 new tests: 4 unit tests for `embedder.py` (all mocked — no model download), 8 cache tests (`TestPageEmbeddingsTable`, `TestPageEmbeddingsCRUD`, `TestPageEmbeddingsLifecycle`), 11 server integration tests (`TestPdfSemanticSearch`) covering cache miss/hit lifecycle, empty-page exclusion, score ordering, `top_k` clamping, and missing-dependency error path
- 7 new migration tests: `TestGetColumns` (2) verifying the `_get_columns` helper; `TestSchemaMigration` (5) covering stale-schema drop-and-recreate for `page_tables`, `pdf_metadata`, `page_text`, and both paths of the `page_embeddings` guard (preserve valid, recreate broken)

## [1.6.0] - 2026-03-27
### Security
- Pin all GitHub Actions to exact commit SHAs to prevent tag-hijacking supply-chain attacks
- Add `pip audit` step to CI and publish workflows to catch known CVEs on every build
- Add `dependency-review.yml` workflow to block high-severity dependencies and denied licenses on PRs
- Add `permissions: contents: read` to all workflows (least-privilege)
- Add `pip-audit` to dev dependencies
- Commit `uv.lock` for reproducible builds (removed from `.gitignore`)

### Changed
- `pdf_search` now uses a SQLite FTS5 full-text index with Porter stemming and BM25 relevance ranking
- First search builds the FTS5 index (same cost as before); every subsequent search is O(log N) instead of O(N) page scan
- Results are ordered by BM25 relevance score rather than page number
- Response schema: `page_match_counts` replaces `pages_with_matches`; each match now includes a `score` field; new `index_used` flag; `total_matches` is always accurate (no early-exit truncation)
- Graceful fallback to Python scan when FTS5 is unavailable (older SQLite builds)

### Added
- `fts_indexed_pages` field in `pdf_cache_stats` response
- Empty/whitespace query validation in `pdf_search` (returns error before opening PDF)

### Tests
- 35 new cache unit tests (`TestFTS5Cache`) covering FTS5 index population, deduplication, invalidation, and fallback behaviour
- 18 new server integration tests (`TestPdfSearchFTS5`) covering fully-indexed, cold/partial, and Python-fallback search paths
- `scripts/compare_search.py`: standalone comparison report proving BM25 ranking, Porter stemming, and ≥3× performance improvement over Python scan

## [1.5.0] - 2026-03-21
### Added
- `pdf_read_pages` now always includes per-page `tables` and `table_count` fields in each page dict, mirroring the existing `images`/`image_count` pattern
- New `total_tables` field in `pdf_read_pages` response (sum of `table_count` across all pages)
- Table extraction uses PyMuPDF's `find_tables()` with visible-line detection; pages without detectable borders return `tables: []`
- Table cache layer in SQLite (`page_tables` table) with the same mtime-based invalidation as text and image caches; empty-list sentinel prevents redundant re-extraction on tableless pages

### Fixed
- Suppress PyMuPDF/SWIG `DeprecationWarning` (`builtin type swigvarlink has no __module__ attribute`) that leaked noisy output to MCP clients on every server start and shutdown

## [1.4.0] - 2026-03-14
### Changed
- `pdf_read_pages` now saves images as PNG files to `~/.cache/pdf-mcp/images/` and returns file paths instead of inline base64 data
- Image cache entries store file paths in SQLite instead of base64 blobs, significantly reducing database size
- Cache `get_stats()` reports combined SQLite + image directory size
- `pdf_read_pages` now always includes per-page `images` and `image_count` fields in each page dict
- New `total_images` field in `pdf_read_pages` response
- `pdf_read_all` docstring updated to direct users to `pdf_read_pages` for images

### Removed
- **BREAKING**: `pdf_extract_images` tool removed — use `pdf_read_pages` (images are now always included per-page)
- **BREAKING**: `include_images` parameter removed from `pdf_read_pages` — images are always returned

### Fixed
- Image files are now properly cleaned up on cache clear, expiration, and invalidation
- Expired cache entries are automatically pruned on server startup

### Tests
- Increase test coverage from 96% to 99% (184 tests)
- Add sentinel caching edge-case tests (DB migration, FileNotFoundError handling)
- Add extractor tests for RGBA format, unknown format, and save failure paths
- Add url_fetcher tests for cache hit, clear, SSRF, streaming size limit, and redirect edge cases
- Add server tests for `MAX_PAGES_LIMIT` truncation and `pdf_read_all` cache hit
- Add `parse_page_range` trailing comma test

## [1.3.0] - 2026-03-08
### Fixed
- PDF validation bypass: `.pdf` URL extension no longer skips magic-bytes (`%PDF`) verification when Content-Type is non-PDF

### Tests
- Add regression tests for `.pdf` URL returning HTML content (direct and via redirect)
- Add positive tests for valid PDFs served with incorrect or missing Content-Type headers
- Add `_resolve_path` tests for URL error handling (HTTPStatusError, HTTPError, ValueError) and relative path resolution
- Add search excerpt test for word-boundary adjustment and ellipsis truncation
- Add test for cached image retrieval in `pdf_read_pages`

### Changed
- Migrate from `mcp` SDK (FastMCP v2) to standalone `fastmcp` v3 package (`fastmcp>=3.0.0`)
- Switch code quality tooling from `ruff` to `flake8` + `black` (line-length 88)
- Remove unused `extract_text_with_coordinates` import from `server.py`
- Remove unused local variables in `extractor.py` image extraction

### Performance
- Remove redundant `doc.extract_image()` call in `extract_images_from_page()` that decoded every image twice; `Pixmap` constructor handles errors via existing try/except

### Tests
- Replace weak `TestExtractImagesColorFormats` with comprehensive `TestExtractImagesFromPage` covering output structure, CMYK→RGB conversion, error handling with logging, and multi-image indexing

## [1.2.0] - 2026-02-24
### Added
- SSRF prevention: block private/reserved IPs, localhost, and link-local addresses in URL fetcher with DNS resolution validation
- Prompt injection mitigation: `content_warning` fields on all tool responses returning untrusted PDF content
- Input validation: clamp `max_pages` (500), `max_results` (100), `context_chars` (2000), `max_images` (50) to prevent resource exhaustion
- Download size limit: 100MB max enforced via streaming downloads
- `.pdf` extension validation on local file paths
- Secure file permissions: `0o700` on cache directory, `0o600` on downloaded files

### Fixed
- SSRF TOCTOU vulnerability: redirects are now validated per-hop before connecting, preventing redirects to private/internal IPs
- `file_size_bytes` missing from cached `pdf_info` responses (schema mismatch between cached and uncached)
- sqlite3 `DeprecationWarning` on Python 3.12+ in `cache.clear_expired()` datetime handling
- Overly broad `except Exception` in image extraction narrowed to specific exception types with logging
- Local file path disclosure removed from `pdf_info` responses and error messages

### Changed
- URL cache filenames now use SHA-256 instead of MD5
- HTTP downloads use streaming with manual redirect handling instead of buffered response

## [1.1.2] - 2026-02-07

### Fixed
- `pdf_cache_clear` now returns actual cleared file count instead of `-1` sentinel value
- URL fetch errors now return clear, actionable error messages for LLMs instead of raw httpx exceptions
- Release script now bumps `__init__.py` version alongside other version files

## [1.1.1] - 2025-02-01

### Added
- MCP Registry support with `server.json` configuration
- Registry ownership declaration in README

## [1.1.0] - 2025-01-31

### Added
- Codecov integration for test coverage reporting
- Coverage badge in README

### Changed
- Publish workflow now runs tests with coverage
- Added pytest-cov to dev dependencies

## [1.0.0] - 2025-01-28

### Added
- Initial release
- 8 MCP tools for PDF processing:
  - `pdf_info` - Get document metadata, page count, TOC
  - `pdf_read_pages` - Read specific pages with caching
  - `pdf_read_all` - Read entire document (small PDFs)
  - `pdf_search` - Full-text search within PDF
  - `pdf_get_toc` - Get table of contents
  - `pdf_extract_images` - Extract images as base64
  - `pdf_cache_stats` - View cache statistics
  - `pdf_cache_clear` - Clear cache entries
- SQLite-based persistent caching
- URL support for remote PDFs
- Automatic cache invalidation on file changes
- Comprehensive test suite (18 tests)

# AI transparency: disclosure, marking, verification

AFIR's output is text. Some of that text is drafted by a large language model and some is computed by deterministic rules. This document covers how each artifact says which is which, to a person and to a machine, and how a copy is checked later. It is the engineering reference behind the EU AI Act Article 50 controls. The staff-facing guide is [`docs/ai-disclosure-guide.md`](../ai-disclosure-guide.md).

Code: `src/ai_provenance.py` (pure, no I/O). Tests: `tests/test_ai_provenance.py`, plus the UI assertions in `tests/test_webui.py` and the assistant journal test in `tests/test_knowledge_api.py`.

## 1. What is AI-generated

| Stage | Drafted by | Marked as |
|---|---|---|
| understanding (entities, window, hypotheses) | LLM | `ai_stages` in the manifest |
| query_generation (source choice, query text) | LLM, then deterministic guards | `ai_stages` |
| correlation, verdict, conditions, evidence | deterministic engine | `deterministic` sections |
| anomaly_detection | LLM | `anomalies.provenance = ai_generated`, plus a per-anomaly `provenance` in the JSON and CSV exports |
| report narrative sections | LLM | `ai_generated` sections |
| report backfill, the fallback report, every engine-built section | deterministic | `deterministic` sections |
| knowledge-pack assistant proposals | LLM | "AI-proposed" in the UI; `reason="assist"` in pack history; a `knowledge_assist_applied` audit-journal entry with `authored_by: assistant` and `human_edited` |

**Provenance is stamped by the engine from the code path, never by the model.** `ReportGenerationModule.generate` stamps whatever `_narrate_sections` returns as `ai_generated` *before* backfill and the timeline attach. Everything the engine adds afterwards is stamped `deterministic`. `ReportSection` carries no provenance field, because it is also the LLM's output schema and a field there would be one the model fills in.

The report as a whole is always `content_class: ai_assisted`, since the upstream stages are model-drafted even when the narrative fell back. `narrative` says whether any section text is model-drafted.

## 2. Visible disclosure (Art. 50, transparency to users)

All of it is plain text: no notice relies on colour or an icon alone.

- **Report (Markdown, HTML, UI, PDF):** an `AI disclosure:` paragraph directly under the title. `AI-generated:` sits under each model-drafted section, and `Computed:` under a deterministic subsection nested in a model-drafted one. Labels are emitted at render time and never written into `section_title`, because `_order_sections` matches titles by keyword. `markdown_to_html` renders both as `<p class="ai-disclosure|ai-label" role="note">`.
- **Report tab:** `#repAiNotice`, filled from the `view` payload's `ai_provenance` summary (the section count, model and signed state). A report written before this existed says it has no provenance record. The `Verify provenance` button calls `GET …/provenance`.
- **Gate panel:** `#gateAiNotice` is shown for the four `AI_STAGES` (the JS list is asserted equal to `ai_provenance.AI_STAGES`).
- **Knowledge assistant:** `#pkAiNotice` above every proposal.
- **Navigation rail:** a standing one-line notice.
- **Email delivery:** the body carries the disclosure and the manifest digest, plus an `X-AI-Content: ai-assisted` header.

The disclosure is printed whether or not machine-readable marking is enabled.

## 3. Machine-readable marking (Art. 50(2))

One manifest per report, schema `afir.ai-provenance/v1`:

```json
{"schema": "afir.ai-provenance/v1", "system": "AFIR", "incident_id": "…",
 "generated_at": "…", "content_class": "ai_assisted", "narrative": "ai_generated",
 "model": "…", "ai_stages": ["understanding", "query_generation",
 "anomaly_detection", "report_generation"], "human_guidance_applied": false,
 "review_required": true,
 "sections": [{"title": "…", "provenance": "ai_generated", "sha256": "…"}, …],
 "anomalies": {"count": 3, "provenance": "ai_generated", "sha256": "…"},
 "artifacts": {"md": {"sha256": "…"}, "pdf": {"sha256": "…"}},
 "integrity": {"digest": "…", "alg": "HMAC-SHA256", "signature": "…", "key_id": "…"}}
```

Where it is embedded:

| Artifact | Carrier |
|---|---|
| `fraud_report_<id>.md` | last line: `<!-- afir:ai-provenance {…} -->` (never rendered) |
| `fraud_report_<id>.pdf` | Info keys `/AFIR_AIProvenance` (the manifest) and `/AFIR_AIProvenanceDigest`; `/Subject`, `/Keywords` (`ai-generated-content; ai-assisted; …`), `/Lang` |
| standalone HTML | `<meta name="ai-content" content="ai-assisted">` + `<script type="application/json" id="afir-ai-provenance">` |
| `incident_<id>.json` export, `format=json` | top-level `ai_provenance` |
| CSV export | a `Provenance` column per anomaly |
| ledger | `fraud_report_<id>.provenance.json`, through the storage seam, owner-scoped like every other artifact |
| file / API delivery | the ledger file beside the report / an `ai_provenance` form field |

**Digests are never circular.** The Markdown digest covers the text without its own manifest line. The PDF digest covers the decoded page content streams, which survive the metadata rewrite that embeds the manifest. Section digests cover `section_title` + `content` with the provenance stamps stripped. The anomaly digest covers the `model_dump()` list without stamps.

**Integrity.** `integrity.digest` is SHA-256 over the canonical JSON (sorted keys, no whitespace) of the manifest without `integrity`. When the env var named by `report_generation.provenance.signing_key_env` (default `AFIR_PROVENANCE_KEY`) is set, `signature` is HMAC-SHA256 over the same bytes. `key_id` is the configured value or `sha256:<first 12 hex of the key's hash>`. The key is read from `os.environ` directly and is not offered as a per-caller credential: a caller must never be able to sign.

**Key rotation.** Set a new key and a new `key_id`. Reports signed under the old key then verify `signature: invalid` against the new one, so keep the old key available to the offline verifier (`--key-env`) for as long as those reports must be checked.

Config (`report_generation.provenance`, all `live`, editable in the Configuration tab):

```yaml
provenance:
  enabled: true                       # false = no manifest; the disclosure still prints
  signing_key_env: AFIR_PROVENANCE_KEY
  key_id: ""
```

## 4. Verification (detection)

- `GET /api/v1/{jobs/<job_id>|incidents/<incident_id>}/provenance` returns the ledger entry with `checks: {manifest_intact, signature}`, read through the same owner views as the report.
- `POST /api/v1/provenance/verify` takes a PDF, Markdown, HTML or JSON artifact (multipart `file`, JSON `content`/`content_base64`, or a raw body). The result `status`:

| status | meaning |
|---|---|
| `verified` | manifest intact, content digests match, signature valid, ledger agrees |
| `verified_unsigned` | the same, but no signature (or no key on this server) |
| `unknown_to_ledger` | intact, but no ledger entry the caller may see |
| `signature_invalid` | the body is intact but was signed by another key |
| `modified` | a content digest, the manifest body or the ledger disagrees; `modified_sections` names the sections when the artifact holds them |
| `no_marker` | no AFIR manifest in the file |

- `scripts/verify_provenance.py <file>… [--ledger DIR] [--key-env NAME]` runs the same check offline. It exits 0 only when every file is `verified` or `verified_unsigned`.

What the marker cannot do:
- Text copied out of a report loses the marker. The ledger and the digests are how a copy is traced back.
- HTML is derived from the Markdown, so its content is not separately digested; its embedded manifest is checked against the ledger.
- A manifest is a statement by this server. Without a signing key it is tamper-evident only against a reader who cannot also rewrite the ledger.

## 5. Accessibility (EN 301 549 / WCAG 2.1 AA)

The PDF is rendered by open-source reportlab, which **cannot produce a tagged PDF**. The **standalone HTML report is therefore the accessible format of every report** (a WCAG "conforming alternate version"): `lang="en"`, a `<title>`, a `<main>` landmark, a real heading hierarchy, and notes as text. The Report tab labels that download "HTML (accessible)". The PDF still carries a title, a language, the metadata and the visible notices.

Checklist (EN 301 549 clause 9 for the UI, clause 10 for documents), with each item's status:

| Requirement | Where | Status |
|---|---|---|
| 1.1.1 non-text content | icons sit beside a text label; the PDF logo is decorative | to confirm in the manual pass |
| 1.3.1 info and relationships | real headings, lists and tables in the HTML report; notices are `role="note"` | met (asserted by tests) |
| 1.4.1 use of colour | every AI notice is text; the coloured border only reinforces it | met (asserted by tests) |
| 1.4.3 contrast | notices use `--text` on `--surface-2` in both themes | to measure in the manual pass |
| 2.1.1 keyboard | segmented controls are real radios; buttons are `<button>` | to confirm in the manual pass |
| 2.4.2 page titled | HTML report `<title>`, PDF `/Title` | met (asserted by tests) |
| 3.1.1 language of page | `lang="en"` on both documents, `/Lang` in the PDF | met (asserted by tests) |
| 4.1.2 name, role, value | notices `role="note"`; toggles carry `aria-pressed` / `aria-label` | to confirm with a screen reader |
| clause 10 PDF tagging (PDF/UA) | the PDF | **not met**: covered by the HTML conforming alternate; tracked as a known limitation |

Re-run the manual pass (keyboard only, a screen reader reading the disclosure first, contrast in both themes) on every release that changes `src/ui/` or the report renderers, and record it in the release notes.

## 6. Framework

- **Testing:** `tests/test_ai_provenance.py` covers stamping on the narrated, fallback and backfill paths; signing; each tamper case (an edited section, a swapped PDF, a disagreeing ledger, a wrong key); every carrier; the HTTP surface; and the offline verifier. `tests/test_webui.py` asserts every UI notice is a `role="note"` text element and that the gate's stage list equals `AI_STAGES`.
- **Verification in operation:** spot-verify delivered reports with `scripts/verify_provenance.py`, and verify any report before it leaves the investigation team.
- **Change control:** a new LLM call site must be added to `AI_STAGES` (and so to the UI list the test pins). A new artifact format must get a carrier and a verification branch.
- **Training:** [`docs/ai-disclosure-guide.md`](../ai-disclosure-guide.md) is part of analyst and administrator onboarding.

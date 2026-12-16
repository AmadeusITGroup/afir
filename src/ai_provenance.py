"""What in a report is AI-generated, the manifest that marks it, and how a copy is verified.

Provenance is stamped by the engine from which code path produced each section, never by the
model: ``ReportSection`` is also the LLM's output schema, so a field there would be one the
model fills in. The manifest is embedded in every artifact (a Markdown comment line, PDF Info
keys, a JSON key, an HTML script block) and kept beside them as a ledger. Each artifact digest
covers that artifact's content and not its own embedded manifest, so nothing is circular.
``docs/architecture/ai-transparency.md``.
"""

import hashlib
import hmac
import io
import json
import logging
import os
import re
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional, Tuple

logger = logging.getLogger(__name__)

SCHEMA = "afir.ai-provenance/v1"
AI_GENERATED = "ai_generated"
DETERMINISTIC = "deterministic"
#: Key stamped on each section dict. Never part of a digest.
FIELD = "provenance"
#: Stages whose output is drafted by the language model.
AI_STAGES = (
    "understanding",
    "query_generation",
    "anomaly_detection",
    "report_generation",
)
DEFAULT_KEY_ENV = "AFIR_PROVENANCE_KEY"
HMAC_ALG = "HMAC-SHA256"

PDF_MANIFEST_KEY = "/AFIR_AIProvenance"
PDF_DIGEST_KEY = "/AFIR_AIProvenanceDigest"
PDF_KEYWORDS = "ai-generated-content; ai-assisted; afir-ai-provenance-v1"
MD_MARKER = "<!-- afir:ai-provenance "
_MD_MARKER_RE = re.compile(r"^<!-- afir:ai-provenance (\{.*\}) -->\s*$", re.MULTILINE)
HTML_SCRIPT_ID = "afir-ai-provenance"
_HTML_SCRIPT_RE = re.compile(
    r'<script type="application/json" id="' + HTML_SCRIPT_ID + r'">(.*?)</script>',
    re.DOTALL,
)

DISCLOSURE_PREFIX = "AI disclosure:"
DISCLOSURE = (
    DISCLOSURE_PREFIX + " parts of this report were drafted by a large language model"
    '{model}; each such section is labelled "AI-generated". The verdict, condition '
    "assessment, alert facts and evidence sections are computed by deterministic rules "
    "from the retrieved records. Check AI-generated text against the evidence before "
    "acting on it."
)
DISCLOSURE_NO_NARRATIVE = (
    DISCLOSURE_PREFIX
    + " no section of this report was drafted by a language model; the "
    "narrative fell back to the deterministic template. Entity extraction, query planning "
    "and the anomaly list are still AI-assisted."
)
LABEL_PREFIX = "AI-generated:"
SECTION_LABEL = (
    LABEL_PREFIX
    + " drafted by a language model. Check it against the evidence sections."
)
DETERMINISTIC_LABEL_PREFIX = "Computed:"
DETERMINISTIC_LABEL = (
    DETERMINISTIC_LABEL_PREFIX
    + " built from the retrieved records, not by the language "
    "model."
)


# --- settings --------------------------------------------------------------


def settings(config: Optional[dict]) -> Dict[str, Any]:
    """The ``provenance`` block of a ``report_generation`` slice, with defaults.

    A YAML null counts as unset; an explicit empty ``signing_key_env`` disables signing.
    """
    block = (config or {}).get("provenance") if isinstance(config, dict) else None
    block = block if isinstance(block, dict) else {}
    enabled = block.get("enabled")
    key_env = block.get("signing_key_env")
    return {
        "enabled": True if enabled is None else bool(enabled),
        "key_env": DEFAULT_KEY_ENV if key_env is None else str(key_env).strip(),
        "key_id": str(block.get("key_id") or "").strip(),
    }


def signing_key(cfg: Dict[str, Any]) -> Optional[bytes]:
    """The server's HMAC key from the process environment, or ``None``.

    Read from ``os.environ`` directly: a per-caller credential must never be able to sign.
    """
    name = cfg.get("key_env") or ""
    value = os.environ.get(name, "") if name else ""
    return value.encode("utf-8") if value else None


def key_id_for(key: bytes, configured: str = "") -> str:
    return configured or "sha256:" + hashlib.sha256(key).hexdigest()[:12]


# --- stamping --------------------------------------------------------------


def stamp(node: Any, provenance: str, overwrite: bool = False) -> Any:
    """Set ``provenance`` on every section dict in ``node``; existing stamps survive unless ``overwrite``."""
    if isinstance(node, dict):
        if overwrite or FIELD not in node:
            node[FIELD] = provenance
        stamp(node.get("content"), provenance, overwrite)
    elif isinstance(node, list):
        for item in node:
            stamp(item, provenance, overwrite)
    return node


def has_ai_section(sections: Iterable[Any]) -> bool:
    return any(
        isinstance(s, dict) and s.get(FIELD) == AI_GENERATED for s in sections or []
    )


def label_for(provenance: Optional[str], parent: Optional[str]) -> Optional[str]:
    """The visible label a section carries: only where its provenance differs from its parent's."""
    if provenance == parent or provenance is None:
        return None
    if provenance == AI_GENERATED:
        return SECTION_LABEL
    if parent == AI_GENERATED:
        return DETERMINISTIC_LABEL
    return None


def disclosure_text(
    sections: Iterable[Any], model: Optional[str] = None
) -> Optional[str]:
    """The report-level notice; ``None`` for sections nobody stamped."""
    sections = list(sections or [])
    if not any(isinstance(s, dict) and FIELD in s for s in sections):
        return None
    if has_ai_section(sections):
        return DISCLOSURE.format(model=f" ({model})" if model else "")
    return DISCLOSURE_NO_NARRATIVE


def mark_anomalies(anomalies: List[dict]) -> List[dict]:
    """Anomaly dicts for export, each stamped ``ai_generated``: the whole list is model output."""
    return [dict(a, **{FIELD: AI_GENERATED}) for a in anomalies or []]


# --- digests ---------------------------------------------------------------


def _strip(node: Any) -> Any:
    if isinstance(node, dict):
        return {k: _strip(v) for k, v in node.items() if k != FIELD}
    if isinstance(node, list):
        return [_strip(v) for v in node]
    return node


def canonical(obj: Any) -> bytes:
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str
    ).encode("utf-8")


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def section_digest(section: Any) -> str:
    return sha256(canonical(_strip(section)))


def anomalies_digest(anomalies: List[Any]) -> str:
    return sha256(canonical([_strip(a) for a in anomalies or []]))


def strip_markdown_manifest(md: str) -> str:
    return _MD_MARKER_RE.sub("", md or "").rstrip() + "\n"


def markdown_digest(md: str) -> str:
    """Digest of the Markdown text with its embedded manifest line removed."""
    return sha256(strip_markdown_manifest(md).encode("utf-8"))


def pdf_content_digest(pdf: bytes) -> str:
    """Digest of the decoded page content streams; metadata rewrites do not move it."""
    from PyPDF2 import PdfReader

    reader = PdfReader(io.BytesIO(pdf))
    h = hashlib.sha256()
    for page in reader.pages:
        contents = page.get_contents()
        h.update(contents.get_data() if contents is not None else b"")
        h.update(b"\x00")
    return h.hexdigest()


# --- manifest --------------------------------------------------------------


def build_manifest(
    *,
    incident_id: str,
    sections: List[Any],
    anomalies: List[Any],
    model: Optional[str] = None,
    md_digest: Optional[str] = None,
    pdf_digest: Optional[str] = None,
    human_guidance_applied: bool = False,
    generated_at: Optional[str] = None,
) -> Dict[str, Any]:
    """The unsealed manifest for one report; :func:`seal` adds the integrity block."""
    entries = [
        {
            "title": str(s.get("section_title", "")) if isinstance(s, dict) else "",
            "provenance": (s.get(FIELD) if isinstance(s, dict) else None)
            or DETERMINISTIC,
            "sha256": section_digest(s),
        }
        for s in sections or []
    ]
    artifacts = {}
    if md_digest:
        artifacts["md"] = {
            "sha256": md_digest,
            "covers": "text without the manifest line",
        }
    if pdf_digest:
        artifacts["pdf"] = {"sha256": pdf_digest, "covers": "page content streams"}
    return {
        "schema": SCHEMA,
        "system": "AFIR",
        "incident_id": str(incident_id),
        "generated_at": generated_at
        or datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "content_class": "ai_assisted",
        "narrative": AI_GENERATED if has_ai_section(sections) else DETERMINISTIC,
        "model": model or None,
        "ai_stages": list(AI_STAGES),
        "human_guidance_applied": bool(human_guidance_applied),
        "review_required": True,
        "sections": entries,
        "anomalies": {
            "count": len(anomalies or []),
            "provenance": AI_GENERATED,
            "sha256": anomalies_digest(anomalies),
        },
        "artifacts": artifacts,
    }


def _body(manifest: Dict[str, Any]) -> bytes:
    return canonical({k: v for k, v in manifest.items() if k != "integrity"})


def seal(
    manifest: Dict[str, Any], key: Optional[bytes] = None, key_id: str = ""
) -> Dict[str, Any]:
    """Add ``integrity``: the body digest always, an HMAC when a key is configured."""
    body = _body(manifest)
    integrity = {"digest": sha256(body), "alg": None, "signature": None, "key_id": None}
    if key:
        integrity.update(
            alg=HMAC_ALG,
            signature=hmac.new(key, body, hashlib.sha256).hexdigest(),
            key_id=key_id_for(key, key_id),
        )
    return dict(manifest, integrity=integrity)


def check_integrity(
    manifest: Dict[str, Any], key: Optional[bytes] = None
) -> Tuple[bool, str]:
    """``(intact, signature)``; signature is ``valid | invalid | absent | no_key``."""
    integrity = manifest.get("integrity") if isinstance(manifest, dict) else None
    if not isinstance(integrity, dict):
        return False, "absent"
    body = _body(manifest)
    intact = hmac.compare_digest(str(integrity.get("digest") or ""), sha256(body))
    signature = integrity.get("signature")
    if not signature:
        return intact, "absent"
    if not key:
        return intact, "no_key"
    expected = hmac.new(key, body, hashlib.sha256).hexdigest()
    return intact, (
        "valid" if hmac.compare_digest(str(signature), expected) else "invalid"
    )


# --- embedding -------------------------------------------------------------


def markdown_manifest_line(manifest: Dict[str, Any]) -> str:
    return MD_MARKER + json.dumps(manifest, sort_keys=True, ensure_ascii=False) + " -->"


def markdown_manifest(md: str) -> Optional[Dict[str, Any]]:
    match = _MD_MARKER_RE.search(md or "")
    if not match:
        return None
    try:
        doc = json.loads(match.group(1))
    except ValueError:
        return None
    return doc if isinstance(doc, dict) else None


def html_manifest_block(manifest: Optional[Dict[str, Any]]) -> str:
    if not manifest:
        return ""
    payload = json.dumps(manifest, sort_keys=True, ensure_ascii=False)
    # `</` inside a script element would close it early.
    payload = payload.replace("</", "<\\/")
    return (
        '<meta name="ai-content" content="ai-assisted">'
        f'<script type="application/json" id="{HTML_SCRIPT_ID}">{payload}</script>'
    )


def embed_pdf(pdf: bytes, manifest: Dict[str, Any], lang: str = "en") -> bytes:
    """``pdf`` with the manifest in custom Info keys and a document ``/Lang``."""
    from PyPDF2 import PdfReader, PdfWriter
    from PyPDF2.generic import NameObject, TextStringObject

    reader = PdfReader(io.BytesIO(pdf))
    writer = PdfWriter()
    for page in reader.pages:
        writer.add_page(page)
    info = {str(k): str(v) for k, v in (reader.metadata or {}).items()}
    info[PDF_MANIFEST_KEY] = json.dumps(manifest, sort_keys=True, ensure_ascii=False)
    info[PDF_DIGEST_KEY] = str((manifest.get("integrity") or {}).get("digest") or "")
    writer.add_metadata(info)
    writer._root_object[NameObject("/Lang")] = TextStringObject(lang)
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()


def pdf_manifest(pdf: bytes) -> Optional[Dict[str, Any]]:
    from PyPDF2 import PdfReader

    reader = PdfReader(io.BytesIO(pdf))
    raw = (reader.metadata or {}).get(PDF_MANIFEST_KEY)
    if not raw:
        return None
    try:
        doc = json.loads(str(raw))
    except ValueError:
        return None
    return doc if isinstance(doc, dict) else None


# --- ledger ----------------------------------------------------------------


def ledger_key(incident_id: str) -> str:
    return f"fraud_report_{incident_id}.provenance.json"


def read_ledger(storage, incident_id: str) -> Optional[Dict[str, Any]]:
    """The stored manifest for ``incident_id``; ``storage=None`` means local ``exports_dir()``."""
    if storage is None:
        from src.storage import LocalStorage
        from src.utils.paths import exports_dir

        storage = LocalStorage(root=exports_dir())
    try:
        text = storage.get_text(ledger_key(incident_id))
    except (OSError, ValueError) as e:
        logger.warning("Provenance ledger read failed for %s: %s", incident_id, e)
        return None
    if not text:
        return None
    try:
        doc = json.loads(text)
    except ValueError:
        return None
    return doc if isinstance(doc, dict) else None


# --- verification ----------------------------------------------------------

STATUSES = (
    "verified",
    "verified_unsigned",
    "unknown_to_ledger",
    "signature_invalid",
    "modified",
    "no_marker",
)


def detect_kind(data: bytes, name: str = "") -> str:
    lowered = (name or "").lower()
    for kind in ("pdf", "json", "html", "md"):
        if lowered.endswith("." + kind) or (
            kind == "html" and lowered.endswith(".htm")
        ):
            return kind
    head = data[:2048].lstrip()
    if head.startswith(b"%PDF"):
        return "pdf"
    if head[:1] in (b"{", b"["):
        return "json"
    if b"<html" in head.lower() or b"<!doctype html" in head.lower():
        return "html"
    return "md"


def _content_checks(kind: str, data: bytes, manifest: Dict[str, Any]):
    """``(content_matches, modified_sections)``; ``None`` where the artifact holds no checkable content."""
    artifacts = manifest.get("artifacts") or {}
    if kind == "pdf":
        expected = (artifacts.get("pdf") or {}).get("sha256")
        if not expected:
            return None, []
        return pdf_content_digest(data) == expected, []
    if kind == "md":
        expected = (artifacts.get("md") or {}).get("sha256")
        if not expected:
            return None, []
        return markdown_digest(data.decode("utf-8", "replace")) == expected, []
    if kind != "json":
        return None, []
    doc = json.loads(data.decode("utf-8"))
    matches: Optional[bool] = None
    modified: List[str] = []
    sections = doc.get("sections") if isinstance(doc, dict) else None
    if isinstance(sections, list):
        recorded = manifest.get("sections") or []
        if len(recorded) != len(sections):
            modified.append("(section count)")
        for i, section in enumerate(sections):
            entry = recorded[i] if i < len(recorded) else {}
            if section_digest(section) != entry.get("sha256"):
                modified.append(str((section or {}).get("section_title", i)))
        matches = not modified
    anomalies = doc.get("anomalies") if isinstance(doc, dict) else None
    if isinstance(anomalies, list):
        expected = (manifest.get("anomalies") or {}).get("sha256")
        ok = anomalies_digest(anomalies) == expected
        if not ok:
            modified.append("(anomalies)")
        matches = ok if matches is None else (matches and ok)
    return matches, modified


def extract_manifest(kind: str, data: bytes) -> Optional[Dict[str, Any]]:
    if kind == "pdf":
        return pdf_manifest(data)
    text = data.decode("utf-8", "replace")
    if kind == "md":
        return markdown_manifest(text)
    if kind == "html":
        match = _HTML_SCRIPT_RE.search(text)
        if not match:
            return None
        try:
            doc = json.loads(match.group(1).replace("<\\/", "</"))
        except ValueError:
            return None
        return doc if isinstance(doc, dict) else None
    try:
        doc = json.loads(text)
    except ValueError:
        return None
    found = doc.get("ai_provenance") if isinstance(doc, dict) else None
    return found if isinstance(found, dict) else None


def verify(
    data: bytes,
    name: str = "",
    key: Optional[bytes] = None,
    ledger_lookup=None,
) -> Dict[str, Any]:
    """Verify one artifact. ``ledger_lookup(incident_id)`` returns the stored manifest or ``None``."""
    kind = detect_kind(data, name)
    out: Dict[str, Any] = {"kind": kind, "status": "no_marker", "checks": {}}
    try:
        manifest = extract_manifest(kind, data)
    except Exception as e:  # noqa: BLE001 — an unreadable file carries no marker
        out["error"] = f"unreadable {kind}: {type(e).__name__}"
        return out
    if not manifest:
        return out
    incident_id = manifest.get("incident_id")
    out["incident_id"] = incident_id
    intact, signature = check_integrity(manifest, key)
    try:
        content, modified = _content_checks(kind, data, manifest)
    except Exception as e:  # noqa: BLE001
        content, modified = False, [f"(unreadable: {type(e).__name__})"]
    ledger_state = "not_checked"
    if ledger_lookup is not None and incident_id:
        stored = ledger_lookup(str(incident_id))
        if stored is None:
            ledger_state = "absent"
        else:
            same = (stored.get("integrity") or {}).get("digest") == (
                manifest.get("integrity") or {}
            ).get("digest")
            ledger_state = "match" if same else "mismatch"
    out["checks"] = {
        "manifest_intact": intact,
        "content_matches": content,
        "signature": signature,
        "ledger": ledger_state,
    }
    out["modified_sections"] = modified
    out["narrative"] = manifest.get("narrative")
    out["model"] = manifest.get("model")
    out["generated_at"] = manifest.get("generated_at")
    if not intact or content is False or ledger_state == "mismatch":
        out["status"] = "modified"
    elif signature == "invalid":
        out["status"] = "signature_invalid"
    elif ledger_state == "absent":
        out["status"] = "unknown_to_ledger"
    elif signature == "valid":
        out["status"] = "verified"
    else:
        out["status"] = "verified_unsigned"
    return out


def summary(manifest: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """The fields a reader needs to see beside the report, without the per-section list."""
    if not isinstance(manifest, dict):
        return None
    integrity = manifest.get("integrity") or {}
    ai_titles = [
        s.get("title")
        for s in manifest.get("sections") or []
        if s.get("provenance") == AI_GENERATED
    ]
    return {
        "schema": manifest.get("schema"),
        "narrative": manifest.get("narrative"),
        "model": manifest.get("model"),
        "generated_at": manifest.get("generated_at"),
        "ai_sections": ai_titles,
        "signed": bool(integrity.get("signature")),
        "digest": integrity.get("digest"),
    }

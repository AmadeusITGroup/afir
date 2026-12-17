"""AI-provenance marking: stamping, the manifest, every artifact's embedding, and verification."""

import io
import json
from unittest.mock import AsyncMock, MagicMock

import pytest
from aiohttp import FormData
from aiohttp.test_utils import TestClient, TestServer
from PyPDF2 import PdfReader

from src import ai_provenance, report_delivery
from src.export_results import ResultExporter
from src.incident_input import IncidentInputInterface
from src.models.pydantic_models import (
    AnomalyItem,
    IncidentAnalysis,
    InvestigationReport,
    ReportSection,
    UnderstandingResult,
)
from src.report_generation import ReportGenerationModule
from src.storage import LocalStorage
from src.utils.rate_limiter import AsyncRateLimiter

INCIDENT = {"id": "INC-P1"}


def _understanding():
    return UnderstandingResult(
        incident_id="INC-P1",
        analysis=IncidentAnalysis(
            incident_summary="s",
            severity="5",
            severity_reasoning="r",
            impact_assessment="i",
            key_investigation_areas=[],
            log_sources_to_review=[],
            initial_hypotheses=[],
            recommended_actions=[],
            stakeholder_notification=[],
        ),
    )


def _anomaly():
    return AnomalyItem(
        description="burst of actions",
        supporting_data="d",
        confidence_score=0.9,
        potential_implications="p",
        recommended_actions="a",
        patterns="pat",
    )


def _llm(sections=None, fail=False):
    llm = MagicMock()
    llm.max_tokens = 4096
    llm.model = "test-model"
    if fail:
        llm.structured_output = AsyncMock(side_effect=RuntimeError("endpoint down"))
    else:
        llm.structured_output = AsyncMock(
            return_value=InvestigationReport(sections=sections or [])
        )
    return llm


def _narrated():
    return [
        ReportSection(
            section_title="Executive Summary", content="The model's summary."
        ),
        ReportSection(
            section_title="Analysis and Findings",
            content=[ReportSection(section_title="Detail", content="nested prose")],
        ),
    ]


async def _generate(tmp_path, llm, config_extra=None, guidance=None):
    config = {"output_format": "pdf", "output_path": str(tmp_path)}
    config.update(config_extra or {})
    storage = LocalStorage(root=tmp_path)
    module = ReportGenerationModule(config, llm, storage=storage)
    report = await module.generate(
        INCIDENT, _understanding(), {}, [_anomaly()], None, guidance=guidance
    )
    return module, storage, report


# -- the pure model -----------------------------------------------------------


def test_stamping_keeps_an_earlier_stamp_and_reaches_nested_sections():
    sections = [
        {"section_title": "A", "content": [{"section_title": "B", "content": "x"}]}
    ]
    ai_provenance.stamp(sections, ai_provenance.AI_GENERATED)
    sections[0]["content"].append({"section_title": "engine-added", "content": "y"})
    ai_provenance.stamp(sections, ai_provenance.DETERMINISTIC)
    assert sections[0]["provenance"] == "ai_generated"
    assert sections[0]["content"][0]["provenance"] == "ai_generated"
    assert sections[0]["content"][1]["provenance"] == "deterministic"


def test_a_label_appears_only_where_provenance_changes():
    assert ai_provenance.label_for("ai_generated", None) == ai_provenance.SECTION_LABEL
    assert ai_provenance.label_for("ai_generated", "ai_generated") is None
    assert ai_provenance.label_for("deterministic", None) is None
    assert (
        ai_provenance.label_for("deterministic", "ai_generated")
        == ai_provenance.DETERMINISTIC_LABEL
    )


def test_unstamped_sections_get_no_disclosure_at_all():
    assert ai_provenance.disclosure_text([{"section_title": "x"}]) is None


def test_the_digest_ignores_the_provenance_stamp_but_not_the_text():
    plain = {"section_title": "A", "content": "x"}
    stamped = dict(plain, provenance="ai_generated")
    assert ai_provenance.section_digest(plain) == ai_provenance.section_digest(stamped)
    assert ai_provenance.section_digest(plain) != ai_provenance.section_digest(
        {"section_title": "A", "content": "y"}
    )


def test_sealing_without_a_key_is_intact_and_unsigned():
    sealed = ai_provenance.seal(
        ai_provenance.build_manifest(incident_id="i", sections=[], anomalies=[])
    )
    assert sealed["integrity"]["signature"] is None
    assert ai_provenance.check_integrity(sealed) == (True, "absent")


def test_a_signature_verifies_with_its_key_and_fails_with_another():
    sealed = ai_provenance.seal(
        ai_provenance.build_manifest(incident_id="i", sections=[], anomalies=[]), b"k1"
    )
    assert ai_provenance.check_integrity(sealed, b"k1") == (True, "valid")
    assert ai_provenance.check_integrity(sealed, b"k2") == (True, "invalid")
    assert ai_provenance.check_integrity(sealed, None) == (True, "no_key")
    assert sealed["integrity"]["key_id"].startswith("sha256:")


def test_an_edited_manifest_body_is_no_longer_intact():
    sealed = ai_provenance.seal(
        ai_provenance.build_manifest(incident_id="i", sections=[], anomalies=[]), b"k"
    )
    sealed["narrative"] = (
        "deterministic" if sealed["narrative"] != "deterministic" else "x"
    )
    intact, signature = ai_provenance.check_integrity(sealed, b"k")
    assert intact is False and signature == "invalid"


def test_settings_treat_null_as_unset_and_blank_as_disabled_signing():
    assert ai_provenance.settings({})["key_env"] == ai_provenance.DEFAULT_KEY_ENV
    assert (
        ai_provenance.settings({"provenance": {"signing_key_env": None}})["key_env"]
        == ai_provenance.DEFAULT_KEY_ENV
    )
    blank = ai_provenance.settings({"provenance": {"signing_key_env": ""}})
    assert ai_provenance.signing_key(blank) is None


# -- the report stage ---------------------------------------------------------


async def test_a_narrated_report_marks_every_artifact(tmp_path, monkeypatch):
    monkeypatch.setenv("AFIR_PROVENANCE_KEY", "secret")
    _, storage, pdf = await _generate(tmp_path, _llm(_narrated()))

    md = storage.get_text("fraud_report_INC-P1.md")
    assert ai_provenance.DISCLOSURE_PREFIX in md and "(test-model)" in md
    assert md.count(ai_provenance.SECTION_LABEL) == 2  # the two narrated sections only
    manifest = ai_provenance.markdown_manifest(md)
    assert manifest["narrative"] == "ai_generated"
    by_title = {s["title"]: s["provenance"] for s in manifest["sections"]}
    assert by_title["Executive Summary"] == "ai_generated"
    assert by_title["Analysis and Findings"] == "ai_generated"
    # Backfilled and engine-built sections are not the model's.
    assert by_title["Incident Reconstruction"] == "deterministic"
    assert by_title["Evidence Artifacts"] == "deterministic"
    assert manifest["anomalies"] == {
        "count": 1,
        "provenance": "ai_generated",
        "sha256": ai_provenance.anomalies_digest([_anomaly().model_dump()]),
    }

    ledger = ai_provenance.read_ledger(storage, "INC-P1")
    assert ledger == manifest

    # The PDF the stage returns is the marked one, not a second unmarked render.
    reader = PdfReader(io.BytesIO(pdf))
    assert reader.metadata["/Subject"] == "AI-assisted investigation report"
    assert reader.trailer["/Root"]["/Lang"] == "en"
    assert json.loads(reader.metadata[ai_provenance.PDF_MANIFEST_KEY]) == manifest
    text = "".join(page.extract_text() for page in reader.pages)
    assert "AI disclosure" in text

    for name, data in (
        ("r.pdf", pdf),
        ("r.md", md.encode()),
        ("r.html", report_delivery.html_document(md, "INC-P1").encode()),
    ):
        result = ai_provenance.verify(data, name, b"secret", lambda _: ledger)
        assert result["status"] == "verified", (name, result)


async def test_labels_never_enter_a_section_title(tmp_path):
    _, storage, _ = await _generate(
        tmp_path, _llm(_narrated()), {"output_format": "txt"}
    )
    md = storage.get_text("fraud_report_INC-P1.md")
    titles = [line for line in md.splitlines() if line.startswith("## ")]
    assert "## Executive Summary" in titles
    assert not any("AI-generated" in t for t in titles)


async def test_a_fallback_report_says_no_section_was_drafted_by_a_model(tmp_path):
    _, storage, _ = await _generate(tmp_path, _llm(fail=True))
    md = storage.get_text("fraud_report_INC-P1.md")
    assert ai_provenance.DISCLOSURE_NO_NARRATIVE in md
    assert ai_provenance.SECTION_LABEL not in md
    manifest = ai_provenance.read_ledger(storage, "INC-P1")
    assert manifest["narrative"] == "deterministic"
    assert {s["provenance"] for s in manifest["sections"]} == {"deterministic"}
    # The anomalies are still model output.
    assert manifest["anomalies"]["provenance"] == "ai_generated"


async def test_human_guidance_is_recorded(tmp_path):
    _, storage, _ = await _generate(
        tmp_path, _llm(_narrated()), guidance=["be specific"]
    )
    assert (
        ai_provenance.read_ledger(storage, "INC-P1")["human_guidance_applied"] is True
    )


async def test_disabled_marking_writes_no_manifest_but_keeps_the_disclosure(tmp_path):
    _, storage, _ = await _generate(
        tmp_path, _llm(_narrated()), {"provenance": {"enabled": False}}
    )
    md = storage.get_text("fraud_report_INC-P1.md")
    assert ai_provenance.DISCLOSURE_PREFIX in md
    assert ai_provenance.markdown_manifest(md) is None
    assert ai_provenance.read_ledger(storage, "INC-P1") is None


async def test_without_a_key_the_report_verifies_unsigned(tmp_path, monkeypatch):
    monkeypatch.delenv("AFIR_PROVENANCE_KEY", raising=False)
    _, storage, pdf = await _generate(tmp_path, _llm(_narrated()))
    ledger = ai_provenance.read_ledger(storage, "INC-P1")
    result = ai_provenance.verify(pdf, "r.pdf", None, lambda _: ledger)
    assert result["status"] == "verified_unsigned"


# -- tampering ----------------------------------------------------------------


async def test_an_edited_markdown_report_reads_modified(tmp_path):
    _, storage, _ = await _generate(tmp_path, _llm(_narrated()))
    md = storage.get_text("fraud_report_INC-P1.md")
    edited = md.replace("The model's summary.", "The model's summary!")
    result = ai_provenance.verify(edited.encode(), "r.md")
    assert result["status"] == "modified"
    assert result["checks"]["content_matches"] is False


async def test_a_pdf_swapped_under_its_manifest_reads_modified(tmp_path):
    module, storage, pdf = await _generate(tmp_path, _llm(_narrated()))
    manifest = ai_provenance.pdf_manifest(pdf)
    other = module.generate_pdf_report(
        [{"section_title": "Different", "content": "text"}], INCIDENT, []
    )
    forged = ai_provenance.embed_pdf(other, manifest)
    assert ai_provenance.verify(forged, "r.pdf")["status"] == "modified"


async def test_a_json_report_names_the_section_that_changed(tmp_path):
    _, storage, _ = await _generate(
        tmp_path, _llm(_narrated()), {"output_format": "txt"}
    )
    manifest = ai_provenance.read_ledger(storage, "INC-P1")
    # txt mode returns the stamped sections as JSON: the shape `format=json` serves.
    sections = json.loads((tmp_path / "fraud_report.txt").read_text())
    doc = {"sections": sections, "ai_provenance": manifest}
    assert ai_provenance.verify(json.dumps(doc).encode(), "r.json")["status"] == (
        "verified_unsigned"
    )
    sections[0]["content"] = "rewritten"
    result = ai_provenance.verify(json.dumps(doc).encode(), "r.json")
    assert result["status"] == "modified"
    assert result["modified_sections"] == [sections[0]["section_title"]]


def test_an_exported_anomaly_list_is_checked_against_the_manifest():
    anomalies = [_anomaly().model_dump()]
    manifest = ai_provenance.seal(
        ai_provenance.build_manifest(incident_id="i", sections=[], anomalies=anomalies)
    )
    export = {
        "anomalies": ai_provenance.mark_anomalies(anomalies),
        "ai_provenance": manifest,
    }
    assert ai_provenance.verify(json.dumps(export).encode(), "e.json")["status"] == (
        "verified_unsigned"
    )
    export["anomalies"][0]["confidence_score"] = 0.1
    assert ai_provenance.verify(json.dumps(export).encode(), "e.json")["status"] == (
        "modified"
    )


def test_a_ledger_that_disagrees_wins_over_an_intact_copy():
    sealed = ai_provenance.seal(
        ai_provenance.build_manifest(incident_id="i", sections=[], anomalies=[])
    )
    other = ai_provenance.seal(
        ai_provenance.build_manifest(
            incident_id="i",
            sections=[],
            anomalies=[],
            generated_at="2000-01-01T00:00:00",
        )
    )
    data = json.dumps({"ai_provenance": sealed}).encode()
    assert ai_provenance.verify(data, "e.json", None, lambda _: other)["status"] == (
        "modified"
    )
    assert ai_provenance.verify(data, "e.json", None, lambda _: None)["status"] == (
        "unknown_to_ledger"
    )


def test_an_unmarked_file_has_no_marker():
    assert ai_provenance.verify(b"# just notes\n", "n.md")["status"] == "no_marker"
    assert ai_provenance.verify(b"%PDF-garbage", "x.pdf")["status"] == "no_marker"


# -- rendering + exports ------------------------------------------------------


def test_the_manifest_line_is_never_rendered_and_notes_are_announced():
    md = (
        "# T\n\n> "
        + ai_provenance.DISCLOSURE.format(model="")
        + "\n\n## S\n\n> "
        + ai_provenance.SECTION_LABEL
        + "\n\nbody\n\n<!-- afir:ai-provenance {} -->\n"
    )
    body, _ = report_delivery.markdown_to_html(md)
    assert "afir:ai-provenance" not in body
    assert '<p class="ai-disclosure" role="note">' in body
    assert '<p class="ai-label" role="note">' in body


def test_the_standalone_html_is_a_landmarked_document():
    page = report_delivery.html_document("# T\n\nbody\n", "X")
    assert '<html lang="en">' in page and '<main id="report">' in page


def test_the_csv_export_names_each_anomaly_as_ai_generated(tmp_path):
    exporter = ResultExporter(
        {
            "incident": {"id": "i", "timestamp": "t", "description": "d"},
            "anomalies": [_anomaly().model_dump()],
        }
    )
    path = tmp_path / "incident_i.csv"
    exporter.export_csv(str(path))
    rows = path.read_text().splitlines()
    assert rows[2].endswith(",Provenance")
    assert rows[3].endswith(",ai_generated")


# -- the HTTP surface ---------------------------------------------------------


@pytest.fixture
async def api(tmp_path, monkeypatch):
    monkeypatch.setenv("AFIR_PROVENANCE_KEY", "secret")
    report_delivery.set_storage(LocalStorage(root=tmp_path))
    iface = IncidentInputInterface(
        {
            "host": "127.0.0.1",
            "port": 0,
            "post_incident_endpoint": "/api/v1/incidents",
            "post_ir_endpoint": "/api/v1/ir",
            "rate_limit": {"requests": 1000, "per_seconds": 60},
        }
    )
    iface.rate_limiter = AsyncRateLimiter(rate_limit=1000, time_period=1)
    client = TestClient(TestServer(iface.app))
    await client.start_server()
    yield client
    iface.rate_limiter.close()
    await client.close()
    report_delivery.set_storage(None)


async def test_the_api_serves_and_verifies_provenance(tmp_path, api):
    _, storage, pdf = await _generate(tmp_path, _llm(_narrated()))

    record = await (await api.get("/api/v1/incidents/INC-P1/provenance")).json()
    assert record["checks"] == {"manifest_intact": True, "signature": "valid"}

    form = FormData()
    form.add_field("file", pdf, filename="fraud_report_INC-P1.pdf")
    result = await (await api.post("/api/v1/provenance/verify", data=form)).json()
    assert result["status"] == "verified"
    assert result["checks"]["ledger"] == "match"

    md = storage.get_text("fraud_report_INC-P1.md").replace("summary.", "summary?")
    result = await (
        await api.post(
            "/api/v1/provenance/verify", json={"filename": "r.md", "content": md}
        )
    ).json()
    assert result["status"] == "modified"

    view = await (await api.get("/api/v1/incidents/INC-P1/report?format=view")).json()
    assert view["ai_provenance"]["narrative"] == "ai_generated"
    assert "Executive Summary" in view["ai_provenance"]["ai_sections"]


async def test_the_api_reports_absence_rather_than_inventing_a_record(api):
    resp = await api.get("/api/v1/incidents/NOPE/provenance")
    assert resp.status == 404
    resp = await api.post("/api/v1/provenance/verify", data=b"plain text")
    assert (await resp.json())["status"] == "no_marker"
    resp = await api.post("/api/v1/provenance/verify", json={"filename": "x"})
    assert resp.status == 400


# -- the offline verifier -----------------------------------------------------


async def test_the_cli_passes_an_intact_report_and_fails_an_edited_one(
    tmp_path, monkeypatch, capsys
):
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "verify_provenance",
        Path(__file__).resolve().parent.parent / "scripts" / "verify_provenance.py",
    )
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)

    monkeypatch.setenv("AFIR_PROVENANCE_KEY", "secret")
    await _generate(tmp_path, _llm(_narrated()))
    md = tmp_path / "fraud_report_INC-P1.md"
    assert cli.main([str(md), str(tmp_path / "fraud_report_INC-P1.pdf")]) == 0
    md.write_text(md.read_text().replace("summary.", "summary?"))
    assert cli.main([str(md)]) == 1
    assert '"status": "modified"' in capsys.readouterr().out

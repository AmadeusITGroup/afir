# AI disclosure guide for analysts and administrators

AFIR uses a large language model (LLM) for parts of every investigation. This guide covers what that means for the reports you read, approve and send, and what to do when the AI got something wrong. Read it as part of onboarding. The engineering detail is in [`docs/architecture/ai-transparency.md`](architecture/ai-transparency.md).

## What the AI does, and what it does not

| AI-drafted (check it) | Computed by rules (traceable to records) |
|---|---|
| Entities and the time window pulled from the alert | The verdict |
| Which sources to query, and the first draft of each query | The condition assessment, per subject |
| The anomaly list | Alert facts, reconciliation, evidence coverage |
| The narrative sections of the report | Authorised actions, evidence artifacts |
| Knowledge-pack assistant proposals | Every query guard applied after the AI's draft |

The AI never decides the verdict. It can still be wrong about what it extracts, the anomalies it flags and how it words the narrative.

## How to read the labels

- **The top of every report** opens with an *AI disclosure* paragraph. It names the model and states which parts are computed.
- **An "AI-generated:" line** under a heading means a language model drafted that section. Check its claims against the evidence and condition sections before relying on them.
- **A "Computed:" line** inside an AI section marks a part built from the retrieved records (for example, the record timeline).
- If the disclosure says **no section was drafted by a language model**, the narrative fell back to the deterministic template. The anomaly list is still AI-generated.
- **Gate panels** for the understanding, query plan, anomaly and report stages say the output is AI-generated. Review it before you approve it.
- **Assistant proposals** in the Knowledge tab are AI-proposed. Read the diff before applying. The apply is recorded under your name as assistant-authored.

## Checking that a report is genuine and unedited

Every report carries a machine-readable provenance record. To check a file you received or are about to send:

- In the **Report** tab, click **Verify provenance**.
- Or upload the file: `POST /api/v1/provenance/verify` with the file attached.
- Or offline: `python scripts/verify_provenance.py fraud_report_<id>.pdf`.

`verified` or `verified_unsigned` means the content is what AFIR produced. `modified` means somebody changed it after generation, and the result names the sections where it can. `no_marker` means the file did not come from AFIR, or was rebuilt without its record. Treat `modified` and `no_marker` as unverified.

Text copied into another document loses its marker. If you quote AFIR's narrative elsewhere, say that it is AI-drafted.

## When the AI got it wrong: correction procedures

Use the controls in this order. Each leaves an audit trail.

1. **Reject & retry at a gate.** Write what is wrong and what to do instead. The stage re-runs with your correction injected. The provenance record notes that human guidance was applied.
2. **Override & continue.** Replace a stage's output with corrected JSON. The override is recorded in the job's interventions.
3. **Edit the retrieval plan.** If a needed source was not queried, add it by name in the plan editor.
4. **Send feedback** on the finished report (agree or disagree with the verdict, missed or false anomalies). Feedback widens what later runs check. It never asserts a finding.
5. **Re-issue the report** if a report already sent contained a material AI error. Re-run the incident with your correction, verify the new report, and tell the original recipients which report it replaces.

Never hand-edit a generated report and send it as AFIR output: it will verify as `modified`. Write a separate note, or re-run.

## Administrators

- Keep `report_generation.provenance.enabled: true`. Set `AFIR_PROVENANCE_KEY` (or the env var the config names) so reports are signed. Rotate it with a new `key_id`, and keep the old key for verifying older reports.
- Applying an assistant proposal writes to the shared pack. It is journalled as `knowledge_assist_applied` with `authored_by: assistant`.
- The **HTML (accessible)** download is the accessible format of every report; the PDF is untagged. Send recipients who use assistive technology the HTML.

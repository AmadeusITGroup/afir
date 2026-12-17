#!/usr/bin/env python
"""Verify the AI-provenance marker of AFIR report artifacts, offline.

    python scripts/verify_provenance.py fraud_report_<id>.pdf [more files...]
        [--ledger DIR] [--key-env AFIR_PROVENANCE_KEY]

Same check as ``POST /api/v1/provenance/verify``. ``--ledger`` points at the directory
holding ``fraud_report_<id>.provenance.json`` (default: the file's own directory). The
HMAC key is read from the named env var; without it a signed manifest reads ``no_key``.
Exit status is 0 only when every file is ``verified`` or ``verified_unsigned``.
"""

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import ai_provenance  # noqa: E402

_PASSING = {"verified", "verified_unsigned"}


def _ledger_lookup(directory: Path):
    def lookup(incident_id):
        path = directory / ai_provenance.ledger_key(incident_id)
        if not path.is_file():
            return None
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except ValueError:
            return None
        return doc if isinstance(doc, dict) else None

    return lookup


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--ledger", type=Path, default=None)
    parser.add_argument("--key-env", default=ai_provenance.DEFAULT_KEY_ENV)
    args = parser.parse_args(argv)

    value = os.environ.get(args.key_env, "")
    key = value.encode("utf-8") if value else None
    failed = False
    for path in args.files:
        lookup = _ledger_lookup(args.ledger or path.resolve().parent)
        result = ai_provenance.verify(path.read_bytes(), path.name, key, lookup)
        print(json.dumps({"file": str(path), **result}, indent=2))
        failed |= result["status"] not in _PASSING
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Prototype: extract IT change evidence from a JIRA-style PDF (dummy data only).
Limitations: no OCR; PDF/LLM quality varies; never send real client data.
"""

import json
import os
import sys

LLM_PROMPT = (
    "Extract audit evidence from this dummy JIRA-style change ticket. Return ONLY valid JSON with keys: "
    "change_id, dev_responsible, approver (string|null), segregation_of_duties_or_environment (bool), "
    "testing_signoff_present (bool), missing_control_gaps (string[]). Rules: unknown=>null; booleans true/false. "
    "SoD/env=true if distinct roles OR clear dev/test/prod controls. Testing signoff=true if SIT/UAT evidence AND "
    "explicit signoff/approver name."
)


def extract_pdf_text(pdf_path: str) -> str:
    """Extract text from all pages (pdfplumber preferred, PyPDF2 fallback)."""
    try:
        import pdfplumber  # type: ignore

        with pdfplumber.open(pdf_path) as pdf:
            return "\n".join((p.extract_text() or "") for p in pdf.pages)
    except ImportError:
        pass

    try:
        from PyPDF2 import PdfReader  # type: ignore

        reader = PdfReader(pdf_path)
        return "\n".join((p.extract_text() or "") for p in reader.pages)
    except ImportError as e:
        raise RuntimeError("Install pdfplumber (preferred) or PyPDF2 to read PDFs.") from e


def call_openai_compatible_llm(ticket_text: str) -> dict:
    """Call an OpenAI-compatible Chat Completions API endpoint."""
    api_key = os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com")
    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    if not api_key:
        return {"change_id": None, "dev_responsible": None, "approver": None,
                "segregation_of_duties_or_environment": False, "testing_signoff_present": False,
                "missing_control_gaps": ["OPENAI_API_KEY not set (LLM step skipped)."]}

    try:
        import requests  # type: ignore
    except ImportError as e:
        raise RuntimeError("Install 'requests' to call the LLM API (pip install requests).") from e

    url = base_url.rstrip("/") + "/v1/chat/completions"
    payload = {
        "model": model,
        "temperature": 0,
        "messages": [
            {"role": "system", "content": "Return strict JSON only. No extra text."},
            {"role": "user", "content": LLM_PROMPT + "\n\nTICKET_TEXT:\n" + ticket_text},
        ],
    }
    resp = requests.post(url, headers={"Authorization": f"Bearer {api_key}"}, json=payload, timeout=60)
    resp.raise_for_status()
    content = (resp.json().get("choices") or [{}])[0].get("message", {}).get("content", "").strip()
    try:
        data = json.loads(content)
    except json.JSONDecodeError:
        a, b = content.find("{"), content.rfind("}")
        data = json.loads(content[a : b + 1]) if (a != -1 and b > a) else {}

    # Keep schema stable + handle missing fields gracefully.
    data = dict(data) if isinstance(data, dict) else {}
    data.setdefault("change_id", None)
    data.setdefault("dev_responsible", None)
    data.setdefault("approver", None)
    data["segregation_of_duties_or_environment"] = bool(data.get("segregation_of_duties_or_environment", False))
    data["testing_signoff_present"] = bool(data.get("testing_signoff_present", False))
    data["missing_control_gaps"] = list(data.get("missing_control_gaps", []))
    return data


def main() -> int:
    pdf_path = sys.argv[1] if len(sys.argv) > 1 else "dummy_jira_ticket.pdf"
    try:
        ticket_text = extract_pdf_text(pdf_path)
        extraction = call_openai_compatible_llm(ticket_text)
        out = {"source_pdf": pdf_path, "llm_prompt": LLM_PROMPT, "extraction": extraction}
        print(json.dumps(out, indent=2, ensure_ascii=False))
        return 0
    except FileNotFoundError:
        print(json.dumps({"error": f"PDF not found: {pdf_path}"}, indent=2))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

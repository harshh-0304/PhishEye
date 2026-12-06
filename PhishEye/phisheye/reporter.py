import csv
from datetime import datetime, timezone
import io
import json
from typing import Any, List, Optional

from . import __version__
from .detector import ScanResult
from .security import defang_url

CSV_COLUMNS = [
    "url",
    "verdict",
    "is_phishing",
    "confidence_percent",
    "risk_score",
    "threat_signals_count",
]


def _escape_markdown(text: str) -> str:
    return text.replace("`", "\\`")


def _escape_csv_cell(value: Any) -> Any:
    if isinstance(value, str) and value and value[0] in ("=", "+", "-", "@", "\t", "\r"):
        return f"'{value}"
    return value


def generate_markdown_report(scan: ScanResult, analyst_notes: Optional[str] = None) -> str:
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    defanged = _escape_markdown(defang_url(scan.url))
    verdict_emoji = "🚨" if scan.is_phishing else "✅"
    verdict_badge = f"**{verdict_emoji} {scan.verdict.upper()}**"

    lines = [
        "# 🛡️ PhishEye Threat Intelligence Report",
        "",
        f"- **Generated:** `{now_str}`",
        f"- **Target URL:** `{defanged}` *(Defanged for safety)*",
        f"- **Security Verdict:** {verdict_badge}",
        f"- **Model Confidence:** `{scan.confidence:.2f}%`",
        f"- **Calculated Risk Score:** `{scan.risk_score:.4f}`",
        "",
        "---",
        "",
        "## 🔍 Primary Indicators",
        ""
    ]

    if scan.risk_indicators:
        lines.append("### ⚠️ Flagged Threat Signals:")
        for r in scan.risk_indicators:
            lines.append(f"- ❌ {r}")
        lines.append("")

    if scan.safe_indicators:
        lines.append("### ✅ Verified Integrity Signals:")
        for s in scan.safe_indicators:
            lines.append(f"- ✔️ {s}")
        lines.append("")

    lines.extend([
        "---",
        "",
        "## 📊 30-Dimension Feature Vector",
        "",
        "| Feature Name | Extracted Value | Interpretation |",
        "| :--- | :---: | :--- |"
    ])

    for feat_name, val in scan.features.items():
        safe_feat = _escape_markdown(str(feat_name))
        interp = "Phishing Risk (-1)" if val == -1 else ("Suspicious (0)" if val == 0 else "Legitimate (+1)")
        lines.append(f"| `{safe_feat}` | `{val}` | {interp} |")

    if analyst_notes:
        safe_notes = _escape_markdown(analyst_notes)
        lines.extend([
            "",
            "---",
            "",
            "## 📝 SOC Analyst Notes",
            "",
            safe_notes
        ])

    lines.extend([
        "",
        "---",
        f"*Report generated automatically by PhishEye v{__version__} AI Engine.*"
    ])

    return "\n".join(lines)


def generate_json_report(scan: ScanResult) -> str:
    report_dict = scan.to_dict()
    report_dict["generated_at"] = datetime.now(timezone.utc).isoformat()
    report_dict["defanged_url"] = defang_url(scan.url)
    return json.dumps(report_dict, indent=2)


def generate_csv_report(scans: List[ScanResult]) -> str:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=CSV_COLUMNS, lineterminator="\n")
    writer.writeheader()
    for s in scans:
        writer.writerow({
            "url": _escape_csv_cell(defang_url(s.url)),
            "verdict": _escape_csv_cell(s.verdict),
            "is_phishing": s.is_phishing,
            "confidence_percent": round(s.confidence, 2),
            "risk_score": round(s.risk_score, 4),
            "threat_signals_count": len(s.risk_indicators),
        })
    return buffer.getvalue()

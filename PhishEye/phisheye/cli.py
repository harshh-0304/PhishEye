import argparse
import csv
import json
import sys
from typing import Any, Dict, List, Optional

from .detector import PhishEyeDetector
from .entropy import analyze_domain_entropy
from .homograph import analyze_homograph
from .security import defang_url, is_defanged, refang_url
from .tld_intel import evaluate_tld_reputation
from .typosquat import check_typosquatting

COLOR_RESET = "\033[0m"
COLOR_RED = "\033[91m"
COLOR_GREEN = "\033[92m"
COLOR_YELLOW = "\033[93m"
COLOR_CYAN = "\033[96m"
COLOR_BOLD = "\033[1m"
COLOR_DIM = "\033[2m"


def print_banner():
    banner = f"""{COLOR_CYAN}{COLOR_BOLD}
    ╔═══════════════════════════════════════════════╗
    ║        🛡️  PHISHEYE SECURITY CLI v2.1.0        ║
    ║   Real-Time ML-Powered Threat Intelligence    ║
    ╚═══════════════════════════════════════════════╝{COLOR_RESET}"""
    print(banner)


def _escape_csv_value(value: Any) -> Any:
    if isinstance(value, str) and value and value[0] in ("=", "+", "-", "@", "\t", "\r"):
        return f"'{value}"
    return value


def _read_batch_urls(file_path: str) -> List[str]:
    with open(file_path, "r", encoding="utf-8-sig") as f:
        if file_path.lower().endswith(".csv"):
            reader = csv.reader(f)
            rows = [row for row in reader if any(cell.strip() for cell in row)]
            if not rows:
                return []
            url_col = 0
            start_idx = 0
            lower_header = [cell.strip().lower() for cell in rows[0]]
            for candidate in ("url", "target_url", "target url", "link", "domain"):
                if candidate in lower_header:
                    url_col = lower_header.index(candidate)
                    start_idx = 1
                    break
            urls = []
            for row in rows[start_idx:]:
                if url_col < len(row):
                    cell = row[url_col].strip()
                    if cell and not cell.startswith("#"):
                        urls.append(cell)
            return urls

        return [
            line.strip()
            for line in f
            if line.strip() and not line.strip().startswith("#")
        ]


def scan_single_url(
    url: str,
    detector: PhishEyeDetector,
    as_json: bool = False,
    defang_output: bool = False,
    run_all: bool = True
) -> int:
    raw_target = (url or "").strip()
    if not raw_target:
        print("Error: URL must not be empty.", file=sys.stderr)
        return 2

    active_url = refang_url(raw_target) if is_defanged(raw_target) else raw_target
    scan = detector.predict(active_url)
    display_url = defang_url(active_url) if defang_output else active_url

    output_data: Dict[str, Any] = {
        "url": display_url,
        "raw_url": active_url,
        "verdict": scan.verdict,
        "is_phishing": scan.is_phishing,
        "confidence": scan.confidence,
        "risk_score": scan.risk_score,
        "risk_indicators": scan.risk_indicators,
        "safe_indicators": scan.safe_indicators,
    }

    if run_all:
        output_data["homograph"] = analyze_homograph(active_url).to_dict()
        output_data["typosquat"] = check_typosquatting(active_url).to_dict()
        output_data["entropy"] = analyze_domain_entropy(active_url).to_dict()
        output_data["tld"] = evaluate_tld_reputation(active_url).to_dict()

    if as_json:
        print(json.dumps(output_data, indent=2))
        return 1 if scan.is_phishing else 0

    print(f"\n{COLOR_BOLD}Target URL:{COLOR_RESET} {display_url}")
    if scan.is_phishing:
        print(f"{COLOR_BOLD}Verdict:{COLOR_RESET}    {COLOR_RED}{COLOR_BOLD}🚨 {scan.verdict.upper()} (Risk: {scan.confidence:.2f}%){COLOR_RESET}")
    else:
        print(f"{COLOR_BOLD}Verdict:{COLOR_RESET}    {COLOR_GREEN}{COLOR_BOLD}✅ {scan.verdict.upper()} (Confidence: {scan.confidence:.2f}%){COLOR_RESET}")

    if scan.risk_indicators:
        print(f"\n{COLOR_YELLOW}{COLOR_BOLD}Risk Indicators Triggered:{COLOR_RESET}")
        for r in scan.risk_indicators:
            print(f"  {COLOR_RED}•{COLOR_RESET} {r}")

    if run_all:
        typo = output_data["typosquat"]
        if typo["is_impersonating"]:
            print(f"\n{COLOR_RED}{COLOR_BOLD}⚠️ Brand Impersonation Alert:{COLOR_RESET} {typo['details']}")

        homo = output_data["homograph"]
        if homo["is_homograph"]:
            print(f"{COLOR_RED}{COLOR_BOLD}⚠️ Homograph Spoofing Alert:{COLOR_RESET} {homo['risk_summary']}")

        ent = output_data["entropy"]
        if ent["is_dga_candidate"]:
            print(f"{COLOR_RED}{COLOR_BOLD}⚠️ DGA Randomness Alert:{COLOR_RESET} Entropy {ent['entropy']} ({ent['description']})")

        tld_info = output_data["tld"]
        if tld_info["risk_level"] in ("HIGH", "CRITICAL"):
            print(f"{COLOR_RED}{COLOR_BOLD}⚠️ TLD Risk Warning:{COLOR_RESET} .{tld_info['tld']} ({tld_info['abuse_reason']})")

    print(f"\n{COLOR_DIM}───────────────────────────────────────────────{COLOR_RESET}")
    return 1 if scan.is_phishing else 0


def scan_batch_file(
    file_path: str,
    detector: PhishEyeDetector,
    output_path: Optional[str] = None,
    as_json: bool = False,
    defang_output: bool = False,
    run_all: bool = True
) -> int:
    try:
        lines = _read_batch_urls(file_path)
    except (OSError, UnicodeDecodeError) as exc:
        print(f"Error reading batch file '{file_path}': {exc}", file=sys.stderr)
        return 2

    if not lines:
        if as_json:
            print("[]")
        else:
            print(f"{COLOR_YELLOW}No URLs found in {file_path}.{COLOR_RESET}")
        return 0

    results: List[Dict[str, Any]] = []
    phishing_count = 0

    if not as_json:
        print(f"\n{COLOR_CYAN}Loaded {len(lines)} URLs from {file_path}. Commencing scan...{COLOR_RESET}\n")

    for idx, raw_url in enumerate(lines, 1):
        active_url = refang_url(raw_url) if is_defanged(raw_url) else raw_url
        try:
            scan = detector.predict(active_url)
        except ValueError:
            continue
        display_url = defang_url(active_url) if defang_output else active_url

        if scan.is_phishing:
            phishing_count += 1
            status_tag = f"{COLOR_RED}[PHISHING]{COLOR_RESET}"
        else:
            status_tag = f"{COLOR_GREEN}[SAFE]{COLOR_RESET}"

        item: Dict[str, Any] = {
            "index": idx,
            "url": display_url,
            "verdict": scan.verdict,
            "is_phishing": scan.is_phishing,
            "confidence": scan.confidence,
            "risk_score": scan.risk_score,
            "risk_indicators": scan.risk_indicators,
        }

        if run_all:
            item["homograph"] = analyze_homograph(active_url).is_homograph
            item["typosquat"] = check_typosquatting(active_url).is_impersonating
            item["entropy"] = round(analyze_domain_entropy(active_url).entropy, 3)
            item["tld_risk"] = evaluate_tld_reputation(active_url).risk_level

        results.append(item)
        if not as_json:
            print(f"[{idx:03d}/{len(lines):03d}] {status_tag} {scan.confidence:5.1f}% | {display_url[:60]}")

    safe_count = len(results) - phishing_count

    if not as_json:
        print(f"\n{COLOR_BOLD}Scan Summary:{COLOR_RESET}")
        print(f"  Total Scanned:  {len(results)}")
        print(f"  {COLOR_RED}Phishing Flags:{COLOR_RESET} {phishing_count}")
        print(f"  {COLOR_GREEN}Safe Passed:   {COLOR_RESET} {safe_count}")

    if output_path and results:
        try:
            if output_path.lower().endswith(".csv"):
                fieldnames = list(results[0].keys())
                with open(output_path, "w", encoding="utf-8", newline="") as out:
                    writer = csv.DictWriter(out, fieldnames=fieldnames)
                    writer.writeheader()
                    for row in results:
                        safe_row = {
                            k: _escape_csv_value("; ".join(v) if isinstance(v, list) else v)
                            for k, v in row.items()
                        }
                        writer.writerow(safe_row)
                if not as_json:
                    print(f"\n{COLOR_CYAN}Exported CSV report to: {output_path}{COLOR_RESET}")
            else:
                with open(output_path, "w", encoding="utf-8") as out:
                    json.dump(results, out, indent=2)
                if not as_json:
                    print(f"\n{COLOR_CYAN}Exported JSON report to: {output_path}{COLOR_RESET}")
        except OSError as exc:
            print(f"Error writing output file '{output_path}': {exc}", file=sys.stderr)
            return 2

    if as_json:
        print(json.dumps(results, indent=2))

    return 1 if phishing_count > 0 else 0


def main(args: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="PhishEye - Real-time ML-powered Phishing Threat Detection CLI"
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("-u", "--url", type=str, help="Single URL to inspect")
    group.add_argument("-f", "--file", type=str, help="Path to text or CSV file containing URLs")

    parser.add_argument("-o", "--output", type=str, help="Path to export report (JSON or CSV)")
    parser.add_argument("--json", action="store_true", help="Output results in JSON format")
    parser.add_argument("--defang", action="store_true", help="Defang URLs in terminal output")
    parser.add_argument("--no-banner", action="store_true", help="Suppress introductory banner")
    parser.add_argument(
        "--all",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Execute deep forensic audits (homograph, typosquatting, entropy, TLD)"
    )

    parsed_args = parser.parse_args(args)

    if not parsed_args.json and not parsed_args.no_banner:
        print_banner()

    try:
        detector = PhishEyeDetector()
    except (FileNotFoundError, ValueError, OSError) as exc:
        print(f"Error initializing PhishEye detector: {exc}", file=sys.stderr)
        return 2

    if parsed_args.url is not None:
        return scan_single_url(
            url=parsed_args.url,
            detector=detector,
            as_json=parsed_args.json,
            defang_output=parsed_args.defang,
            run_all=parsed_args.all
        )
    if parsed_args.file:
        return scan_batch_file(
            file_path=parsed_args.file,
            detector=detector,
            output_path=parsed_args.output,
            as_json=parsed_args.json,
            defang_output=parsed_args.defang,
            run_all=parsed_args.all
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())

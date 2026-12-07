from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

from phisheye.extractor import COMMON_TWO_PART_TLDS

TARGET_BRANDS: Dict[str, str] = {
    "google": "google.com",
    "paypal": "paypal.com",
    "apple": "apple.com",
    "microsoft": "microsoft.com",
    "amazon": "amazon.com",
    "netflix": "netflix.com",
    "facebook": "facebook.com",
    "instagram": "instagram.com",
    "chase": "chase.com",
    "bankofamerica": "bankofamerica.com",
    "wellsfargo": "wellsfargo.com",
    "binance": "binance.com",
    "coinbase": "coinbase.com",
    "dropbox": "dropbox.com",
    "linkedin": "linkedin.com",
    "twitter": "twitter.com",
    "github": "github.com",
    "steam": "steampowered.com",
    "yahoo": "yahoo.com",
    "outlook": "outlook.com"
}

OFFICIAL_BRAND_DOMAINS: Dict[str, Tuple[str, ...]] = {
    "google": ("google.com", "google.co.uk", "google.co.in", "google.ca", "google.de"),
    "paypal": ("paypal.com", "paypal.co.uk", "paypal.me"),
    "apple": ("apple.com", "apple.co.uk", "icloud.com"),
    "microsoft": ("microsoft.com", "live.com", "office.com", "azure.com"),
    "amazon": ("amazon.com", "amazon.co.uk", "amazon.in", "amazon.co.jp", "amazon.de", "amazon.ca"),
    "yahoo": ("yahoo.com", "yahoo.co.uk", "yahoo.co.jp"),
    "outlook": ("outlook.com", "outlook.live.com"),
}


@dataclass
class TyposquatResult:
    domain: str
    is_impersonating: bool
    impersonated_brand: Optional[str]
    legitimate_domain: Optional[str]
    attack_vector: Optional[str]
    risk_level: str
    details: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "domain": self.domain,
            "is_impersonating": self.is_impersonating,
            "impersonated_brand": self.impersonated_brand,
            "legitimate_domain": self.legitimate_domain,
            "attack_vector": self.attack_vector,
            "risk_level": self.risk_level,
            "details": self.details,
        }


def levenshtein_distance(s1: str, s2: str) -> int:
    if len(s1) < len(s2):
        return levenshtein_distance(s2, s1)
    if len(s2) == 0:
        return len(s1)

    previous_row = list(range(len(s2) + 1))
    for i, c1 in enumerate(s1):
        current_row = [i + 1]
        for j, c2 in enumerate(s2):
            insertions = previous_row[j + 1] + 1
            deletions = current_row[j] + 1
            substitutions = previous_row[j] + (c1 != c2)
            current_row.append(min(insertions, deletions, substitutions))
        previous_row = current_row

    return previous_row[-1]


def extract_base_labels(hostname: str) -> List[str]:
    parts = [p.lower() for p in hostname.split(".") if p]
    if len(parts) >= 3 and f"{parts[-2]}.{parts[-1]}" in COMMON_TWO_PART_TLDS:
        return parts[:-2]
    if len(parts) > 1:
        return parts[:-1]
    return parts


def normalize_substitutions(text: str) -> str:
    s = text.lower()
    s = s.replace("0", "o")
    s = s.replace("1", "l")
    s = s.replace("vv", "w")
    s = s.replace("rn", "m")
    return s


def _matches_brand_label(brand: str, label: str) -> bool:
    tokens = [t for t in label.split("-") if t]
    if brand in tokens:
        return True
    if len(brand) >= 6 and brand in label:
        return True
    norm_tokens = [normalize_substitutions(t) for t in tokens]
    return brand in norm_tokens


def check_typosquatting(url_or_domain: str) -> TyposquatResult:
    cleaned = (url_or_domain or "").strip()
    if not cleaned:
        return TyposquatResult(
            domain="",
            is_impersonating=False,
            impersonated_brand=None,
            legitimate_domain=None,
            attack_vector=None,
            risk_level="INFO",
            details="Empty or invalid domain."
        )

    if "://" not in cleaned:
        cleaned = "http://" + cleaned
    try:
        parsed = urlparse(cleaned)
        hostname = (parsed.hostname or "").lower()
    except ValueError:
        hostname = ""

    if not hostname:
        return TyposquatResult(
            domain="",
            is_impersonating=False,
            impersonated_brand=None,
            legitimate_domain=None,
            attack_vector=None,
            risk_level="INFO",
            details="Empty or invalid domain."
        )

    for brand, leg_domain in TARGET_BRANDS.items():
        allowed_domains = OFFICIAL_BRAND_DOMAINS.get(brand, (leg_domain,))
        if any(hostname == d or hostname.endswith("." + d) for d in allowed_domains):
            return TyposquatResult(
                domain=hostname,
                is_impersonating=False,
                impersonated_brand=brand,
                legitimate_domain=leg_domain,
                attack_vector="NONE",
                risk_level="SAFE",
                details=f"Domain verified as official {brand.capitalize()} property."
            )

    labels = extract_base_labels(hostname)

    for brand, leg_domain in TARGET_BRANDS.items():
        for label in labels:
            if _matches_brand_label(brand, label):
                return TyposquatResult(
                    domain=hostname,
                    is_impersonating=True,
                    impersonated_brand=brand,
                    legitimate_domain=leg_domain,
                    attack_vector="COMBOSQUATTING",
                    risk_level="CRITICAL",
                    details=f"Combosquatting detected: brand '{brand}' used within domain label '{label}' on unauthorized host."
                )

    primary_label = labels[-1] if labels else ""
    if len(primary_label) >= 3:
        norm_label = normalize_substitutions(primary_label)
        for brand, leg_domain in TARGET_BRANDS.items():
            dist = levenshtein_distance(primary_label, brand)
            norm_dist = levenshtein_distance(norm_label, brand)
            max_edit = 2 if len(brand) >= 7 else 1

            if dist <= max_edit or norm_dist == 0 or (norm_dist == 1 and len(brand) >= 6):
                return TyposquatResult(
                    domain=hostname,
                    is_impersonating=True,
                    impersonated_brand=brand,
                    legitimate_domain=leg_domain,
                    attack_vector="TYPOSQUATTING",
                    risk_level="HIGH",
                    details=f"Typosquatting detected: '{primary_label}' is dangerously close to '{brand}' (distance: {dist})."
                )

    return TyposquatResult(
        domain=hostname,
        is_impersonating=False,
        impersonated_brand=None,
        legitimate_domain=None,
        attack_vector=None,
        risk_level="CLEAN",
        details="No known brand typosquatting or combo-squatting detected."
    )

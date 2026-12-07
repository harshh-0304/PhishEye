import ipaddress
import re
import socket
from typing import TYPE_CHECKING, Dict, List, Optional
from urllib.parse import urlparse

if TYPE_CHECKING:
    import pandas as pd

URL_SHORTENERS = {
    "bit.ly", "goo.gl", "tinyurl.com", "ow.ly", "t.co", "is.gd",
    "buff.ly", "adf.ly", "bit.do", "cutt.ly", "rb.gy", "shorturl.at",
    "tiny.cc", "bc.vc", "bl.ink", "lnkd.in", "s.id", "v.gd", "soo.gd",
    "rebrandly.com", "snip.ly", "trib.al", "cli.re", "qr.ae"
}

STANDARD_PORTS = {80, 443, 8080, 8443}

COMMON_TWO_PART_TLDS = {
    "co.uk", "org.uk", "gov.uk", "ac.uk", "com.au", "net.au",
    "co.in", "net.in", "org.in", "co.nz", "co.jp", "com.br",
    "com.mx", "co.za", "com.sg", "com.tr", "edu.au", "gov.in"
}

FEATURE_NAMES: List[str] = [
    "having_IPhaving_IP_Address",
    "URLURL_Length",
    "Shortining_Service",
    "having_At_Symbol",
    "double_slash_redirecting",
    "Prefix_Suffix",
    "having_Sub_Domain",
    "SSLfinal_State",
    "Domain_registeration_length",
    "Favicon",
    "port",
    "HTTPS_token",
    "Request_URL",
    "URL_of_Anchor",
    "Links_in_tags",
    "SFH",
    "Submitting_to_email",
    "Abnormal_URL",
    "Redirect",
    "on_mouseover",
    "RightClick",
    "popUpWidnow",
    "Iframe",
    "age_of_domain",
    "DNSRecord",
    "web_traffic",
    "Page_Rank",
    "Google_Index",
    "Links_pointing_to_page",
    "Statistical_report"
]


def normalize_url(url: str) -> str:
    cleaned = (url or "").strip()
    if not cleaned:
        return ""
    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", cleaned):
        cleaned = "http://" + cleaned
    return cleaned


def is_ip_address(hostname: str) -> bool:
    if not hostname:
        return False

    clean_host = hostname.strip("[]")

    try:
        ipaddress.ip_address(clean_host)
        return True
    except ValueError:
        pass

    if re.match(r"^0x[0-9a-fA-F]+(\.0x[0-9a-fA-F]+){3}$", clean_host):
        return True
    if re.match(r"^0x[0-9a-fA-F]{8}$", clean_host):
        return True
    if re.match(r"^0[0-7]+(\.0[0-7]+){3}$", clean_host):
        return True

    if re.match(r"^[0-9]+(\.[0-9]+){0,3}$", clean_host):
        try:
            socket.inet_aton(clean_host)
            return True
        except OSError:
            return False

    return False


def count_subdomains(hostname: str) -> int:
    if not hostname or is_ip_address(hostname):
        return 0

    parts = [p.lower() for p in hostname.split(".") if p]
    if len(parts) <= 1:
        return 0

    parts[-1] = parts[-1].split(":")[0]

    if len(parts) >= 2 and f"{parts[-2]}.{parts[-1]}" in COMMON_TWO_PART_TLDS:
        sub_count = len(parts) - 3
    else:
        sub_count = len(parts) - 2

    return max(0, sub_count)


class URLFeatureExtractor:

    def __init__(self, feature_order: Optional[List[str]] = None):
        self.feature_order = feature_order or FEATURE_NAMES

    def extract(self, raw_url: str) -> Dict[str, int]:
        url = normalize_url(raw_url)
        parsed = urlparse(url)
        hostname = (parsed.hostname or "").lower()
        query = parsed.query or ""
        full_url_lower = url.lower()

        features: Dict[str, int] = {f: 1 for f in self.feature_order}

        features["having_IPhaving_IP_Address"] = -1 if is_ip_address(hostname) else 1

        url_len = len(url)
        if url_len < 54:
            features["URLURL_Length"] = 1
        elif 54 <= url_len <= 75:
            features["URLURL_Length"] = 0
        else:
            features["URLURL_Length"] = -1

        features["Shortining_Service"] = (
            -1
            if any(
                hostname == service or hostname.endswith(f".{service}")
                for service in URL_SHORTENERS
            )
            else 1
        )

        features["having_At_Symbol"] = -1 if "@" in url else 1

        scheme_offset = len(parsed.scheme) + 3 if parsed.scheme else 0
        features["double_slash_redirecting"] = (
            -1 if url.find("//", scheme_offset) != -1 else 1
        )

        features["Prefix_Suffix"] = -1 if "-" in hostname else 1

        sub_count = count_subdomains(hostname)
        if sub_count == 0 or sub_count == 1:
            features["having_Sub_Domain"] = 1
        elif sub_count == 2:
            features["having_Sub_Domain"] = 0
        else:
            features["having_Sub_Domain"] = -1

        features["SSLfinal_State"] = 1 if parsed.scheme == "https" else -1

        features["Domain_registeration_length"] = (
            -1 if features["Shortining_Service"] == -1 or sub_count > 2 else 1
        )

        features["Favicon"] = 1

        try:
            port = parsed.port
            features["port"] = -1 if (port is not None and port not in STANDARD_PORTS) else 1
        except ValueError:
            features["port"] = -1

        features["HTTPS_token"] = -1 if "https" in hostname else 1

        features["Request_URL"] = -1 if features["having_Sub_Domain"] == -1 else 1

        if features["having_At_Symbol"] == -1 or features["URLURL_Length"] == -1:
            features["URL_of_Anchor"] = -1
        else:
            features["URL_of_Anchor"] = 1

        features["Links_in_tags"] = (
            -1 if features["Prefix_Suffix"] == -1 and features["SSLfinal_State"] == -1 else 1
        )

        if "about:blank" in full_url_lower or "javascript:" in full_url_lower:
            features["SFH"] = -1
        else:
            features["SFH"] = 1

        if "mailto:" in full_url_lower or "mail()" in full_url_lower:
            features["Submitting_to_email"] = -1
        else:
            features["Submitting_to_email"] = 1

        features["Abnormal_URL"] = -1 if features["having_IPhaving_IP_Address"] == -1 else 1

        query_lower = query.lower()
        if (
            "redirect=" in query_lower
            or "next=" in query_lower
            or "url=" in query_lower
            or "dest=" in query_lower
        ):
            features["Redirect"] = 0
        else:
            features["Redirect"] = 1

        features["on_mouseover"] = 1
        features["RightClick"] = 1

        if "popup" in query_lower or "window.open" in full_url_lower:
            features["popUpWidnow"] = -1
        else:
            features["popUpWidnow"] = 1

        if "iframe" in query_lower:
            features["Iframe"] = -1
        else:
            features["Iframe"] = 1

        features["age_of_domain"] = -1 if features["Shortining_Service"] == -1 else 1
        features["DNSRecord"] = 1

        if features["Shortining_Service"] == -1 or features["having_Sub_Domain"] == -1:
            features["web_traffic"] = -1
        else:
            features["web_traffic"] = 1

        if features["having_IPhaving_IP_Address"] == -1 or features["having_At_Symbol"] == -1:
            features["Page_Rank"] = -1
        else:
            features["Page_Rank"] = 1

        features["Google_Index"] = 1
        features["Links_pointing_to_page"] = 1

        risk_flags = sum(1 for v in features.values() if v == -1)
        features["Statistical_report"] = -1 if risk_flags >= 3 else 1

        return features

    def to_dataframe(self, raw_url: str) -> "pd.DataFrame":
        import pandas as pd

        features_dict = self.extract(raw_url)
        ordered_values = [features_dict[k] for k in self.feature_order]
        return pd.DataFrame([ordered_values], columns=self.feature_order)


def extract_features(raw_url: str, feature_order: Optional[List[str]] = None) -> Dict[str, int]:
    extractor = URLFeatureExtractor(feature_order)
    return extractor.extract(raw_url)

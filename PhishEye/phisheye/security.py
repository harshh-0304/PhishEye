import re


def defang_url(url: str, bracket_dots: bool = True) -> str:
    if not url:
        return ""

    defanged = url.strip()

    defanged = re.sub(r"^https://", "hxxps[://]", defanged, flags=re.IGNORECASE)
    defanged = re.sub(r"^http://", "hxxp[://]", defanged, flags=re.IGNORECASE)
    defanged = re.sub(r"^ftp://", "fxp[://]", defanged, flags=re.IGNORECASE)

    if bracket_dots:
        defanged = defanged.replace(".", "[.]")

    return defanged


def refang_url(url: str) -> str:
    if not url:
        return ""

    refanged = url.strip()

    refanged = refanged.replace("[.]", ".")
    refanged = refanged.replace("(.)", ".")

    refanged = refanged.replace("[:]", ":")
    refanged = refanged.replace("[/]", "/")
    refanged = refanged.replace("[@]", "@")
    refanged = refanged.replace("[://]", "://")
    refanged = refanged.replace("(://)", "://")

    refanged = re.sub(r"^hxxps://", "https://", refanged, flags=re.IGNORECASE)
    refanged = re.sub(r"^hxxp://", "http://", refanged, flags=re.IGNORECASE)
    refanged = re.sub(r"^fxp://", "ftp://", refanged, flags=re.IGNORECASE)

    return refanged


def is_defanged(url: str) -> bool:
    if not url:
        return False
    markers = ["[.]", "(.)", "hxxp", "fxp", "[://]", "(://)", "[:]", "[@]"]
    return any(marker in url.lower() for marker in markers)

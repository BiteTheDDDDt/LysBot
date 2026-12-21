"""HTTP(S) destinations in replies. Matching never rewrites the delivered URL."""
import re
from collections import defaultdict


SOURCE_LINK = re.compile(
    r"^[ \t]*(?P<standalone>https?://[^\s<>|｜]+)[ \t]*\r?$"
    r"|(?P<image>!)?\[(?P<label>[^\[\]\n]*)\]\((?P<link>https?://(?:[^\s<>()]|\([^\s<>()]*\))+)\)"
    r"|<(?P<auto>https?://[^\s<>]+)>"
    r"|(?P<bare>https?://[^\s<>|`，。；！？、【】《》“”｜]+)",
    re.I | re.M,
)


def destination(match: re.Match) -> tuple[str, str]:
    """Return the destination and any surrounding punctuation consumed with it."""
    raw = match["standalone"] or match["link"] or match["auto"] or match["bare"]
    url = raw
    if match["bare"]:
        url = raw.rstrip(".,;!")
        # Preserve parentheses in the address, including nested ones.
        for left, right in (("(", ")"), ("（", "）")):
            if url.endswith(right) and url.count(right) > url.count(left):
                url = url[:-1]
        if match.start() and match.string[match.start() - 1] == "*":
            url = url.rstrip("*")
    return url, raw[len(url):]


def _without_tracking(url: str) -> str:
    # Keep path, encoding, parameter order, repeated fields and fragment byte-for-byte.
    address, hash_mark, fragment = url.partition("#")
    path, sep, query = address.partition("?")
    if not sep:
        return url
    fields = [part for part in query.split("&") if part.partition("=")[0] != "utm_source"]
    return path + ("?" + "&".join(fields) if fields else "") + hash_mark + fragment


def citation_tokens(text: str, urls: dict[str, str | None]) -> set[str]:
    """Prefer exact URLs. A tracking-only variant must identify one source unambiguously."""
    exact, variants = defaultdict(set), defaultdict(set)
    for ref, url in urls.items():
        if url:
            exact[url].add(ref)
            variants[_without_tracking(url)].add(ref)
    found = set()

    def reference(match: re.Match) -> str:
        url, _ = destination(match)
        raw = match["bare"] or url
        if match["standalone"]:
            url = url.rstrip("。")
        candidates = exact.get(raw) or exact.get(url) or variants.get(_without_tracking(url), ())
        if len(candidates) == 1:
            found.update(candidates)
        # An ID occurring in a URL path or query is not an explicit reference.
        return " " + (match["label"] or "") + " "

    prose = SOURCE_LINK.sub(reference, text) if "://" in text else text
    found.update(re.findall(r"[A-Za-z0-9_:-]+", prose))
    return found

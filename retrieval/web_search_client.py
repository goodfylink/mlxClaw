from dataclasses import asdict, dataclass
from html import unescape
import re
from urllib.parse import parse_qs, quote_plus, urlparse


@dataclass(frozen=True)
class SearchResult:
    title: str
    url: str
    snippet: str
    source: str = "duckduckgo"

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class SearchResponse:
    results: list[SearchResult]
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None

    def results_as_dicts(self) -> list[dict]:
        return [result.to_dict() for result in self.results]


class WebSearchClient:
    def __init__(self,provider: str = "duckduckgo",timeout_seconds: float = 10):
        self.provider = provider
        self.timeout_seconds = timeout_seconds

    def search(self,query: str,max_results: int = 5) -> SearchResponse:
        if self.provider != "duckduckgo":
            return SearchResponse(
                results=[],
                error=f"unsupported search provider: {self.provider}",
            )
        return self._duckduckgo_search(query,max_results=max_results)

    def _duckduckgo_search(self,query: str,max_results: int) -> SearchResponse:
        requests = self._requests()
        if requests is None:
            return SearchResponse(results=[],error="search dependency missing: requests")

        url = f"https://duckduckgo.com/html/?q={quote_plus(query)}"
        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124 Safari/537.36"
            )
        }

        try:
            response = requests.get(
                url,
                headers=headers,
                timeout=self.timeout_seconds,
            )
            response.raise_for_status()
        except Exception as exc:
            return SearchResponse(results=[],error=str(exc))

        results = []
        seen_urls = set()
        for item in re.findall(
                r'<div[^>]+class="[^"]*\bresult\b[^"]*"[^>]*>(.*?)</div>\s*</div>',
                response.text,
                flags=re.S,
        ):
            title_match = re.search(
                r'<a[^>]+class="[^"]*\bresult__a\b[^"]*"[^>]+href="([^"]+)"[^>]*>(.*?)</a>',
                item,
                flags=re.S,
            )
            if title_match is None:
                continue

            link = title_match.group(1)
            title = strip_html(title_match.group(2))
            snippet_match = re.search(
                r'<a[^>]+class="[^"]*\bresult__snippet\b[^"]*"[^>]*>(.*?)</a>',
                item,
                flags=re.S,
            )
            if snippet_match is None:
                snippet_match = re.search(
                    r'<div[^>]+class="[^"]*\bresult__snippet\b[^"]*"[^>]*>(.*?)</div>',
                    item,
                    flags=re.S,
                )
            snippet = strip_html(snippet_match.group(1)) if snippet_match else ""
            link = normalize_duckduckgo_url(unescape(link))
            if is_ad_or_tracking_url(link):
                continue
            if not link or link in seen_urls:
                continue
            seen_urls.add(link)
            if not snippet:
                snippet = self._fetch_page_snippet(link)
            results.append(
                SearchResult(
                    title=unescape(title),
                    url=link,
                    snippet=unescape(snippet),
                )
            )
            if len(results) >= max_results:
                break

        return SearchResponse(results=results,error=None)

    def _requests(self):
        try:
            import requests
        except Exception:
            return None
        return requests

    def _fetch_page_snippet(self,url: str,max_chars: int = 500) -> str:
        requests = self._requests()
        if requests is None or is_ad_or_tracking_url(url):
            return ""

        try:
            response = requests.get(
                url,
                headers={
                    "User-Agent": (
                        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124 Safari/537.36"
                    )
                },
                timeout=min(float(self.timeout_seconds),5.0),
            )
            response.raise_for_status()
        except Exception:
            return ""

        content_type = response.headers.get("content-type","").lower()
        if content_type and "html" not in content_type:
            return ""

        html = response.text[:200_000]
        for pattern in [
            r'<meta[^>]+name=["\\\']description["\\\'][^>]+content=["\\\']([^"\\\']+)["\\\']',
            r'<meta[^>]+property=["\\\']og:description["\\\'][^>]+content=["\\\']([^"\\\']+)["\\\']',
            r'<p[^>]*>(.*?)</p>',
        ]:
            match = re.search(pattern,html,flags=re.I | re.S)
            if match:
                snippet = strip_html(match.group(1))
                if snippet:
                    return snippet[:max_chars]
        return ""


def strip_html(value: str) -> str:
    text = re.sub(r"<[^>]+>"," ",value)
    text = unescape(text)
    return " ".join(text.split())


def normalize_duckduckgo_url(value: str) -> str:
    parsed = urlparse(value)
    if parsed.netloc.endswith("duckduckgo.com") and parsed.path.startswith("/l/"):
        target = parse_qs(parsed.query).get("uddg")
        if target:
            return target[0]
    if value.startswith("//duckduckgo.com/l/"):
        parsed = urlparse("https:" + value)
        target = parse_qs(parsed.query).get("uddg")
        if target:
            return target[0]
    return value


def is_ad_or_tracking_url(value: str) -> bool:
    parsed = urlparse(value if not value.startswith("//") else "https:" + value)
    host = parsed.netloc.lower()
    path = parsed.path.lower()
    if host.endswith("duckduckgo.com") and path.startswith("/y.js"):
        return True
    if host.endswith("bing.com") and "/aclick" in path:
        return True
    if "ad_domain=" in parsed.query or "ad_provider=" in parsed.query:
        return True
    return False

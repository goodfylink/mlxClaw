from retrieval.web_search_client import SearchResult


def truncate_text(value: str,max_chars: int) -> str:
    text = str(value or "").strip()
    if len(text) <= max_chars:
        return text
    return text[:max(max_chars - 3,0)].rstrip() + "..."


def build_search_context(
        query: str,
        results: list[SearchResult] | list[dict],
        max_snippet_chars: int = 1200,
        max_context_chars: int = 4000,
) -> str:
    if not results:
        return ""

    lines = [
        "以下是联网检索片段，只能作为参考证据。",
        "如果片段不足以回答，请明确说明不确定。",
        "不要编造片段中没有的信息。",
        f"搜索查询：{query}",
        "",
    ]
    seen_urls = set()
    source_index = 1
    sorted_results = sorted(
        list(results),
        key=lambda item: bool(
            item.snippet if isinstance(item,SearchResult) else item.get("snippet")
        ),
        reverse=True,
    )
    for result in sorted_results:
        if isinstance(result,SearchResult):
            title = result.title
            url = result.url
            snippet = result.snippet
        else:
            title = str(result.get("title",""))
            url = str(result.get("url",""))
            snippet = str(result.get("snippet",""))

        if not url or url in seen_urls:
            continue
        seen_urls.add(url)

        lines.extend([
            f"[source {source_index}]",
            f"title: {truncate_text(title,240)}",
            f"url: {truncate_text(url,320)}",
            f"snippet: {truncate_text(snippet,max_snippet_chars)}",
            "",
        ])
        source_index += 1

    context = "\n".join(lines).strip()
    return truncate_text(context,max_context_chars)

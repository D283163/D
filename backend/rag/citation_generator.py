def make_citations(results: dict) -> list[dict]:
    citations = []
    for group_name, group in results.items():
        for item in group:
            payload = item.get("payload", {})
            citations.append({
                "type": group_name,
                "source": payload.get("source"),
                "page": payload.get("page"),
                "score": item.get("score"),
            })
    return citations

def build_context(results: dict) -> str:
    parts = []

    for item in results.get("text_results", []):
        payload = item.get("payload", {})
        content = payload.get("content", "")
        source = payload.get("source", "")
        score = item.get("score", 0)
        parts.append(f"[TEXT score={score:.3f} source={source}]\n{content}")

    for item in results.get("image_results", []):
        payload = item.get("payload", {})
        source = payload.get("source", "")
        caption = payload.get("caption", "")
        score = item.get("score", 0)
        parts.append(f"[IMAGE score={score:.3f} source={source}]\n{caption}")

    return "\n\n".join(parts)

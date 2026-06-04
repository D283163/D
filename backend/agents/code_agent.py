from backend.agents.tools import search_code, read_file, generate_patch


class CodeAgent:
    def locate_and_patch(self, repo_path: str, query: str, instruction: str) -> dict:
        hits = search_code(repo_path, query)
        if not hits["hits"]:
            return {"error": "no code hits found", "query": query}

        target = hits["hits"][0]["path"]
        content = read_file(target)
        patch = generate_patch(target, instruction)
        return {
            "target_file": target,
            "file_content_preview": content.get("content", "")[:1000],
            "patch": patch,
        }

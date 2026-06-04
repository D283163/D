class AgentPlanner:
    """Rule-based planner.

    真实工程可以替换为 LangGraph/ReAct/function calling。
    """

    def plan(self, task: str, repo_path: str | None = None, image_path: str | None = None) -> list[dict]:
        steps = []
        t = task.lower()

        if image_path:
            steps.append({"tool": "ocr_image", "args": {"image_path": image_path}})
            steps.append({"tool": "analyze_image", "args": {"image_path": image_path, "question": task}})

        if repo_path:
            query = "error" if ("报错" in task or "error" in t or "bug" in t) else task[:30]
            steps.append({"tool": "search_code", "args": {"repo_path": repo_path, "query": query}})

        if "修复" in task or "patch" in t or "修改" in task or "fix" in t:
            steps.append({"tool": "generate_patch", "args": {"file_path": "TODO_FROM_SEARCH_RESULT", "instruction": task}})

        if not steps:
            steps.append({"tool": "read_file", "args": {"path": "README.md"}})

        return steps

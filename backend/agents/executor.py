from backend.agents.planner import AgentPlanner
from backend.agents.tools import AVAILABLE_TOOLS


class AgentExecutor:
    def __init__(self):
        self.planner = AgentPlanner()

    def run(self, task: str, repo_path: str | None = None, image_path: str | None = None) -> dict:
        steps = self.planner.plan(task, repo_path=repo_path, image_path=image_path)
        traces = []
        memory = {}

        for step in steps:
            tool_name = step["tool"]
            args = dict(step.get("args", {}))

            # Very simple data dependency: use first search result as patch target.
            if args.get("file_path") == "TODO_FROM_SEARCH_RESULT":
                args["file_path"] = memory.get("first_code_hit", "TODO")

            tool = AVAILABLE_TOOLS.get(tool_name)
            if tool is None:
                traces.append({"tool": tool_name, "error": "tool not found"})
                continue

            try:
                result = tool(**args)
                if tool_name == "search_code" and result.get("hits"):
                    memory["first_code_hit"] = result["hits"][0]["path"]
            except Exception as e:
                result = {"error": str(e)}

            traces.append({"tool": tool_name, "args": args, "result": result})

        return {
            "task": task,
            "steps": steps,
            "traces": traces,
            "final": "Agent execution finished. 下一步可把 planner 替换成 LangGraph 或函数调用模型。",
        }

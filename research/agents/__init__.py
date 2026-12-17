"""Search a flagged name, then ask OpenAI whether it looks like a landmine."""

from research.agents.pipeline import analyze_flag, analyze_request

__all__ = ["analyze_flag", "analyze_request"]

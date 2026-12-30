"""Builtin tools.

Registration is the single place a tool becomes visible to every agent. The
endoscopy triage tools follow the same path as ``memory``, ``wiki_search`` and
``neo4j_query`` rather than being reachable only by direct import.
"""

from tools.builtin.endo_classify_tool import EndoClassifyTool
from tools.builtin.endo_detect_tool import EndoDetectTool
from tools.builtin.endo_enhance_tool import EndoEnhanceTool
from tools.builtin.endo_report_tool import EndoReportTool
from tools.builtin.endo_segment_tool import EndoSegmentTool
from tools.builtin.endo_vqa_tool import EndoVQATool
from tools.builtin.memory import MemoryTool
from tools.builtin.neo4j import Neo4jTool
from tools.builtin.python_analysis import PythonAnalysisTool
from tools.builtin.user_memory import UserScopedMemoryTool
from tools.builtin.web_search import WebSearchTool
from tools.builtin.wiki import WikiTool

__all__ = [
    "MemoryTool",
    "WikiTool",
    "Neo4jTool",
    # Personal Health Agent (PHA) tools (local — no Modal sandbox).
    "PythonAnalysisTool",
    "WebSearchTool",
    "UserScopedMemoryTool",
    # Endoscopy triage pipeline.
    "EndoClassifyTool",
    "EndoDetectTool",
    "EndoSegmentTool",
    "EndoEnhanceTool",
    "EndoVQATool",
    "EndoReportTool",
]


def get_all_builtin_tools() -> list[type]:
    return [
        MemoryTool,
        WikiTool,
        Neo4jTool,
        # Personal Health Agent (PHA) tools.
        PythonAnalysisTool,
        WebSearchTool,
        UserScopedMemoryTool,
        # Endoscopy triage pipeline, in the order the workflow uses them.
        EndoDetectTool,
        EndoClassifyTool,
        EndoSegmentTool,
        EndoEnhanceTool,
        EndoVQATool,
        EndoReportTool,
    ]

"""Lightweight C/C++ syntax and program-dependence analysis."""

from tree_sitter_backend.backend import TreeSitterBackend
from tree_sitter_backend.compile_db import (
    COMPILE_COMMANDS_NAME,
    CompileDatabase,
    CompileDatabaseError,
    default_compile_commands,
)
from tree_sitter_backend.graph_cache import (
    GraphCache,
    GraphCacheContext,
    clear_graph_cache,
    configure_graph_cache,
    get_graph_cache,
    graph_cache_stats,
)
from tree_sitter_backend.models import (
    BasicBlock,
    CallRef,
    CFGEdge,
    CodeIndex,
    FunctionGraph,
    FunctionInfo,
    FunctionResolution,
    GraphEdge,
    GraphNode,
    MacroInvocation,
    TypeContext,
)
from tree_sitter_backend.preprocess_cache import (
    clear_preprocess_cache,
    configure_preprocess_cache,
    get_preprocess_cache,
    preprocess_cache_stats,
)
from tree_sitter_backend.project_index import (
    ProjectSyntaxIndex,
    build_project_syntax_index,
    discover_project_source_files,
)
from tree_sitter_backend.syntax import SyntaxNode, snapshot_tree
from tree_sitter_backend.worker import build_index_isolated

__all__ = [
    "CallRef",
    "BasicBlock",
    "CFGEdge",
    "CodeIndex",
    "COMPILE_COMMANDS_NAME",
    "CompileDatabase",
    "CompileDatabaseError",
    "FunctionGraph",
    "FunctionInfo",
    "FunctionResolution",
    "GraphEdge",
    "GraphCache",
    "GraphCacheContext",
    "GraphNode",
    "MacroInvocation",
    "TypeContext",
    "ProjectSyntaxIndex",
    "TreeSitterBackend",
    "build_index_isolated",
    "build_project_syntax_index",
    "discover_project_source_files",
    "default_compile_commands",
    "clear_preprocess_cache",
    "clear_graph_cache",
    "configure_graph_cache",
    "configure_preprocess_cache",
    "get_preprocess_cache",
    "get_graph_cache",
    "graph_cache_stats",
    "preprocess_cache_stats",
    "SyntaxNode",
    "snapshot_tree",
]

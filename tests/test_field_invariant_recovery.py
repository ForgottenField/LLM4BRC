"""Tests for field-state invariant recovery in Stage 5."""

from pathlib import Path

from pipeline.field_invariant_recovery import (
    recover_field_implication_facts,
)
from pipeline.lite_graph import _build_lite_sdg
from tree_sitter_backend import TreeSitterBackend


def test_recovers_flag_pointer_implication_candidate(
    tmp_path: Path,
) -> None:
    source = tmp_path / "bitfield.cc"
    source.write_text(
        "struct Bits {\n"
        "  bool filterEnabled_; \n"
        "  int* filterBitfield_;\n"
        "  void enable() {\n"
        "    filterBitfield_ = new int[8];\n"
        "    filterEnabled_ = true;\n"
        "  }\n"
        "  void clear() {\n"
        "    filterBitfield_ = nullptr;\n"
        "    filterEnabled_ = false;\n"
        "  }\n"
        "};\n",
        encoding="utf-8",
    )
    index = TreeSitterBackend().build_index([source], tmp_path)
    sdg = _build_lite_sdg(index)

    facts = recover_field_implication_facts(sdg)

    assert any(
        fact.subject == "filterBitfield_"
        and "filterEnabled_" in fact.condition
        for fact in facts
    )

#!/usr/bin/env bash
# Build the call graph builder clang tool.
set -euo pipefail
cd "$(dirname "$0")"

BUILD_DIR="${BUILD_DIR:-build}"
CXX_BIN="${CXX:-clang++}"
LLVM_CONFIG_BIN="${LLVM_CONFIG:-llvm-config}"
CLANG_INCLUDE="${CLANG_INCLUDE:-/usr/lib/llvm-14/include}"

mkdir -p "${BUILD_DIR}"

if ! command -v "${CXX_BIN}" >/dev/null 2>&1; then
  echo "C++ compiler not found: ${CXX_BIN}" >&2
  exit 1
fi
if ! command -v "${LLVM_CONFIG_BIN}" >/dev/null 2>&1; then
  echo "llvm-config not found: ${LLVM_CONFIG_BIN}" >&2
  exit 1
fi

LLVM_CXXFLAGS="$("${LLVM_CONFIG_BIN}" --cxxflags)"
LLVM_INCLUDE="$("${LLVM_CONFIG_BIN}" --includedir)"
LLVM_LIBDIR="$("${LLVM_CONFIG_BIN}" --libdir)"

echo "==> Building call_graph_builder ..."

"${CXX_BIN}" -o "${BUILD_DIR}/call_graph_builder" \
  ${LLVM_CXXFLAGS} \
  -I"${LLVM_INCLUDE}" \
  -I"${CLANG_INCLUDE}" \
  -L"${LLVM_LIBDIR}" \
  CallGraphBuilder.cpp \
  -lclang-cpp \
  -lLLVM

echo "==> Tool built: ${BUILD_DIR}/call_graph_builder"

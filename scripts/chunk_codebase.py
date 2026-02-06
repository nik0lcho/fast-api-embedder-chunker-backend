#!/usr/bin/env python3
"""
Tree-sitter based codebase chunker with improved token balance.

Integrates semantic chunking logic with a clean CLI interface.
Supports many languages including Vue SFCs via tree_sitter_languages.
"""

from __future__ import annotations

import os
import re
import json
import hashlib
import argparse
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from dotenv import load_dotenv

load_dotenv()

from tree_sitter_languages import get_parser as get_ts_languages_parser

try:
    import tiktoken
except ImportError:
    tiktoken = None

# ----------------------------
# Config
# ----------------------------

EXT_TO_LANG = {
    ".py": "python",
    ".js": "javascript",
    ".jsx": "javascript",
    ".ts": "typescript",
    ".tsx": "tsx",
    ".go": "go",
    ".java": "java",
    ".rb": "ruby",
    ".rs": "rust",
    ".c": "c",
    ".h": "c",
    ".cpp": "cpp",
    ".hpp": "cpp",
    ".cs": "c_sharp",
    ".php": "php",
    ".vue": "vue",
}

DEFAULT_EXCLUDE_DIRS = {
    ".git", ".hg", ".svn",
    "node_modules", "dist", "build", "out",
    ".venv", "venv", "__pycache__",
    "target", ".next", ".nuxt",
}

MAX_FILE_BYTES = 2_000_000  # 2MB


# ----------------------------
# Data structures
# ----------------------------

@dataclass
class AtomicChunk:
    atom_id: str
    repo_id: str
    file_path: str
    language: str
    kind: str
    name: Optional[str]
    start_line: int
    end_line: int
    start_byte: int
    end_byte: int
    text: str
    text_hash: str
    extra: Dict[str, Any]


@dataclass
class CompositeChunk:
    chunk_id: str
    repo_id: str
    file_path: str
    language: str
    start_line: int
    end_line: int
    token_count: int
    atom_ids: List[str]
    atom_provenance: List[Dict[str, Any]]
    text: str
    tsvector: Optional[str] = None


# ----------------------------
# Helpers
# ----------------------------

def sha1(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8", errors="ignore")).hexdigest()


def read_text_file(path: str) -> Optional[str]:
    try:
        if os.path.getsize(path) > MAX_FILE_BYTES:
            return None
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()
    except OSError:
        return None


def get_language_for_file(path: str) -> Optional[str]:
    _, ext = os.path.splitext(path)
    return EXT_TO_LANG.get(ext.lower())


def count_tokens(text: str, model: str = "text-embedding-3-large") -> int:
    """Accurate if tiktoken is available. Fallback: rough estimate (~4 chars/token)."""
    if tiktoken is not None:
        try:
            enc = tiktoken.encoding_for_model(model)
        except KeyError:
            enc = tiktoken.get_encoding("cl100k_base")
        return len(enc.encode(text))
    return max(1, len(text) // 4)


def iter_repo_files(root: str, exclude_dirs: set[str]) -> Iterable[str]:
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in exclude_dirs and not d.startswith(".")]
        for fn in filenames:
            if fn.startswith("."):
                continue
            path = os.path.join(dirpath, fn)
            if get_language_for_file(path):
                yield path


def _compute_line_from_byte(source: str, byte_index: int) -> int:
    """Return 1-based line number for a given byte index."""
    if byte_index <= 0:
        return 1
    b = source.encode("utf-8", errors="ignore")[:byte_index]
    return b.count(b"\n") + 1


# ----------------------------
# Tree-sitter parser selection
# ----------------------------

def get_parser(language: str):
    """
    Get a tree-sitter Parser for a language.

    - Non-Vue: provided by tree_sitter_languages.
    - Vue: best-effort — if the vue grammar is missing, return None so callers can
      fall back to regex-based SFC splitting instead of crashing the whole job.
    """
    if language != "vue":
        return get_ts_languages_parser(language)

    try:
        from tree_sitter import Parser
    except Exception:
        return None  # tree-sitter not available

    vue_lang = None
    tried: List[str] = []
    for modname in ("tree_sitter_vue3", "tree_sitter_vue3".replace(" ", ""), "treesitter_vue3", "tree_sitter_vue"):
        tried.append(modname)
        try:
            mod = __import__(modname)
            if hasattr(mod, "language") and callable(getattr(mod, "language")):
                vue_lang = mod.language()
                break
            for attr in ("LANGUAGE", "VUE_LANGUAGE", "VUE3_LANGUAGE"):
                if hasattr(mod, attr):
                    vue_lang = getattr(mod, attr)
                    break
            if vue_lang is not None:
                break
        except Exception:
            continue

    if vue_lang is None:
        return None

    p = Parser()
    try:
        p.set_language(vue_lang)
    except Exception:
        try:
            p.language = vue_lang
        except Exception:
            return None
    return p


# ----------------------------
# Tree-sitter node extraction
# ----------------------------

def node_text(source: str, start_byte: int, end_byte: int) -> str:
    return source.encode("utf-8", errors="ignore")[start_byte:end_byte].decode("utf-8", errors="ignore")


def node_name_best_effort(node) -> Optional[str]:
    for field in ("name", "identifier", "property_identifier", "type_identifier"):
        try:
            child = node.child_by_field_name(field)
            if child is not None:
                return child.text.decode("utf-8", errors="ignore")
        except Exception:
            pass

    try:
        for c in node.children:
            if c.type in ("identifier", "type_identifier", "property_identifier"):
                return c.text.decode("utf-8", errors="ignore")
    except Exception:
        pass
    return None


def classify_node_kind(lang: str, node_type: str) -> Optional[str]:
    # Common across many grammars
    if node_type in ("function_definition", "function_declaration"):
        return "function"
    if node_type in ("method_definition",):
        return "method"
    if node_type in ("class_definition", "class_declaration"):
        return "class"
    if node_type in ("interface_declaration", "type_alias_declaration", "enum_declaration", "struct_specifier"):
        return "type"
    if node_type in ("struct_declaration",):
        return "type"

    # Language-specific
    if lang in ("typescript", "tsx", "javascript"):
        if node_type in ("lexical_declaration", "variable_declaration"):
            return None

    if lang == "go":
        if node_type in ("method_declaration",):
            return "method"
        if node_type in ("type_declaration",):
            return "type"
        if node_type in ("function_declaration",):
            return "function"

    if lang == "python":
        if node_type == "function_definition":
            return "function"
        if node_type == "class_definition":
            return "class"

    return None


def walk_nodes(root) -> Iterable[Any]:
    stack = [root]
    while stack:
        n = stack.pop()
        yield n
        try:
            for c in reversed(n.children):
                stack.append(c)
        except Exception:
            continue


def extract_module_header(source: str, max_lines: int = 80) -> Optional[Tuple[int, int, int, int, str]]:
    lines = source.splitlines(True)
    if not lines:
        return None
    taken = lines[:max_lines]
    text = "".join(taken)
    end_byte = len(text.encode("utf-8", errors="ignore"))
    return (1, min(len(taken), max_lines), 0, end_byte, text)


# ----------------------------
# Vue SFC extraction helpers
# ----------------------------

_SFC_BLOCK_RE = re.compile(
    r"(?is)<(?P<tag>template|script|style)\b(?P<attrs>[^>]*)>(?P<content>.*?)</\s*(?P=tag)\s*>"
)


def _parse_sfc_attrs(attrs: str) -> Dict[str, str]:
    """Very small attribute parser for SFC tags (best-effort)."""
    out: Dict[str, str] = {}
    if not attrs:
        return out
    for m in re.finditer(r"""(?is)\b([:\w-]+)(?:\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'>]+)))?""", attrs):
        k = (m.group(1) or "").strip().lower()
        v = (m.group(2) or m.group(3) or m.group(4) or "").strip()
        if k:
            out[k] = v
    return out


def _extract_vue_sfc_blocks_via_regex(source: str) -> List[Dict[str, Any]]:
    """Regex fallback for Vue SFC block extraction."""
    blocks: List[Dict[str, Any]] = []
    bsrc = source.encode("utf-8", errors="ignore")
    for m in _SFC_BLOCK_RE.finditer(source):
        tag = m.group("tag").lower()
        attrs_s = m.group("attrs") or ""
        attrs = _parse_sfc_attrs(attrs_s)
        full_text = m.group(0)
        inner_text = m.group("content") or ""

        hint_byte = len(source[: m.start()].encode("utf-8", errors="ignore"))
        full_b = full_text.encode("utf-8", errors="ignore")
        full_start = bsrc.find(full_b, max(0, hint_byte - 64))
        if full_start < 0:
            continue
        full_end = full_start + len(full_b)

        gt = full_b.find(b">")
        lt = full_b.rfind(b"<")
        if gt < 0 or lt < 0 or lt <= gt:
            inner_start = full_start
            inner_end = full_end
            inner_b = full_b
        else:
            inner_start = full_start + gt + 1
            inner_end = full_start + lt
            inner_b = bsrc[inner_start:inner_end]

        blocks.append({
            "tag": tag,
            "attrs": attrs,
            "full_start_byte": full_start,
            "full_end_byte": full_end,
            "inner_start_byte": inner_start,
            "inner_end_byte": inner_end,
            "inner_text": inner_b.decode("utf-8", errors="ignore"),
        })
    return blocks


def _extract_vue_sfc_blocks_via_tree_sitter(source: str) -> Optional[List[Dict[str, Any]]]:
    """Best-effort attempt to locate SFC blocks using tree-sitter-vue3."""
    parser = get_parser("vue")
    if parser is None:
        return None

    try:
        tree = parser.parse(bytes(source, "utf-8", errors="ignore"))
        root = tree.root_node
    except Exception:
        return None

    blocks: List[Dict[str, Any]] = []
    bsrc = source.encode("utf-8", errors="ignore")

    for n in walk_nodes(root):
        try:
            if n.start_byte is None or n.end_byte is None:
                continue
            if n.end_byte - n.start_byte < 20:
                continue
            txt_b = bsrc[n.start_byte:n.end_byte]
            if not (txt_b.startswith(b"<") and b"</" in txt_b):
                continue
            head = txt_b[:200].lower()
            tag = None
            if head.startswith(b"<template"):
                tag = "template"
            elif head.startswith(b"<script"):
                tag = "script"
            elif head.startswith(b"<style"):
                tag = "style"
            if tag is None:
                continue

            if (b"</" + tag.encode("ascii") + b">") not in txt_b.lower():
                if re.search(rb"(?is)</\s*%s\s*>" % tag.encode("ascii"), txt_b) is None:
                    continue

            gt = txt_b.find(b">")
            lt = txt_b.rfind(b"<")
            if gt < 0 or lt < 0 or lt <= gt:
                continue

            open_tag_b = txt_b[:gt + 1]
            m = re.match(rb"(?is)<\s*(template|script|style)\b([^>]*)>", open_tag_b)
            attrs_s = ""
            if m:
                attrs_s = (m.group(2) or b"").decode("utf-8", errors="ignore")
            attrs = _parse_sfc_attrs(attrs_s)

            inner_start = n.start_byte + gt + 1
            inner_end = n.start_byte + lt
            inner_b = bsrc[inner_start:inner_end]

            blocks.append({
                "tag": tag,
                "attrs": attrs,
                "full_start_byte": n.start_byte,
                "full_end_byte": n.end_byte,
                "inner_start_byte": inner_start,
                "inner_end_byte": inner_end,
                "inner_text": inner_b.decode("utf-8", errors="ignore"),
            })
        except Exception:
            continue

    if not blocks:
        return None

    blocks.sort(key=lambda d: (d["full_start_byte"], d["full_end_byte"]))
    return blocks


def extract_atomic_chunks_from_source(
        repo_id: str,
        file_path: str,
        language: str,
        source: str,
        base_line_offset: int = 0,
        base_byte_offset: int = 0,
) -> List[AtomicChunk]:
    """Extract atomics from a source string in a language."""
    parser = get_parser(language)
    tree = parser.parse(bytes(source, "utf-8", errors="ignore"))
    root = tree.root_node

    atomics: List[AtomicChunk] = []

    for node in walk_nodes(root):
        kind = classify_node_kind(language, node.type)
        if not kind:
            continue

        start_byte = base_byte_offset + node.start_byte
        end_byte = base_byte_offset + node.end_byte
        start_line = base_line_offset + node.start_point[0] + 1
        end_line = base_line_offset + node.end_point[0] + 1

        text = node_text(source, node.start_byte, node.end_byte).strip()
        if not text:
            continue

        name = node_name_best_effort(node)
        atom_id = sha1(f"{repo_id}:{file_path}:{start_byte}:{end_byte}:{sha1(text)}")

        atomics.append(
            AtomicChunk(
                atom_id=atom_id,
                repo_id=repo_id,
                file_path=file_path,
                language=language,
                kind=kind,
                name=name,
                start_line=start_line,
                end_line=end_line,
                start_byte=start_byte,
                end_byte=end_byte,
                text=text,
                text_hash=sha1(text),
                extra={},
            )
        )

    atomics.sort(key=lambda a: (a.start_byte, a.end_byte))
    return atomics


def extract_atomic_chunks_for_vue_file(
        repo_id: str,
        file_path: str,
        source: str,
) -> List[AtomicChunk]:
    """Vue SFC extraction with nested script parsing."""
    atomics: List[AtomicChunk] = []

    header = extract_module_header(source)
    if header:
        start_line, end_line, start_byte, end_byte, text = header
        atom_id = sha1(f"{repo_id}:{file_path}:{start_byte}:{end_byte}:{sha1(text)}")
        atomics.append(
            AtomicChunk(
                atom_id=atom_id,
                repo_id=repo_id,
                file_path=file_path,
                language="vue",
                kind="module_header",
                name=None,
                start_line=start_line,
                end_line=end_line,
                start_byte=start_byte,
                end_byte=end_byte,
                text=text,
                text_hash=sha1(text),
                extra={},
            )
        )

    blocks = _extract_vue_sfc_blocks_via_tree_sitter(source)
    if blocks is None:
        blocks = _extract_vue_sfc_blocks_via_regex(source)

    for b in blocks:
        tag = b["tag"]
        attrs = b.get("attrs", {}) or {}
        full_start = int(b["full_start_byte"])
        full_end = int(b["full_end_byte"])
        inner_start = int(b["inner_start_byte"])
        inner_end = int(b["inner_end_byte"])
        inner_text = (b.get("inner_text") or "").rstrip()

        start_line = _compute_line_from_byte(source, full_start)
        end_line = _compute_line_from_byte(source, full_end)

        kind_map = {
            "template": "sfc_template",
            "script": "sfc_script",
            "style": "sfc_style",
        }
        kind = kind_map.get(tag, "sfc_block")
        name = None

        is_setup = False
        if tag == "script":
            if "setup" in attrs or re.search(r"(?is)\bsetup\b", " ".join(attrs.keys())):
                is_setup = True

        atom_text = node_text(source, full_start, full_end).strip()
        if atom_text:
            atom_id = sha1(f"{repo_id}:{file_path}:{full_start}:{full_end}:{sha1(atom_text)}")
            atomics.append(
                AtomicChunk(
                    atom_id=atom_id,
                    repo_id=repo_id,
                    file_path=file_path,
                    language="vue",
                    kind=kind,
                    name=name,
                    start_line=start_line,
                    end_line=end_line,
                    start_byte=full_start,
                    end_byte=full_end,
                    text=atom_text,
                    text_hash=sha1(atom_text),
                    extra={
                        "sfc_tag": tag,
                        "sfc_attrs": attrs,
                        "inner_start_byte": inner_start,
                        "inner_end_byte": inner_end,
                        "script_setup": is_setup,
                    },
                )
            )

        # Secondary extraction for script content
        if tag == "script" and inner_text.strip():
            lang_attr = (attrs.get("lang") or "").lower().strip()
            script_lang = "typescript" if lang_attr in ("ts", "tsx", "typescript") else "javascript"

            inner_line_offset = _compute_line_from_byte(source, inner_start) - 1
            inner_byte_offset = inner_start

            try:
                inner_atomics = extract_atomic_chunks_from_source(
                    repo_id=repo_id,
                    file_path=file_path,
                    language=script_lang,
                    source=inner_text,
                    base_line_offset=inner_line_offset,
                    base_byte_offset=inner_byte_offset,
                )
                for a in inner_atomics:
                    a.extra = {
                        **a.extra,
                        "vue_sfc": True,
                        "sfc_tag": "script",
                        "script_setup": is_setup,
                        "script_lang": script_lang,
                        "sfc_block_full_start_byte": full_start,
                        "sfc_block_full_end_byte": full_end,
                    }
                atomics.extend(inner_atomics)
            except Exception as e:
                atomics.append(
                    AtomicChunk(
                        atom_id=sha1(
                            f"{repo_id}:{file_path}:{inner_start}:{inner_end}:{sha1(inner_text)}:script_fallback"),
                        repo_id=repo_id,
                        file_path=file_path,
                        language=script_lang,
                        kind="module_header",
                        name=None,
                        start_line=_compute_line_from_byte(source, inner_start),
                        end_line=_compute_line_from_byte(source, inner_end),
                        start_byte=inner_start,
                        end_byte=inner_end,
                        text=inner_text.strip() + "\n",
                        text_hash=sha1(inner_text.strip() + "\n"),
                        extra={
                            "vue_sfc": True,
                            "sfc_tag": "script",
                            "script_setup": is_setup,
                            "script_lang": script_lang,
                            "note": f"secondary parse failed: {e}",
                        },
                    )
                )

    atomics.sort(key=lambda a: (a.start_byte, a.end_byte))
    return atomics


def extract_atomic_chunks_for_file(
        repo_id: str,
        file_path: str,
        language: str,
        source: str
) -> List[AtomicChunk]:
    """Main entry point for atomic extraction."""
    if language == "vue":
        return extract_atomic_chunks_for_vue_file(repo_id, file_path, source)

    parser = get_parser(language)
    tree = parser.parse(bytes(source, "utf-8", errors="ignore"))
    root = tree.root_node

    atomics: List[AtomicChunk] = []

    header = extract_module_header(source)
    if header:
        start_line, end_line, start_byte, end_byte, text = header
        atom_id = sha1(f"{repo_id}:{file_path}:{start_byte}:{end_byte}:{sha1(text)}")
        atomics.append(
            AtomicChunk(
                atom_id=atom_id,
                repo_id=repo_id,
                file_path=file_path,
                language=language,
                kind="module_header",
                name=None,
                start_line=start_line,
                end_line=end_line,
                start_byte=start_byte,
                end_byte=end_byte,
                text=text,
                text_hash=sha1(text),
                extra={},
            )
        )

    for node in walk_nodes(root):
        kind = classify_node_kind(language, node.type)
        if not kind:
            continue

        start_byte = node.start_byte
        end_byte = node.end_byte
        start_line = node.start_point[0] + 1
        end_line = node.end_point[0] + 1

        text = node_text(source, start_byte, end_byte).strip()
        if not text:
            continue

        name = node_name_best_effort(node)
        atom_id = sha1(f"{repo_id}:{file_path}:{start_byte}:{end_byte}:{sha1(text)}")

        atomics.append(
            AtomicChunk(
                atom_id=atom_id,
                repo_id=repo_id,
                file_path=file_path,
                language=language,
                kind=kind,
                name=name,
                start_line=start_line,
                end_line=end_line,
                start_byte=start_byte,
                end_byte=end_byte,
                text=text,
                text_hash=sha1(text),
                extra={},
            )
        )

    atomics.sort(key=lambda a: (a.start_byte, a.end_byte))
    return atomics


# ----------------------------
# Packing utilities
# ----------------------------

def format_atomic_with_header(a: AtomicChunk) -> str:
    name_part = f" name={a.name}" if a.name else ""
    parent = ""
    if a.extra.get("parent_atom_id") is not None:
        parent = f" parent={a.extra.get('parent_atom_id')} sub={a.extra.get('subspan_index')}"
    return (
        f"# [atom] kind={a.kind}{name_part}{parent} file={a.file_path} "
        f"lines={a.start_line}-{a.end_line} id={a.atom_id}\n"
        f"{a.text}\n"
    )


def split_atomic_by_tokens(
        a: AtomicChunk,
        max_atom_tokens: int,
        token_model: str,
) -> List[AtomicChunk]:
    """Split an atomic chunk into sub-atomics if too large."""
    if count_tokens(format_atomic_with_header(a), model=token_model) <= max_atom_tokens:
        return [a]

    lines = a.text.splitlines(True)
    if not lines:
        return [a]

    out: List[AtomicChunk] = []
    start = 0
    sub_index = 0

    while start < len(lines):
        cur_lines: List[str] = []
        i = start

        while i < len(lines):
            candidate_text = "".join(cur_lines + [lines[i]]).strip()
            candidate = AtomicChunk(
                atom_id="tmp",
                repo_id=a.repo_id,
                file_path=a.file_path,
                language=a.language,
                kind=a.kind,
                name=a.name,
                start_line=a.start_line,
                end_line=a.end_line,
                start_byte=a.start_byte,
                end_byte=a.end_byte,
                text=candidate_text,
                text_hash="tmp",
                extra={**a.extra, "parent_atom_id": a.atom_id, "subspan_index": sub_index},
            )
            t = count_tokens(format_atomic_with_header(candidate), model=token_model)
            if cur_lines and t > max_atom_tokens:
                break
            cur_lines.append(lines[i])
            i += 1

        sub_text = "".join(cur_lines).strip()
        if not sub_text:
            sub_text = lines[start].strip()
            i = start + 1

        prior_line_count = "".join(lines[:start]).count("\n")
        sub_line_count = "".join(cur_lines).count("\n") if cur_lines else 0
        sub_start_line = a.start_line + prior_line_count
        sub_end_line = sub_start_line + max(0, sub_line_count)

        sub_id = sha1(f"{a.atom_id}:sub:{sub_index}:{sha1(sub_text)}")

        sub_atom = AtomicChunk(
            atom_id=sub_id,
            repo_id=a.repo_id,
            file_path=a.file_path,
            language=a.language,
            kind=a.kind,
            name=a.name,
            start_line=sub_start_line,
            end_line=sub_end_line,
            start_byte=a.start_byte,
            end_byte=a.end_byte,
            text=sub_text,
            text_hash=sha1(sub_text),
            extra={**a.extra, "parent_atom_id": a.atom_id, "subspan_index": sub_index},
        )

        # Hard fallback: truncate until it fits
        if count_tokens(format_atomic_with_header(sub_atom), model=token_model) > max_atom_tokens:
            shrink_lines = sub_text.splitlines(True)
            while len(shrink_lines) > 1 and count_tokens(
                    format_atomic_with_header(sub_atom), model=token_model
            ) > max_atom_tokens:
                shrink_lines = shrink_lines[:-1]
                shrunk = "".join(shrink_lines).strip()
                sub_atom.text = shrunk
                sub_atom.text_hash = sha1(shrunk)

        out.append(sub_atom)
        start = i
        sub_index += 1

    return out if out else [a]


def _atom_tokens(a: AtomicChunk, token_model: str) -> int:
    return count_tokens(format_atomic_with_header(a), model=token_model)


def rebalance_composite_boundaries(
        atomics: List[AtomicChunk],
        boundaries: List[Tuple[int, int]],
        target_tokens: int,
        tolerance: int,
        token_model: str,
        max_iterations: int = 10,
) -> List[Tuple[int, int]]:
    """Rebalance chunk boundaries to achieve better token distribution."""
    min_tokens = target_tokens - tolerance
    max_tokens = target_tokens + tolerance

    tok = [_atom_tokens(a, token_model) for a in atomics]

    def chunk_sum(s: int, e: int) -> int:
        return sum(tok[s:e])

    def distance_from_target(t: int) -> int:
        if t < min_tokens:
            return min_tokens - t
        elif t > max_tokens:
            return t - max_tokens
        else:
            return abs(t - target_tokens)

    changed = True
    for iteration in range(max_iterations):
        if not changed:
            break
        changed = False

        for k in range(len(boundaries) - 1):
            s1, e1 = boundaries[k]
            s2, e2 = boundaries[k + 1]
            if e1 != s2:
                continue

            t1 = chunk_sum(s1, e1)
            t2 = chunk_sum(s2, e2)
            current_badness = distance_from_target(t1) + distance_from_target(t2)

            # Try moving atom from left to right
            if e1 > s1:
                atom_size = tok[e1 - 1]
                new_t1 = t1 - atom_size
                new_t2 = t2 + atom_size
                new_badness = distance_from_target(new_t1) + distance_from_target(new_t2)

                if new_badness < current_badness and new_t1 >= 0:
                    e1 -= 1
                    s2 -= 1
                    boundaries[k] = (s1, e1)
                    boundaries[k + 1] = (s2, e2)
                    changed = True
                    continue

            # Try moving atom from right to left
            if s2 < e2:
                atom_size = tok[s2]
                new_t1 = t1 + atom_size
                new_t2 = t2 - atom_size
                new_badness = distance_from_target(new_t1) + distance_from_target(new_t2)

                if new_badness < current_badness and new_t2 >= 0:
                    e1 += 1
                    s2 += 1
                    boundaries[k] = (s1, e1)
                    boundaries[k + 1] = (s2, e2)
                    changed = True

    return boundaries


def pack_file_atomics_into_composites(
        repo_id: str,
        file_path: str,
        language: str,
        atomics: List[AtomicChunk],
        target_tokens: int,
        tolerance: int,
        overlap_tokens: int,
        token_model: str,
        min_chunk_atoms: int = 2,
) -> List[CompositeChunk]:
    """Pack atomics into composite chunks with improved balancing."""
    max_tokens = target_tokens + tolerance

    # Expand/split oversized atomics
    expanded: List[AtomicChunk] = []
    for a in atomics:
        expanded.extend(split_atomic_by_tokens(a, max_atom_tokens=max_tokens, token_model=token_model))
    atomics = expanded

    if not atomics:
        return []

    tok = [count_tokens(format_atomic_with_header(a), model=token_model) for a in atomics]

    # Phase 1: Build initial spans targeting soft target
    soft_target = target_tokens - (tolerance // 2)
    boundaries: List[Tuple[int, int]] = []
    i = 0
    n = len(atomics)

    while i < n:
        s = i
        t = 0
        atom_count = 0

        while i < n:
            cand = tok[i]

            if i > s and t >= soft_target and atom_count >= min_chunk_atoms:
                if abs(t + cand - target_tokens) > abs(t - target_tokens):
                    break

            if t + cand > max_tokens:
                break

            t += cand
            atom_count += 1
            i += 1

        # Ensure minimum atoms unless we're at the end
        if atom_count < min_chunk_atoms and i < n:
            while i < n and atom_count < min_chunk_atoms:
                if t + tok[i] > max_tokens * 1.2:
                    break
                t += tok[i]
                atom_count += 1
                i += 1

        # Ensure we made progress
        if i == s:
            i = s + 1

        boundaries.append((s, i))

    # Phase 2: Enhanced rebalancing
    boundaries = rebalance_composite_boundaries(
        atomics, boundaries, target_tokens, tolerance, token_model,
        max_iterations=10
    )

    def build_chunk(s: int, e: int) -> CompositeChunk:
        parts: List[str] = []
        prov: List[Dict[str, Any]] = []
        atom_ids: List[str] = []
        total = 0

        for a in atomics[s:e]:
            part = format_atomic_with_header(a)
            parts.append(part)
            total += count_tokens(part, model=token_model)
            atom_ids.append(a.atom_id)
            prov.append({
                "atom_id": a.atom_id,
                "kind": a.kind,
                "name": a.name,
                "start_line": a.start_line,
                "end_line": a.end_line,
                "text_hash": a.text_hash,
                "parent_atom_id": a.extra.get("parent_atom_id"),
                "subspan_index": a.extra.get("subspan_index"),
            })

        text = "".join(parts).strip() + "\n"
        start_line = atomics[s].start_line
        end_line = atomics[e - 1].end_line
        chunk_id = sha1(f"{repo_id}:{file_path}:{start_line}:{end_line}:{sha1(text)}")

        return CompositeChunk(
            chunk_id=chunk_id,
            repo_id=repo_id,
            file_path=file_path,
            language=language,
            start_line=start_line,
            end_line=end_line,
            token_count=total,
            atom_ids=atom_ids,
            atom_provenance=prov,
            text=text,
        )

    # Build chunks with overlap
    composites: List[CompositeChunk] = []
    prev_end = 0

    for (s, e) in boundaries:
        if overlap_tokens > 0 and composites:
            back = 0
            j = s - 1
            while j >= prev_end and back < overlap_tokens:
                back += tok[j]
                j -= 1
            s = max(j + 1, prev_end)

        composites.append(build_chunk(s, e))
        prev_end = e

    return composites


# ----------------------------
# Statistics
# ----------------------------

def print_chunk_statistics(
        composites: List[CompositeChunk],
        target: int,
        tolerance: int
) -> None:
    """Print diagnostic statistics about chunk token distribution."""
    if not composites:
        print("\nNo composite chunks generated.")
        return

    sizes = [c.token_count for c in composites]
    min_size, max_size = min(sizes), max(sizes)
    avg_size = sum(sizes) / len(sizes)

    in_range = sum(1 for s in sizes if target - tolerance <= s <= target + tolerance)
    pct_in_range = 100 * in_range / len(sizes)

    variance = sum((s - avg_size) ** 2 for s in sizes) / len(sizes)
    std_dev = variance ** 0.5

    sorted_sizes = sorted(sizes)
    q1 = sorted_sizes[len(sorted_sizes) // 4]
    q2 = sorted_sizes[len(sorted_sizes) // 2]
    q3 = sorted_sizes[3 * len(sorted_sizes) // 4]

    print("\n" + "=" * 60)
    print("CHUNK TOKEN DISTRIBUTION STATISTICS")
    print("=" * 60)
    print(f"Total chunks:        {len(composites)}")
    print(f"Target range:        {target - tolerance} - {target + tolerance} tokens (target: {target})")
    print(f"\nSize distribution:")
    print(f"  Minimum:           {min_size} tokens")
    print(f"  Q1 (25%):          {q1} tokens")
    print(f"  Median (50%):      {q2} tokens")
    print(f"  Q3 (75%):          {q3} tokens")
    print(f"  Maximum:           {max_size} tokens")
    print(f"  Mean:              {avg_size:.1f} tokens")
    print(f"  Std deviation:     {std_dev:.1f} tokens")
    print(f"\nTarget compliance:")
    print(f"  In target range:   {in_range}/{len(sizes)} ({pct_in_range:.1f}%)")
    print(
        f"  Below target:      {sum(1 for s in sizes if s < target - tolerance)} ({100 * sum(1 for s in sizes if s < target - tolerance) / len(sizes):.1f}%)")
    print(
        f"  Above target:      {sum(1 for s in sizes if s > target + tolerance)} ({100 * sum(1 for s in sizes if s > target + tolerance) / len(sizes):.1f}%)")
    print("=" * 60 + "\n")


# ==========================
# MAIN LOGIC INTEGRATION
# ==========================

def chunk_repository(
        repo_path: Path,
        repo_id: str,
        target_tokens: int,
        tolerance: int,
        overlap_tokens: int,
        exclude_dirs: Optional[set[str]] = None,
        token_model: str = "text-embedding-3-large",
        min_chunk_atoms: int = 2,
        show_statistics: bool = True,
) -> Tuple[List[Dict], List[Dict]]:
    """
    Main chunking logic that processes a repository and returns atomic and composite chunks.

    Returns:
      atomic_chunks:    list[dict]
      composite_chunks: list[dict]
    """
    exclude_dirs = exclude_dirs or DEFAULT_EXCLUDE_DIRS

    all_atomics: List[AtomicChunk] = []
    all_composites: List[CompositeChunk] = []

    for path in iter_repo_files(str(repo_path), exclude_dirs):
        lang = get_language_for_file(path)
        if not lang:
            continue

        source = read_text_file(path)
        if source is None:
            continue

        rel_path = os.path.relpath(path, repo_path)

        try:
            atomics = extract_atomic_chunks_for_file(repo_id, rel_path, lang, source)
        except Exception as e:
            print(f"[WARN] Failed parsing {rel_path} ({lang}): {e}")
            continue

        all_atomics.extend(atomics)

        composites = pack_file_atomics_into_composites(
            repo_id=repo_id,
            file_path=rel_path,
            language=lang,
            atomics=atomics,
            target_tokens=target_tokens,
            tolerance=tolerance,
            overlap_tokens=overlap_tokens,
            token_model=token_model,
            min_chunk_atoms=min_chunk_atoms,
        )
        all_composites.extend(composites)

    if show_statistics:
        print_chunk_statistics(all_composites, target_tokens, tolerance)

    # Convert dataclasses to dicts
    atomic_dicts = [asdict(a) for a in all_atomics]
    composite_dicts = [asdict(c) for c in all_composites]

    return atomic_dicts, composite_dicts


def write_jsonl(path: Path, rows: List[Dict]) -> None:
    """Write list of dicts to JSONL file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for obj in rows:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")


# ==========================
# CLI (GLUE)
# ==========================

def main():
    parser = argparse.ArgumentParser(
        description="Tree-sitter based code chunker with improved token balance"
    )
    parser.add_argument("repo_path", help="Path to repository root")
    parser.add_argument("--repo-id", required=True, help="Stable repo ID (name or URL)")
    parser.add_argument("--target-tokens", type=int, default=300, help="Target composite chunk size in tokens")
    parser.add_argument("--tolerance", type=int, default=50, help="Allowed +/- token range around target")
    parser.add_argument("--overlap-tokens", type=int, default=50, help="Overlap between chunks in tokens")
    parser.add_argument("--output-dir", required=True, help="Output directory for JSONL files")
    parser.add_argument("--token-model", default="text-embedding-3-large", help="Tokenization model")
    parser.add_argument("--min-chunk-atoms", type=int, default=2, help="Minimum atoms per chunk")
    parser.add_argument("--no-stats", action="store_true", help="Disable statistics output")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    atomic_path = out_dir / "atomic_chunks.jsonl"
    composite_path = out_dir / "composite_chunks.jsonl"

    atomic, composite = chunk_repository(
        repo_path=Path(args.repo_path),
        repo_id=args.repo_id,
        target_tokens=args.target_tokens,
        tolerance=args.tolerance,
        overlap_tokens=args.overlap_tokens,
        token_model=args.token_model,
        min_chunk_atoms=args.min_chunk_atoms,
        show_statistics=not args.no_stats,
    )

    write_jsonl(atomic_path, atomic)
    write_jsonl(composite_path, composite)

    print("Processing complete.")
    print(f"Atomic chunks:    {len(atomic)} -> {atomic_path}")
    print(f"Composite chunks: {len(composite)} -> {composite_path}")


if __name__ == "__main__":
    main()

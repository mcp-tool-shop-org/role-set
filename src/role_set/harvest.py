"""Real sources: excerpts from permissively licensed repos at pinned commits, fetched by code.

The writer never invents a citation. `harvest` reads an allow-list of repos, each
pinned to a commit, checks the LICENSE's first line, refuses anything on the
exclusion list, cuts candidate excerpts (changelog entries with their version
heading, README paragraphs and tables, short functions) and records
`repo@commit:path#lines` for each. The pool is a local file the runner draws
from; the clone paths never enter it.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from dataclasses import dataclass, field
from fnmatch import fnmatchcase
from pathlib import Path

ALLOWED_LICENCES = ("MIT License", "Apache License", "BSD")
# The handoff's exclusion list (§4 rule 13): never a source for training material.
EXCLUDED_REPOS = {
    "portlight", "ai-eyes-mcp", "backpropagate", "ai-rpg-engine", "vocal-synth-engine", "prompt-craft", "offrig",
    "aspire-si", "stillpoint", "research-os", "runforge", "loadout-os",
    "role-os", "rnd",
}
PRIVATE_LINE = re.compile(r"[\w.+-]+@(?:[\w-]+\.)+[A-Za-z]{2,}|[A-Za-z]:\\|/Users/|/home/|\\\\Users\\\\")
CODE_SUFFIXES = (".py", ".ts", ".js", ".rs", ".mjs")
RECORD_SUFFIXES = (".toml", ".json", ".yaml", ".yml", ".csv")
LOCKFILES = frozenset({"uv.lock", "package-lock.json", "cargo.lock", "pnpm-lock.yaml", "yarn.lock"})
RECORD_SKIP_PARTS = ("node_modules", "test", "mock", "fixture")
RECORD_SKIP_DIRS = frozenset({".github", "atlas", ".vscode", ".devcontainer", "node_modules"})
RECORD_SKIP_BASENAMES = (
    "tsconfig*.json",
    "biome.json",
    "renovate.json",
    ".eslintrc*",
    "vitest.config*",
    "jest.config*",
)
RECORD_TIER1_WORDS = ("registry", "catalog", "data", "manifest")
RECORD_TIER2_FILES = frozenset({"pyproject.toml", "cargo.toml", "package.json"})
RECORD_KV_LINE = re.compile(
    r'^\s*(?:'
    r'"[^"]+"\s*:\s*\S'
    r'|[A-Za-z0-9_."-]+\s*=\s*\S'
    r'|(?:-\s+)?[A-Za-z0-9_."/+-]+\s*:\s*\S'
    r')'
)
RECORD_CSV_LINE = re.compile(r'^\s*[^#"{}\[\]:=\s][^:={}\[\]]*,[^:={}\[\]]+$')


class HarvestError(RuntimeError):
    """A repo can't be used as a source. Nothing from it enters the pool."""


@dataclass
class Excerpt:
    text: str
    content_kind: str
    source: dict

    def as_dict(self) -> dict:
        return {"text": self.text, "content_kind": self.content_kind, "source": self.source}


@dataclass
class HarvestReport:
    repos: int = 0
    excerpts: int = 0
    by_kind: dict = field(default_factory=dict)
    refused: list = field(default_factory=list)
    dropped_private: int = 0

    def as_dict(self) -> dict:
        return {"repos": self.repos, "excerpts": self.excerpts, "by_kind": dict(sorted(self.by_kind.items())), "refused": self.refused, "dropped_private": self.dropped_private}


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        raise HarvestError(f"git {args[0]} failed in {repo.name}: {proc.stderr.strip()[:160]}")
    return proc.stdout


def _read_exact(stream, n: int) -> bytes:
    chunks: list[bytes] = []
    remaining = n
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            break
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


class _GitBatchReader:
    """Read git blobs at a pinned commit through one persistent `git cat-file --batch` process."""

    def __init__(self, repo: Path, commit: str) -> None:
        self._repo = repo
        self._commit = commit
        self._proc: subprocess.Popen[bytes] | None = None

    def __enter__(self) -> _GitBatchReader:
        self._proc = subprocess.Popen(
            ["git", "-C", str(self._repo), "cat-file", "--batch"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        return self

    def __exit__(self, *_exc: object) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            if proc.stdin is not None:
                proc.stdin.close()
        finally:
            if proc.stdout is not None:
                proc.stdout.close()
            if proc.stderr is not None:
                proc.stderr.close()
            proc.wait()

    def show(self, path: str) -> str:
        proc = self._proc
        if proc is None or proc.stdin is None or proc.stdout is None:
            return _git(self._repo, "show", f"{self._commit}:{path}")
        proc.stdin.write(f"{self._commit}:{path}\n".encode("utf-8"))
        proc.stdin.flush()
        header = proc.stdout.readline()
        if not header:
            err = proc.stderr.read().decode("utf-8", errors="replace").strip()[:160] if proc.stderr else ""
            raise HarvestError(f"git cat-file failed in {self._repo.name}: {err}")
        header_text = header.decode("utf-8", errors="replace").strip()
        parts = header_text.split()
        if len(parts) < 3 or parts[1] != "blob":
            raise HarvestError(f"git show failed in {self._repo.name}: {header_text}")
        size = int(parts[2])
        data = _read_exact(proc.stdout, size)
        _read_exact(proc.stdout, 1)  # trailing LF emitted by git cat-file --batch
        return data.decode("utf-8", errors="replace")


def licence_line(repo: Path, commit: str, *, reader: _GitBatchReader | None = None) -> str:
    try:
        text = reader.show("LICENSE") if reader is not None else _git(repo, "show", f"{commit}:LICENSE")
    except HarvestError:
        raise HarvestError(f"{repo.name}: no LICENSE file at {commit[:12]}") from None
    first = next((line.strip() for line in text.splitlines() if line.strip()), "")
    if not any(first.startswith(a) or a in first for a in ALLOWED_LICENCES):
        raise HarvestError(f"{repo.name}: licence line {first!r} is not on the allowed list")
    return first


def _lines_ref(start: int, end: int) -> str:
    return f"L{start}" if start == end else f"L{start}-L{end}"


def changelog_excerpts(text: str, *, max_lines: int = 12) -> list[tuple[str, int, int]]:
    """Each version section: its heading plus up to max_lines following lines, stopping at the next version heading."""

    lines = text.splitlines()
    heads = [i for i, line in enumerate(lines) if re.match(r"^## +\[?v?\d+\.\d+", line)]
    out = []
    for k, i in enumerate(heads):
        stop = heads[k + 1] if k + 1 < len(heads) else len(lines)
        block = lines[i:min(stop, i + max_lines)]
        while block and not block[-1].strip():
            block.pop()
        if len(block) >= 3:
            out.append(("\n".join(block) + "\n", i + 1, i + len(block)))
    return out


def readme_excerpts(text: str) -> list[tuple[str, str, int, int]]:
    """Tables (consecutive | lines, 3 or more) and prose paragraphs of 2 to 6 lines."""

    lines = text.splitlines()
    out = []
    i = 0
    while i < len(lines):
        if lines[i].lstrip().startswith("|"):
            j = i
            while j < len(lines) and lines[j].lstrip().startswith("|"):
                j += 1
            if j - i >= 3:
                out.append(("label", "\n".join(lines[i:j]) + "\n", i + 1, j))
            i = j
            continue
        if lines[i].strip() and not lines[i].startswith(("#", "```", "<", "-", "*", "|", "[", "!")):
            j = i
            while j < len(lines) and lines[j].strip() and not lines[j].startswith(("#", "```", "|")):
                j += 1
            if 2 <= j - i <= 6:
                out.append(("design_note", "\n".join(lines[i:j]) + "\n", i + 1, j))
            i = j
            continue
        i += 1
    return out


def code_excerpts(text: str) -> list[tuple[str, int, int]]:
    """Top-level functions of 4 to 12 lines, in Python, TypeScript, JavaScript or Rust."""

    lines = text.splitlines()
    out = []
    starts = [i for i, line in enumerate(lines) if re.match(r"^(def |export function |function |pub fn |fn |export const \w+ = \()", line)]
    for i in starts:
        j = i + 1
        while j < len(lines) and (lines[j].startswith((" ", "\t", "}")) or not lines[j].strip()):
            j += 1
            if lines[j - 1].startswith("}"):
                break
        block = lines[i:j]
        while block and not block[-1].strip():
            block.pop()
        if 4 <= len(block) <= 12:
            out.append(("\n".join(block) + "\n", i + 1, i + len(block)))
    return out


def _is_record_line(line: str, *, is_csv: bool = False) -> bool:
    s = line.strip()
    if not s or s.startswith("#"):
        return False
    if is_csv and "," in s and not s.startswith(("{", "}", "[", "]")):
        return True
    return bool(RECORD_KV_LINE.match(line) or RECORD_CSV_LINE.match(line))


def _is_docs_md(low: str) -> bool:
    return low.startswith("docs/") and low.endswith(".md")


def _skip_record_path(path: str) -> bool:
    norm = path.replace("\\", "/")
    low = norm.lower()
    parts = [p for p in low.split("/") if p]
    base = parts[-1] if parts else ""
    if base in LOCKFILES:
        return True
    if any(fnmatchcase(base, pat) for pat in RECORD_SKIP_BASENAMES):
        return True
    if any(seg in RECORD_SKIP_DIRS for seg in parts):
        return True
    if low and not (low.endswith(RECORD_SUFFIXES) or _is_docs_md(low)):
        return True
    return any(part in low for part in RECORD_SKIP_PARTS)


def _record_tier(path: str) -> int:
    low = path.replace("\\", "/").lower()
    base = low.rsplit("/", 1)[-1]
    if low.endswith(".csv") or _is_docs_md(low):
        return 1
    if base in RECORD_TIER2_FILES:
        return 2
    if low.endswith((".json", ".yaml", ".yml")) and any(w in low for w in RECORD_TIER1_WORDS):
        return 1
    return 3


def record_excerpts(
    text: str, path: str = "", *, max_lines: int = 12, max_per_file: int = 2
) -> list[tuple[str, int, int]]:
    """Contiguous blocks of 4 to 12 lines from tracked .toml, .json, .yaml/.yml and .csv files with at least 3
    key-value or table lines, or Markdown tables (4 to 12 `|`-lines) in docs/**/*.md, at most 2 excerpts per file.
    A PRIVATE_LINE ends the current run like a blank line, never splicing out the middle of a block."""

    if _skip_record_path(path):
        return []
    low = path.replace("\\", "/").lower()
    is_md = low.endswith(".md")
    is_csv = low.endswith(".csv")
    out: list[tuple[str, int, int]] = []
    run: list[tuple[int, str]] = []

    def flush(r: list[tuple[int, str]]) -> None:
        for k in range(0, len(r), max_lines):
            block = r[k : k + max_lines]
            if 4 <= len(block) <= max_lines and (
                is_md or sum(1 for _, ln in block if _is_record_line(ln, is_csv=is_csv)) >= 3
            ):
                out.append(("\n".join(ln for _, ln in block) + "\n", block[0][0], block[-1][0]))

    for i, line in enumerate(text.splitlines(), 1):
        ok = (line.lstrip().startswith("|") if is_md else bool(line.strip())) and not PRIVATE_LINE.search(line)
        if ok:
            run.append((i, line))
        elif run:
            flush(run)
            run = []
    if run:
        flush(run)
    return out[:max_per_file]


def harvest_repo(repo: Path, commit: str, *, name: str | None = None, max_per_kind: int = 12) -> tuple[list[Excerpt], int]:
    name = name or repo.name
    if name.strip().lower() in EXCLUDED_REPOS or repo.name.strip().lower() in EXCLUDED_REPOS:
        raise HarvestError(f"{name} is on the exclusion list and never enters the pool")
    if not re.fullmatch(r"[0-9a-f]{7,40}", commit):
        raise HarvestError(f"{name}: pin a commit sha, not a branch")
    excerpts: list[Excerpt] = []
    dropped = 0
    counts: dict[str, int] = {}
    seen_texts: set[str] = set()

    with _GitBatchReader(repo, commit) as reader:
        licence = licence_line(repo, commit, reader=reader)
        files = _git(repo, "ls-tree", "-r", "--name-only", commit).splitlines()

        def add(kind: str, text: str, path: str, start: int, end: int) -> None:
            nonlocal dropped
            if counts.get(kind, 0) >= max_per_kind:
                return
            if PRIVATE_LINE.search(text):
                dropped += 1
                return
            if "MIT License" in text:
                dropped += 1
                return
            if text in seen_texts:
                return
            seen_texts.add(text)
            counts[kind] = counts.get(kind, 0) + 1
            excerpts.append(Excerpt(text, kind, {"repo": name, "commit": commit, "path": path, "lines": _lines_ref(start, end), "licence": licence}))

        for path in files:
            base = path.rsplit("/", 1)[-1].lower()
            if base == "changelog.md":
                for text, s, e in changelog_excerpts(reader.show(path)):
                    add("changelog", text, path, s, e)
            elif base == "readme.md" and "/" not in path:
                for kind, text, s, e in readme_excerpts(reader.show(path)):
                    add(kind, text, path, s, e)
            elif path.endswith(CODE_SUFFIXES) and ("/src/" in path or path.startswith("src/")) and "test" not in path.lower():
                if counts.get("code", 0) >= max_per_kind:
                    continue
                for text, s, e in code_excerpts(reader.show(path)):
                    add("code", text, path, s, e)

        record_paths = sorted(
            (p for p in files if not _skip_record_path(p)),
            key=lambda p: (_record_tier(p), hashlib.sha256(f"{name}:{p}".encode()).hexdigest()),
        )
        for path in record_paths:
            if counts.get("record", 0) >= max_per_kind:
                break
            for text, s, e in record_excerpts(reader.show(path), path)[:2]:
                add("record", text, path, s, e)
    return excerpts, dropped


def _resolve_clone_path(clones_root: Path, name: str) -> Path:
    """Resolve clones_root / name and refuse any traversal, separator, or symlink escape."""

    if not isinstance(name, str) or not name.strip() or name in (".", "..") or "/" in name or "\\" in name:
        raise HarvestError(f"{name!r}: clone name must be a single directory name under clones root")
    root = clones_root.resolve()
    candidate = clones_root / name
    resolved = candidate.resolve()
    if resolved == root or not resolved.is_relative_to(root):
        raise HarvestError(f"{name!r}: clone path escapes clones root")
    return resolved


def harvest(allow_list: list[dict], clones_root: Path, out: Path) -> HarvestReport:
    """allow_list entries: {"name", "commit"}; the clone is clones_root/name. Writes out as JSONL."""

    report = HarvestReport()
    pool: list[Excerpt] = []
    seen_texts: set[str] = set()
    for entry in allow_list:
        name, commit = entry["name"], entry["commit"]
        try:
            clone_path = _resolve_clone_path(clones_root, name)
            got, dropped = harvest_repo(clone_path, commit, name=name)
        except HarvestError as e:
            report.refused.append(str(e))
            continue
        report.repos += 1
        report.dropped_private += dropped
        for x in got:
            if x.text not in seen_texts:
                seen_texts.add(x.text)
                pool.append(x)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="\n") as f:
        for x in pool:
            f.write(json.dumps(x.as_dict(), ensure_ascii=False) + "\n")
            report.by_kind[x.content_kind] = report.by_kind.get(x.content_kind, 0) + 1
    sha = hashlib.sha256(out.read_bytes()).hexdigest()
    out.with_name(out.name + ".sha256").write_text(f"{sha}  {out.name}\n", encoding="utf-8", newline="\n")
    report.excerpts = len(pool)
    return report


def load_pool(path: Path) -> dict[str, list]:
    """The pool grouped by content kind, as the runner takes it. Verifies the companion .sha256 seal."""

    from role_set.assemble import Material

    seal = path.with_name(path.name + ".sha256")
    if not seal.is_file():
        raise HarvestError(f"REFUSED: missing seal {seal.name} for pool {path.name}")
    try:
        raw = path.read_bytes()
        want = seal.read_text(encoding="utf-8").split()[0].strip().lower()
    except (OSError, IndexError) as e:
        raise HarvestError(f"REFUSED: cannot read pool {path.name} and its seal {seal.name} ({type(e).__name__})") from e
    if not re.fullmatch(r"[0-9a-f]{64}", want):
        raise HarvestError(f"REFUSED: invalid seal {seal.name} for pool {path.name}")
    got = hashlib.sha256(raw).hexdigest()
    if got != want:
        raise HarvestError(f"REFUSED: {path.name} ({got[:12]}) doesn't match its seal ({want[:12]})")

    groups: dict[str, list] = {}
    for line in raw.decode("utf-8").splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        groups.setdefault(d["content_kind"], []).append(Material(d["text"], d["source"]))
    return groups

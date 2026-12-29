"""The role pack: the text the humans wrote, fetched from aspire-si at a pinned commit.

role-set adds nothing to the pack. `sync` reads each source file at one commit with
`git show`, splits the trait lessons into one file per trait, and writes a manifest
with a sha256 per file and one hash for the whole pack, which every item records.
The pre-interview is never read: a source path that names it is refused.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

RUNS = "docs/runs"
FORBIDDEN = ("pre-interview", "sealed", "taskset")

# What the verifier pack is made of, and where each part comes from.
VERIFIER_SOURCES = {
    "lesson1": f"{RUNS}/2026-10-10-stage1-lesson-1-the-verifier-role-draft.md",
    "lesson2": f"{RUNS}/2026-10-10-stage1-lesson-2-how-a-verifier-thinks-draft.md",
    "lesson3": f"{RUNS}/2026-10-10-stage1-lesson-3-what-is-expected-of-a-verifier-draft.md",
    "traits": f"{RUNS}/2026-10-10-stage1-verifier-trait-lessons-draft.md",
    "qualities": f"{RUNS}/2026-10-10-stage1-verifier-qualities-lessons-draft.md",
    "spec": f"{RUNS}/2026-10-10-stage1-training-data-kimi-handoff.md",
    "handoff": f"{RUNS}/2026-10-10-stage1-training-data-grok-handoff.md",
    "schema": f"{RUNS}/stage1-training-data-schema.md",
}

TRAIT_HEADING = re.compile(r"^#{2,3} (\d{1,2})\. As a verifier, you (.+)$", re.M)
SECTION = re.compile(r"^## ", re.M)
SHA256_RE = re.compile(r"[0-9a-f]{64}")


class PackError(RuntimeError):
    """The pack could not be built as asked. Nothing partial is written."""


@dataclass(frozen=True)
class PackManifest:
    role: str
    commit: str
    files: dict[str, str]
    pack_sha256: str

    def as_dict(self) -> dict:
        return {"role": self.role, "commit": self.commit, "files": dict(sorted(self.files.items())), "pack_sha256": self.pack_sha256}


def git_show(repo: Path, commit: str, path: str) -> str:
    """One file at one commit. The repo path never enters the pack."""

    for marker in FORBIDDEN:
        if marker in path.lower():
            raise PackError(f"REFUSED: {path} is a held-out file and never enters the pack")
    proc = subprocess.run(
        ["git", "-C", str(repo), "show", f"{commit}:{path}"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0:
        raise PackError(f"REFUSED: cannot read {path} at {commit[:12]}: {proc.stderr.strip()[:200]}")
    return proc.stdout


def section(text: str, start: str, end: str | None = None) -> str:
    """The text from the heading that starts with `start` up to the next heading that starts with `end`."""

    i = text.find(start)
    if i < 0:
        raise PackError(f"REFUSED: section {start!r} not found")
    j = text.find(end, i + len(start)) if end else -1
    return text[i:] if j < 0 else text[i:j]


def split_traits(text: str) -> dict[str, str]:
    """T01..T18, one lesson each, split on their headings. Eighteen are required."""

    heads = list(TRAIT_HEADING.finditer(text))
    out: dict[str, str] = {}
    for k, m in enumerate(heads):
        n = int(m.group(1))
        stop = heads[k + 1].start() if k + 1 < len(heads) else len(text)
        body = text[m.start():stop].rstrip() + "\n"
        out[f"T{n:02d}"] = body
    if sorted(out) != [f"T{i:02d}" for i in range(1, 19)]:
        raise PackError(f"REFUSED: expected traits T01..T18, found {sorted(out)}")
    return out


def amendments(handoff: str) -> dict[str, str]:
    heads = [m.start() for m in re.finditer(r"^## Amendment (\d+)", handoff, re.M)]
    if not heads:
        raise PackError("REFUSED: no amendments found in the handoff")
    out = {}
    for k, start in enumerate(heads):
        stop = heads[k + 1] if k + 1 < len(heads) else len(handoff)
        num = re.match(r"^## Amendment (\d+)", handoff[start:], re.M).group(1)  # type: ignore[union-attr]
        out[f"amendments/{num}.md"] = handoff[start:stop].rstrip() + "\n"
    return out


def build_files(sources: dict[str, str]) -> dict[str, str]:
    """From the raw source texts to the pack's files."""

    files: dict[str, str] = {}
    files["role.md"] = "\n\n".join(sources[k].rstrip() for k in ("lesson1", "lesson2", "lesson3")) + "\n"
    for trait, body in split_traits(sources["traits"]).items():
        files[f"traits/{trait}.md"] = body
    files["patterns.md"] = section(sources["qualities"], "## Thinking patterns", "## ")
    spec = sources["spec"]
    files["kinds.md"] = section(spec, "## 2. What to deliver", "## 3.")
    files["rules.md"] = section(spec, "## 3. Rules", "## 4.") + "\n" + section(sources["handoff"], "## 4. The rules", "## 5.")
    files["exclusions.md"] = section(spec, "7. **Stay clear of the test sets.**", "8. **")
    files.update(amendments(sources["handoff"]))
    files["schema.md"] = sources["schema"]
    for name, text in files.items():
        if "pre-interview" in name.lower():  # pragma: no cover - defensive; names are fixed above
            raise PackError("REFUSED: the pre-interview never enters the pack")
        if not text.strip():
            raise PackError(f"REFUSED: {name} came out empty")
    return files


def pack_hash(files: dict[str, str]) -> tuple[dict[str, str], str]:
    shas = {name: hashlib.sha256(text.encode("utf-8")).hexdigest() for name, text in files.items()}
    whole = hashlib.sha256()
    for name in sorted(shas):
        whole.update(f"{name}\n{shas[name]}\n".encode("utf-8"))
    return shas, whole.hexdigest()


def sync(repo: Path, commit: str, out: Path, *, role: str = "verifier") -> PackManifest:
    """Fetch, split, write, and record. Writes nothing until every file is built."""

    if role != "verifier":
        raise PackError(f"REFUSED: no sources known for role {role!r}")
    if not re.fullmatch(r"[0-9a-f]{7,40}", commit):
        raise PackError("REFUSED: pin the pack to a commit sha, not a branch")
    raw = {key: git_show(repo, commit, path) for key, path in VERIFIER_SOURCES.items()}
    files = build_files(raw)
    shas, whole = pack_hash(files)
    out.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        target = out / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8", newline="\n")
    manifest = PackManifest(role=role, commit=commit, files=shas, pack_sha256=whole)
    (out / "pack.json").write_text(json.dumps(manifest.as_dict(), indent=1) + "\n", encoding="utf-8", newline="\n")
    return manifest


def load_manifest(pack_dir: Path) -> PackManifest:
    try:
        d = json.loads((pack_dir / "pack.json").read_text(encoding="utf-8"))
    except OSError as e:
        raise PackError(f"REFUSED: no pack.json in {pack_dir.name}; run pack sync first") from e
    except (UnicodeDecodeError, ValueError) as e:
        raise PackError(f"REFUSED: malformed pack.json in {pack_dir.name} ({type(e).__name__})") from e
    if (
        not isinstance(d, dict)
        or not isinstance(d.get("role"), str)
        or not isinstance(d.get("commit"), str)
        or not isinstance(d.get("pack_sha256"), str)
        or not isinstance(d.get("files"), dict)
        or not all(isinstance(k, str) and isinstance(v, str) for k, v in d["files"].items())
    ):
        raise PackError(f"REFUSED: malformed pack.json fields in {pack_dir.name}")
    if not SHA256_RE.fullmatch(d["pack_sha256"]) or not all(SHA256_RE.fullmatch(v) for v in d["files"].values()):
        raise PackError(f"REFUSED: malformed sha256 digest in pack.json of {pack_dir.name}")
    return PackManifest(role=d["role"], commit=d["commit"], files=d["files"], pack_sha256=d["pack_sha256"])


def verify(pack_dir: Path) -> PackManifest:
    """The files on disk must still hash to the manifest; a drifted or untracked pack is refused."""

    manifest = load_manifest(pack_dir)
    root = pack_dir.resolve()
    untracked: list[str] = []
    for p in sorted(pack_dir.rglob("*")):
        if p.is_dir() and not p.is_symlink():
            continue
        rel_posix = p.relative_to(pack_dir).as_posix()
        if rel_posix == "pack.json":
            continue
        if rel_posix not in manifest.files:
            untracked.append(rel_posix)
    if untracked:
        raise PackError(f"REFUSED: unexpected untracked files in pack: {untracked}")
    shas: dict[str, str] = {}
    for name in manifest.files:
        rel = Path(name)
        if not name or "\\" in name or rel.is_absolute() or ".." in rel.parts or rel.as_posix() != name:
            raise PackError(f"REFUSED: invalid pack file path {name!r}")
        target = (pack_dir / rel).resolve()
        if not target.is_relative_to(root):
            raise PackError(f"REFUSED: pack file path escapes pack directory: {name!r}")
        try:
            raw = target.read_bytes()
            raw.decode("utf-8")
        except (OSError, UnicodeDecodeError) as e:
            raise PackError(f"REFUSED: cannot read pack file {name!r} ({type(e).__name__})") from e
        shas[name] = hashlib.sha256(raw).hexdigest()
    whole_h = hashlib.sha256()
    for name in sorted(shas):
        whole_h.update(f"{name}\n{shas[name]}\n".encode("utf-8"))
    whole = whole_h.hexdigest()
    changed = sorted(n for n in shas if shas[n] != manifest.files.get(n))
    if changed:
        raise PackError(f"REFUSED: the pack has drifted from its manifest: {changed}")
    if whole != manifest.pack_sha256:
        raise PackError("REFUSED: the pack has drifted from its manifest: pack_sha256")
    return manifest

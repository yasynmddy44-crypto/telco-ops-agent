import re
from dataclasses import dataclass
from pathlib import Path

SECTION_HEADER_RE = re.compile(r"^##\s+\[(?P<policy_id>[A-Z0-9-]+)\]\s+(?P<title>.+)$")


@dataclass(frozen=True)
class PolicyChunk:
    chunk_id: str
    policy_id: str
    title: str
    source: str
    content: str

    @property
    def searchable_text(self) -> str:
        return f"[{self.policy_id}] {self.title}\n{self.content}"


def parse_policy_markdown(path: Path) -> list[PolicyChunk]:
    """Split a Markdown policy file into section-level chunks with policy IDs."""
    text = path.read_text(encoding="utf-8")
    chunks: list[PolicyChunk] = []

    current_id: str | None = None
    current_title: str | None = None
    buffer: list[str] = []

    def _flush() -> None:
        if current_id is None or current_title is None:
            return
        body = "\n".join(buffer).strip()
        if not body:
            return
        chunks.append(
            PolicyChunk(
                chunk_id=f"{path.stem}::{current_id}",
                policy_id=current_id,
                title=current_title,
                source=path.name,
                content=body,
            )
        )

    for raw_line in text.splitlines():
        match = SECTION_HEADER_RE.match(raw_line.strip())
        if match:
            _flush()
            current_id = match.group("policy_id").strip()
            current_title = match.group("title").strip()
            buffer = []
        elif current_id is not None:
            buffer.append(raw_line)

    _flush()
    return chunks


def load_policy_directory(policies_dir: Path) -> list[PolicyChunk]:
    """Load and chunk all Markdown policy files from a directory in sorted order."""
    if not policies_dir.exists():
        raise FileNotFoundError(f"Policies directory not found: {policies_dir}")

    all_chunks: list[PolicyChunk] = []
    for md_path in sorted(policies_dir.glob("*.md")):
        all_chunks.extend(parse_policy_markdown(md_path))
    return all_chunks

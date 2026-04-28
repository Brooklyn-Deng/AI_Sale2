from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def read_source(rel_path: str) -> str:
    path = PROJECT_ROOT / rel_path
    return path.read_text(encoding="utf-8", errors="ignore")


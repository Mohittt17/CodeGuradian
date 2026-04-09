"""
Create ZIP Archive Script
==========================
Run this to package the project into a ZIP for distribution.
Usage: python create_zip.py
"""

import zipfile
import os
from pathlib import Path

PROJECT_DIR = Path(__file__).parent
ZIP_NAME    = "llm-code-review-assistant.zip"
ZIP_PATH    = PROJECT_DIR / ZIP_NAME

# Files/dirs to exclude
EXCLUDE     = {
    "__pycache__", ".git", "*.pyc", "*.pyo",
    ".env", "venv", ".venv",
    "models/cache", "models/fine_tuned",
    "data/raw",
    "wandb", ".DS_Store", "Thumbs.db",
    "llm-code-review-assistant.zip",
}


def should_include(path: Path) -> bool:
    for part in path.parts:
        if part in EXCLUDE:
            return False
    if path.suffix in (".pyc", ".pyo"):
        return False
    return True


with zipfile.ZipFile(ZIP_PATH, "w", zipfile.ZIP_DEFLATED) as zf:
    for file_path in sorted(PROJECT_DIR.rglob("*")):
        if file_path.is_file() and should_include(file_path):
            arc_name = str(file_path.relative_to(PROJECT_DIR.parent))
            zf.write(file_path, arc_name)
            print(f"  + {arc_name}")

print(f"\n✓ ZIP created: {ZIP_PATH}")
print(f"  Size: {ZIP_PATH.stat().st_size / 1024:.1f} KB")
print(f"  Files: {len(zf.namelist())}")

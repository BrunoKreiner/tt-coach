"""
Packages `paper/main.tex`, `paper/references.bib`, and all referenced vector PDF
figures into a 1-click uploadable Overleaf archive (`Z:\\tischtennis\\.tmp\\tt_coach_overleaf.zip`).
"""

from __future__ import annotations

import re
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER_DIR = ROOT / "paper"
OUT_ZIP = ROOT / ".tmp" / "tt_coach_overleaf.zip"


def main() -> None:
    tex_path = PAPER_DIR / "main.tex"
    bib_path = PAPER_DIR / "references.bib"
    tex = tex_path.read_text(encoding="utf-8")

    # Verify every \includegraphics target exists before zipping
    fig_refs = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex)
    files_to_pack: list[tuple[Path, str]] = [
        (tex_path, "main.tex"),
        (bib_path, "references.bib"),
    ]
    for ref in fig_refs:
        p = PAPER_DIR / ref
        if not p.exists():
            raise FileNotFoundError(f"Missing figure referenced in main.tex: {p}")
        files_to_pack.append((p, ref.replace("\\", "/")))

    OUT_ZIP.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(OUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for src, arcname in files_to_pack:
            zf.write(src, arcname=arcname)

    size_kb = round(OUT_ZIP.stat().st_size / 1024.0, 1)
    print(f"Packaged {len(files_to_pack)} files ({size_kb} KB) -> {OUT_ZIP}")
    for _, arcname in files_to_pack:
        print(f"  - {arcname}")


if __name__ == "__main__":
    main()

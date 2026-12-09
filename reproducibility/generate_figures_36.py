"""Master reproducibility figure builder for 36_J57_Battery_Kinetic_Identif (V2 Stage 6).

Compiles TikZ schematics (`fig1`, `fig4`) and executes each standalone
`figures_studio/fig*/script.py` so reproduced PDFs/SVGs/PNGs stay 100% aligned.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

PAPER_DIR = Path(__file__).resolve().parents[1]
STUDIO_SHARED = PAPER_DIR.parent / "_SHARED_Q1_STUDIO_V2"
FIG_DIR = PAPER_DIR / "figures_studio"
OVERLEAF_DIR = PAPER_DIR / "overleaf_package"


def main() -> None:
    compile_tikz = STUDIO_SHARED / "compile_tikz.py"
    for stem in ("fig1", "fig4"):
        sub = FIG_DIR / stem
        subprocess.run(
            [
                sys.executable,
                str(compile_tikz),
                str(sub / f"{stem}.tikz.tex"),
                str(sub),
                stem,
                "--overleaf-pdf",
                str(OVERLEAF_DIR / f"{stem}.pdf"),
                "--dpi",
                "600",
            ],
            check=True,
        )
        for ext in ("pdf", "png", "svg"):
            if (sub / f"{stem}.{ext}").exists():
                shutil.copy2(sub / f"{stem}.{ext}", FIG_DIR / f"{stem}.{ext}")

    for stem in ("fig2", "fig3", "fig5", "fig6"):
        sub = FIG_DIR / stem
        subprocess.run([sys.executable, str(sub / "script.py")], check=True)
        for ext in ("pdf", "png", "svg"):
            if (sub / f"{stem}.{ext}").exists():
                shutil.copy2(sub / f"{stem}.{ext}", FIG_DIR / f"{stem}.{ext}")


if __name__ == "__main__":
    main()

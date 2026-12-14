"""Собирает .ipynb из скрипта в формате "# %%" и выполняет его.

Ячейки: строка "# %%" - код, "# %% [markdown]" - текст (у строк снимается "# ").
Запуск:  python tools/build_nb.py tools/nb_src/02_preprocessing.py
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]


def parse(src: str):
    cells, kind, buf = [], None, []

    def flush():
        if kind is None:
            return
        text = "\n".join(buf).strip("\n")
        if kind == "md":
            text = "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in text.splitlines())
            cells.append(nbformat.v4.new_markdown_cell(text))
        elif text.strip():
            cells.append(nbformat.v4.new_code_cell(text))

    for line in src.splitlines():
        if line.startswith("# %%"):
            flush()
            kind, buf = ("md" if "[markdown]" in line else "code"), []
        else:
            buf.append(line)
    flush()
    return cells


def main():
    for arg in sys.argv[1:]:
        src = Path(arg)
        nb = nbformat.v4.new_notebook()
        nb.cells = parse(src.read_text(encoding="utf-8"))
        nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
        out = ROOT / "notebooks" / (src.stem + ".ipynb")
        out.parent.mkdir(exist_ok=True)
        nbformat.write(nb, out)
        r = subprocess.run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute",
                            "--inplace", "--ExecutePreprocessor.timeout=3600", str(out)], cwd=out.parent)
        if r.returncode:
            sys.exit(r.returncode)
        print("ok", out)


if __name__ == "__main__":
    main()

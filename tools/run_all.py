"""Полный прогон с нуля: данные -> сертификаты -> все ноутбуки (около 50 минут на ноутбуке).

Запуск из папки проекта:  python tools/run_all.py
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STEPS = [
    ["src/generate_dataset.py"],
    ["src/make_security.py"],
    # 01 после 03: живому дашборду нужны обученные модели
    ["tools/build_nb.py", *(f"tools/nb_src/{n}.py" for n in ("02_preprocessing", "03_forecasting", "01_architecture_pipeline",
                                                             "04_faults", "05_hvac", "06_security", "07_xai"))],
]

for step in STEPS:
    print(">>", " ".join(step), flush=True)
    r = subprocess.run([sys.executable, *step], cwd=ROOT)
    if r.returncode:
        sys.exit(r.returncode)
print("готово")

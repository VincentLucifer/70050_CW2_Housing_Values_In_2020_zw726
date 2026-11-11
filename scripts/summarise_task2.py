"""Read saved Task 2 curves and report the epoch with the lowest validation MAE. Does not retrain."""

import json
from pathlib import Path

root = Path("results/task2")
for path in sorted(root.glob("*.json")):
    if path.name == "memory_info.json":
        continue
    doc = json.loads(path.read_text(encoding="utf-8"))
    folds = doc.get("folds")
    if not folds:
        continue
    fold = next(item for item in folds if item["fold"] == 0)
    val = fold["val_mae"]
    best_i = min(range(len(val)), key=lambda i: val[i])
    print(
        f"{path.stem:16}  best {val[best_i]:8.0f} @ {best_i:4d}  "
        f"ep500 {val[min(500, len(val)-1)]:8.0f}  final {val[-1]:8.0f}  "
        f"train {fold['train_mae'][-1]:8.0f}"
    )

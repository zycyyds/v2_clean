#!/usr/bin/env python3
"""校正类四档：把「坏 cell 归因」在**我们 vs 基线**两侧都跑一遍，落成 JSON。

跑的是仓库既有脚本 `correction_bucket_by_column.py` 的同一套逻辑（它产出过 tax 的 17,872），
这里只把三个合计数抽出来：修对 / 没动(dirty) / 改错(wrong) / 缺行 / fp_det(改坏干净 cell)。
"""
import csv
import json
from collections import defaultdict
from pathlib import Path

csv.field_size_limit(2 ** 31)
C = Path("/Users/mac/PycharmProjects/v2_clean/datasets/correction")
P = Path("/Users/mac/Downloads/ceshi1/校正类")
TMP = Path("/Users/mac/.claude/jobs/448aad57/tmp")

DS = {"hospital": ("raha_hospital_curated10_val20_dense_v1", "index"),
      "beers": ("beers_curated10_val20_v1", "index"),
      "rayyan": ("rayyan_curated10_val20_v1", "id"),
      "tax": ("tax_curated10_val20_v1", "__row_id")}


def load(p):
    with open(p, newline="", encoding="utf-8") as f:
        rd = csv.DictReader(f)
        return list(rd.fieldnames or []), list(rd)


def attribute(diff_p, key, result_p, gold_p, split="correction"):
    broken, all_entries = [], []
    with open(diff_p, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            o = json.loads(line)
            all_entries.append(o)
            if o.get("split") == split:
                broken.append(o)
    _, rrows = load(result_p)
    _, grows = load(gold_p)
    res = {r.get(key): r for r in rrows}
    gold = {g.get(key): g for g in grows}
    cols = [c for c in (grows[0].keys() if grows else []) if c != key]

    clean = dirty = wrong = missing = 0
    for c in broken:
        row = res.get(str(c.get(key)))
        if row is None:
            missing += 1
            continue
        got = row.get(c.get("column", ""), "")
        if got == c.get("clean_value", ""):
            clean += 1
        elif got == c.get("dirty_value", ""):
            dirty += 1
        else:
            wrong += 1
    broken_cells = {(str(c.get(key)), c.get("column", "")) for c in broken}
    fp = 0
    for k, g in gold.items():
        r = res.get(k)
        if r is None:
            continue
        for col in cols:
            if (k, col) in broken_cells:
                continue
            if (r.get(col) or "") != (g.get(col) or ""):
                fp += 1
    return {"bad": len(broken), "clean": clean, "dirty": dirty, "wrong": wrong,
            "missing": missing, "fp_det": fp}


out = {}
for d, (ds, key) in DS.items():
    diff_p = C / ds / "host_private/cell_diff.jsonl"
    gold_p = C / ds / "correction/reference_private" / ("%s.csv" % d)
    for who, sub in (("agent", d), ("base", "%s_基线_ClaudeCode" % d)):
        rp = P / sub / "结果包" / ("%s.csv" % d)
        if not rp.exists():
            continue
        out.setdefault(d, {})[who] = attribute(diff_p, key, rp, gold_p)
        v = out[d][who]
        print("%-9s %-5s 坏 %-7d 修对 %-7d 没动 %-5d 改错 %-6d 缺行 %-4d fp_det %d"
              % (d, who, v["bad"], v["clean"], v["dirty"], v["wrong"], v["missing"], v["fp_det"]),
              flush=True)

(TMP / "correction_attrib_both.json").write_text(
    json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
print("\n写出 correction_attrib_both.json")

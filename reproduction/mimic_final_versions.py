#!/usr/bin/env python3
"""MIMIC 族八个数据集：**最终确定版本** + 总分 + 错误级分数。

「最终确定版本」的判定依据 = **test 实验的 run_manifest.json 里 `validation_experiment` 指向哪个 val 实验**
（不是按目录名猜，也不是按 val 分数高低挑）⇒ 这才是实际交付的那一版。
分数从包内合并后的 `00_三维度横向对比.md` 读（我们这一侧的 8 行），不手抄。
"""
import json
import re
from pathlib import Path

W = Path("/Users/mac/PycharmProjects/v2_clean/.claude/worktrees/k29-mimicraw")
DL = Path("/Users/mac/Downloads/ceshi1")
TIERS = [("K29", "k29_agent_run"), ("ICU5000", "icu5000_agent_run"),
         ("n18", "n18_agent_run"), ("I48", "i48_agent_run")]

# ── 包内表 → 我们这 8 行 ──
text = (DL / "00_三维度横向对比.md").read_text(encoding="utf-8")
secs, cur = {"一": [], "二": [], "三": []}, None
for line in text.split("\n"):
    m = re.match(r"^## 维度(.)", line)
    if m:
        cur = secs[m.group(1)]
        continue
    if line.startswith("## ") or line.startswith("# "):
        cur = None
        continue
    if cur is not None and line.startswith("|"):
        cur.append(line)


def cells(line):
    return [c.strip() for c in line.strip().strip("|").split("|")]


comp, err, nat = {}, {}, {}
for line in secs["一"]:
    c = cells(line)
    if len(c) == 9 and not c[0].startswith("---") and "结果目录" not in c[0]:
        comp[c[0].strip("`")] = {"runner": c[1], "composite": c[4].strip("*")}
for line in secs["二"]:
    c = cells(line)
    if len(c) == 9 and not c[0].startswith("---") and "结果目录" not in c[0]:
        err.setdefault(c[0].strip("`"), {})[c[2].strip("*")] = (c[3].strip("*"), c[4].strip("*"))
for line in secs["三"]:
    c = cells(line)
    if len(c) == 8 and not c[0].startswith("---") and "结果目录" not in c[0]:
        nat[c[0].strip("`")] = c[7].strip("*")


def val_info(exp_dir):
    rp = Path(exp_dir) / "host/run_report.json"
    if not rp.exists():
        return None
    r = json.load(open(rp))
    return {"status": r.get("status"), "rounds": r.get("rounds"),
            "repair": r.get("repair_rounds"), "best": r.get("best_score"),
            "repro": r.get("reproducible_score")}


rows = []
for tier, rundir in TIERS:
    exp_root = W / rundir / "experiments"
    for lvl in ("1.6pct", "4.7pct"):
        # 找 test 实验（名字里带 _test_）
        tests = sorted(exp_root.glob("*_test_seed666_*"))
        # 在包内表里找我们这一行
        d = None
        for k, v in comp.items():
            if k.startswith(tier + "/") and v["runner"] == "我们" and lvl in k:
                d = k
        if not d:
            continue
        # 逐个 test 实验看它引用哪个 val，取其 composite 与包内一致的那个
        chosen = None
        for t in tests:
            man = t / "host/run_manifest.json"
            sr = t / "host/score_report.json"
            if not (man.exists() and sr.exists()):
                continue
            m = json.load(open(man))
            s = json.load(open(sr)).get("metrics", {}).get("composite_score")
            if s is not None and abs(s - float(comp[d]["composite"])) < 5e-6:
                chosen = (t, m, val_info(m.get("validation_experiment", "")))
                break
        if not chosen and len(tests) == 1:
            t = tests[0]
            man = t / "host/run_manifest.json"
            m = json.load(open(man)) if man.exists() else {}
            chosen = (t, m, val_info(m.get("validation_experiment", "")))
        e = err.get(d, {})
        g = e.get("goldv29", ("—", "—"))
        s = e.get("str", ("—", "—"))
        if chosen:
            t, m, v = chosen
            rows.append({
                "tier": tier, "lvl": lvl,
                "val_exp": Path(m["validation_experiment"]).name,
                "test_exp": t.name,
                "val_status": v["status"] if v else "?",
                "rounds": v["rounds"] if v else "?",
                "repair": v["repair"] if v else "?",
                "val_best": v["best"] if v else None,
                "val_repro": v["repro"] if v else None,
                "composite": comp[d]["composite"],
                "g_det": g[0], "g_rep": g[1], "s_det": s[0], "s_rep": s[1],
                "native": nat.get(d, "—"),
                "frozen_sha": m.get("frozen_snapshot_sha256", "")[:16],
            })
        else:
            rows.append({"tier": tier, "lvl": lvl, "val_exp": "?", "test_exp": "?",
                         "composite": comp[d]["composite"], "g_det": g[0], "g_rep": g[1],
                         "s_det": s[0], "s_rep": s[1], "native": nat.get(d, "—")})

print("=== MIMIC 族八个数据集 · 最终确定版本 ===\n")
for r in rows:
    print("【%s %s】" % (r["tier"], r["lvl"]))
    print("   最终确定版本 : val=%s  →  test=%s" % (r["val_exp"], r["test_exp"]))
    if r.get("val_status"):
        print("   val 状态     : %s（%s 轮，重放修复 %s 次）val_best=%s 独立重放=%s"
              % (r["val_status"], r["rounds"], r["repair"], r["val_best"], r["val_repro"]))
    print("   test composite: %s" % r["composite"])
    print("   错误级 goldv29: Det F1=%s  Rep F1=%s" % (r["g_det"], r["g_rep"]))
    print("   错误级 str    : Det F1=%s  Rep F1=%s" % (r["s_det"], r["s_rep"]))
    print("   原生层修复率  : %s" % r["native"])
    print()

Path("/Users/mac/.claude/jobs/448aad57/tmp/mimic_final_rows.json").write_text(
    json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
print("写出 mimic_final_rows.json")

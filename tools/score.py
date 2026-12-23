#!/usr/bin/env python3
"""Итог 0-100 по формуле METRICS.md, раздел 4. Только стандартная библиотека.

  python tools/score.py <папка прогона> [--report 0..10] [--json итог.json]

В папке прогона (её пишет tools/check_submission.py): asd_av.json, asd_v.json, age.json, mood.json, по одному
<модуль>.json на каждый сданный модуль (gestures, pose, notebook, teach, lips) и speed.json
({"<задача>": отношение «время / ограничение»} или null, если задача не запустилась).
"""
import argparse
import json
import os
import sys

MODULES = ["gestures", "pose", "notebook", "teach", "lips"]
MANDATORY = ["asd_av", "asd_v", "age", "mood"]
WEIGHTS = {"asd": 30, "age": 15, "mood": 15, "speed": 15, "modules": 20, "report": 5}


def speed_points(ratio):
    """Отношение время/ограничение: 1,0 - 6 баллов, 0,5 - 10, быстрее - до 12; больше 1 - 0."""
    if ratio is None or ratio > 1.0:
        return 0.0
    return min(12.0, 6.0 + 4.0 * (1.0 - ratio) / 0.5)


def load(d, name):
    p = os.path.join(d, name + ".json")
    if not os.path.exists(p):
        return None
    return json.load(open(p, encoding="utf-8"))


def score(d, report=0.0):
    tp = {}
    for n in MANDATORY + MODULES:
        j = load(d, n)
        tp[n] = None if j is None else float(j["task_points"])
    speed = load(d, "speed") or {}
    gate = [n for n in MANDATORY if tp[n] is None or speed.get(n.split("_")[0] if n.startswith("asd") else n) is None]
    best = sorted((m for m in MODULES if tp[m] is not None), key=lambda m: -tp[m])[:2]   # два засчитанных модуля
    mods = [tp[m] for m in best] + [0.0] * (2 - len(best))
    # Скорость задачи весит столько, сколько стоит её качество: speed_points × min(1, баллы задачи / 6). Быстрый
    # случайный ответ скорости не даёт. Обязательные задачи входят в среднее всегда, модули - только два засчитанных
    # (лишний слабый модуль и не сданный - код 3, ошибка, нет ответа - среднее не портят).
    qual = {"asd": None if tp["asd_av"] is None and tp["asd_v"] is None
            else 0.4 * (tp["asd_av"] or 0) + 0.6 * (tp["asd_v"] or 0)}
    qual.update({n: tp[n] for n in MANDATORY + MODULES if not n.startswith("asd")})
    sp = []
    for n in ["asd", "age", "mood"] + best:
        v = speed.get(n)
        q = qual.get(n) or 0.0
        sp.append(speed_points(v) * min(1.0, q / 6.0) if v is not None and v <= 2.0 else 0.0)
    parts = {
        "asd": 0.4 * (tp["asd_av"] or 0) + 0.6 * (tp["asd_v"] or 0),
        "age": tp["age"] or 0.0,
        "mood": tp["mood"] or 0.0,
        "speed": sum(sp) / len(sp) if sp else 0.0,
        "modules": sum(mods) / 2,
        "report": float(report),
    }
    total = sum(WEIGHTS[k] * v / 10 for k, v in parts.items())
    return {"ranked": not gate, "gate_failed": gate, "parts_points": parts, "task_points": tp,
            "speed_ratio": speed, "total": round(total, 2)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("--report", type=float, default=0.0, help="баллы за отчёт 0..10 (ставим мы)")
    ap.add_argument("--json")
    a = ap.parse_args()
    r = score(a.run_dir, a.report)
    for k, v in r["parts_points"].items():
        print(f"{k:10s} {v:6.2f} points  × weight {WEIGHTS[k]}")
    print(f"TOTAL      {r['total']:6.2f}" + ("" if r["ranked"] else f"   NOT RANKED: {r['gate_failed']}"))
    if a.json:
        json.dump(r, open(a.json, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    sys.exit(main())

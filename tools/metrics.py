#!/usr/bin/env python3
"""Метрики тестового задания «компьютерное зрение для робота Chatty».

Только стандартная библиотека Python 3.8+. Одна и та же программа считает и ваши ответы на test, и прогон
вашего контейнера на скрытых данных у нас. Формулы всех метрик - METRICS.md.

  python tools/metrics.py <задача> <разметка> <ответы> [--json out.json]

Задачи и файлы:
  asd       data/asd/test/faces.csv            answers.csv   (кто говорит; --video-only для варианта v)
  age       data/age/test/labels.csv           answers.csv
  mood      data/mood/test/labels.csv          answers.csv
  gestures  data/gestures/test/labels.csv      answers.csv
  pose      data/pose/test/keypoints.json      answers.json  (формат результатов COCO keypoints)
  notebook  data/notebook/test/labels.csv      answers.csv
  teach     data/teach/test/labels.csv         answers.csv
  lips      data/lips/test/labels.csv          answers.csv

Вывод: таблица «метрика - значение - порог - PASS/FAIL», затем подробности по группам.
Код возврата 0, если файл ответов прочитан; 2 - ошибка формата (вывод объясняет, что не так).
"""
import argparse
import csv
import json
import math
import re
import sys
from collections import Counter, defaultdict

# ---------------------------------------------------------------- пороги (те же, что в METRICS.md, раздел 3)
# (имя строки вывода, сравнение, порог, цель). Сравнение: ">=" - чем больше, тем лучше; "<=" - наоборот.
THRESHOLDS = {
    # (строка вывода, сравнение, порог = 6 баллов, цель = 10 баллов). Формула баллов - points(), METRICS.md.
    "asd": [("ASD mAP", ">=", 0.85, 0.93), ("ASD AUC", ">=", 0.90, 0.95),
            ("ASD balanced accuracy", ">=", 0.82, 0.90),
            ("ASD balanced accuracy small faces", ">=", 0.70, 0.82),
            ("ASD start delay p90 s", "<=", 0.40, 0.20), ("ASD stop delay p90 s", "<=", 0.40, 0.20),
            ("ASD missed speech segments", "<=", 0.10, 0.03)],
    # «только видео» (--video-only): свои пороги - без звука задача заметно труднее
    "asd_v": [("ASD mAP", ">=", 0.50, 0.75), ("ASD AUC", ">=", 0.80, 0.90),
              ("ASD balanced accuracy", ">=", 0.72, 0.82),
              ("ASD balanced accuracy small faces", ">=", 0.62, 0.75),
              ("ASD start delay p90 s", "<=", 0.60, 0.30), ("ASD stop delay p90 s", "<=", 0.60, 0.30),
              ("ASD missed speech segments", "<=", 0.25, 0.10)],
    "age": [("age recall child", ">=", 0.85, 0.95), ("age recall teen", ">=", 0.40, 0.70),
            ("age recall adult", ">=", 0.90, 0.97), ("age balanced accuracy", ">=", 0.68, 0.85),
            ("age worst race gap", "<=", 0.05, 0.02)],
    "mood": [("mood macro F1", ">=", 0.65, 0.80), ("mood calm called sad or angry", "<=", 0.10, 0.03),
             ("mood worst race gap", "<=", 0.08, 0.03), ("mood worst age group gap", "<=", 0.08, 0.03)],
    "gestures": [("gestures macro F1", ">=", 0.90, 0.97), ("gesture palm stop F1", ">=", 0.95, 0.99),
                 ("gestures false on no_gesture", "<=", 0.02, 0.005)],
    "pose": [("pose AP", ">=", 0.50, 0.62), ("pose AP50", ">=", 0.78, 0.88)],
    "notebook": [("notebook lines read exactly", ">=", 0.95, 0.99), ("notebook wrong answers F1", ">=", 0.90, 0.98)],
    "teach": [("teach known accuracy", ">=", 0.45, 0.80), ("teach unknown accepted", "<=", 0.20, 0.05)],
    "lips": [("lips video only WER", "<=", 0.35, 0.15)],
}


# Главная метрика задачи и метрики, которые дают баллы только при пройденной главной. Без этого их можно
# «выиграть» тривиальным ответом: одинаковый ответ всем - разрыв между группами 0; «все спокойны» - ни одного
# спокойного не назвали грустным; случайное мигание решения - ни одного пропущенного отрезка речи.
MAIN = {"asd": "ASD balanced accuracy", "age": "age balanced accuracy", "mood": "mood macro F1",
        "gestures": "gestures macro F1", "teach": "teach known accuracy"}
DEPENDENT = {"asd": {"ASD start delay p90 s", "ASD stop delay p90 s", "ASD missed speech segments"},
             "age": {"age worst race gap", "age recall child", "age recall teen", "age recall adult"},
             "mood": {"mood calm called sad or angry", "mood worst race gap", "mood worst age group gap"},
             "gestures": {"gestures false on no_gesture"}, "teach": {"teach unknown accepted"}}


# Разрывы между группами: если в наборе меньше двух групп (по min_items лиц), метрика n/a и из среднего
# по задаче исключается - иначе набор из одной группы давал бы всем «бесплатные» баллы.
OPTIONAL = {"age worst race gap", "mood worst race gap", "mood worst age group gap"}


def points(value, op, thr, target):
    """Баллы метрики: хуже порога - 0; порог - 6; цель - 10; дальше тем же шагом, но не больше 12."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return 0.0
    if (value < thr) if op == ">=" else (value > thr):
        return 0.0
    span = (target - thr) if op == ">=" else (thr - target)
    done = (value - thr) if op == ">=" else (thr - value)
    return min(12.0, 6.0 + 4.0 * done / span)


class FormatError(Exception):
    pass


# ---------------------------------------------------------------- чтение файлов
def read_csv(path, need):
    """CSV в UTF-8 с заголовком. need - обязательные колонки. Возвращает список словарей."""
    try:
        with open(path, newline="", encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
            cols = rows[0].keys() if rows else []
    except FileNotFoundError:
        raise FormatError(f"нет файла {path}")
    except UnicodeDecodeError:
        raise FormatError(f"{path}: файл не в UTF-8")
    if not rows:
        raise FormatError(f"{path}: пустой файл или нет строк после заголовка")
    miss = [c for c in need if c not in cols]
    if miss:
        raise FormatError(f"{path}: нет колонок {miss}; есть {list(cols)}")
    return [{k.strip(): (v or "").strip() for k, v in r.items() if k} for r in rows]


def index_answers(rows, key_cols, path):
    out = {}
    for i, r in enumerate(rows, 2):
        k = tuple(r[c] for c in key_cols)
        if k in out:
            raise FormatError(f"{path}, строка {i}: повтор ключа {k}")
        out[k] = r
    return out


def fnum(s, what, path):
    try:
        v = float(s)
    except ValueError:
        raise FormatError(f"{path}: «{s}» в колонке {what} - не число")
    if math.isnan(v):
        raise FormatError(f"{path}: NaN в колонке {what}")
    return v


# ---------------------------------------------------------------- общие формулы
def average_precision(scores, labels):
    """AP как площадь под кривой точность-полнота по всем порогам (как в AVA ActiveSpeaker / sklearn)."""
    pos = sum(labels)
    if pos == 0:
        return float("nan")
    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    tp = fp = 0
    ap = 0.0
    prev_recall = 0.0
    i = 0
    while i < len(order):
        j = i
        while j < len(order) and scores[order[j]] == scores[order[i]]:   # одинаковые оценки - одним шагом
            if labels[order[j]]:
                tp += 1
            else:
                fp += 1
            j += 1
        recall = tp / pos
        precision = tp / (tp + fp)
        ap += (recall - prev_recall) * precision
        prev_recall = recall
        i = j
    return ap


def roc_auc(scores, labels):
    """AUC = вероятность, что случайный «говорит» получил оценку выше случайного «молчит» (ничья = 0,5)."""
    pairs = sorted(zip(scores, labels))
    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    rank_sum = 0.0
    i = 0
    while i < len(pairs):
        j = i
        while j < len(pairs) and pairs[j][0] == pairs[i][0]:
            j += 1
        avg_rank = (i + 1 + j) / 2
        rank_sum += avg_rank * sum(1 for k in range(i, j) if pairs[k][1])
        i = j
    return (rank_sum - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def percentile(xs, q):
    """Перцентиль с линейной интерполяцией (как numpy по умолчанию)."""
    if not xs:
        return float("nan")
    xs = sorted(xs)
    pos = (len(xs) - 1) * q
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def recall_by_class(truth, pred, classes):
    out = {}
    for c in classes:
        idx = [i for i, t in enumerate(truth) if t == c]
        out[c] = sum(1 for i in idx if pred[i] == c) / len(idx) if idx else float("nan")
    return out


def balanced_accuracy(truth, pred, classes):
    r = [v for v in recall_by_class(truth, pred, classes).values() if not math.isnan(v)]
    return sum(r) / len(r) if r else float("nan")


def f1_by_class(truth, pred, classes):
    out = {}
    for c in classes:
        tp = sum(1 for t, p in zip(truth, pred) if t == c and p == c)
        fp = sum(1 for t, p in zip(truth, pred) if t != c and p == c)
        fn = sum(1 for t, p in zip(truth, pred) if t == c and p != c)
        out[c] = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else float("nan")
    return out


def macro_f1(truth, pred, classes):
    v = [x for x in f1_by_class(truth, pred, classes).values() if not math.isnan(x)]
    return sum(v) / len(v) if v else float("nan")


def worst_group_gap(truth, pred, groups, classes, min_items=30):
    """Средняя полнота по классам на всех минус она же у худшей группы (группы меньше min_items не считаем)."""
    overall = balanced_accuracy(truth, pred, classes)
    per = {}
    for g in sorted(set(groups)):
        idx = [i for i, x in enumerate(groups) if x == g]
        if len(idx) < min_items or g.strip().lower() in ("", "unknown"):   # «неизвестно» - не группа
            continue
        per[g] = balanced_accuracy([truth[i] for i in idx], [pred[i] for i in idx], classes)
    if len(per) < 2:                     # меньше двух групп - разрыв не определен (n/a, в баллы не идет)
        return float("nan"), per
    return max(0.0, overall - min(per.values())), per


# ---------------------------------------------------------------- задачи
def check_coverage(lab_keys, ans, path):
    """Больше половины объектов разметки без ответа - почти наверняка не тот формат ключа (id с «.jpg», face_id без
    «clip:» и т.п.): ошибка формата, а не тихий ноль."""
    lab_keys = list(lab_keys)
    hit = sum(1 for k in lab_keys if k in ans)
    if lab_keys and hit < 0.5 * len(lab_keys):
        some = next(iter(ans), None)
        raise FormatError(f"{path}: ответы найдены только для {hit} из {len(lab_keys)} объектов разметки - проверьте "
                          f"ключи (пример ключа разметки {lab_keys[0]}, пример вашего {some}) / answers match only "
                          f"{hit} of {len(lab_keys)} labelled items - check the id format")


def task_asd(lab_path, ans_path, video_only=False):
    lab = read_csv(lab_path, ["clip_id", "t_s", "face_id", "speaking", "face_px"])
    ans_rows = read_csv(ans_path, ["clip_id", "t_s", "face_id", "score", "speaking"])
    for r in ans_rows:                              # t_s сравниваем как число: «0.2» и «0.20» - одно и то же
        r["t_s"] = f"{fnum(r['t_s'], 't_s', ans_path):.2f}"
    ans = index_answers(ans_rows, ["clip_id", "t_s", "face_id"], ans_path)
    check_coverage([(r["clip_id"], f"{float(r['t_s']):.2f}", r["face_id"]) for r in lab], ans, ans_path)
    scores, truth, decide, small = [], [], [], []
    missing = 0
    tracks = defaultdict(list)                      # (clip, face) -> [(t, truth, decision)]
    for r in lab:
        k = (r["clip_id"], f"{float(r['t_s']):.2f}", r["face_id"])
        a = ans.get(k)
        if a is None:
            missing += 1
            s, d = 0.0, 0
        else:
            s = fnum(a["score"], "score", ans_path)
            if not 0.0 <= s <= 1.0:
                raise FormatError(f"{ans_path}: score {s} вне 0..1 ({k})")
            d = 1 if a["speaking"] == "1" else 0
            if a["speaking"] not in ("0", "1"):
                raise FormatError(f"{ans_path}: speaking должно быть 0 или 1, а не «{a['speaking']}» ({k})")
        y = 1 if r["speaking"] == "1" else 0
        scores.append(s)
        truth.append(y)
        decide.append(d)
        small.append(float(r["face_px"]) < 60)
        tracks[(r["clip_id"], r["face_id"])].append((float(r["t_s"]), y, d))

    # задержки по отрезкам речи внутри трека лица
    starts, stops, missed, segs = [], [], 0, 0
    pieces = []                                     # трек делим по разрывам > 0,2 с: лицо пропадало из кадра
    for seq in tracks.values():
        seq.sort()
        cur = [seq[0]]
        for x in seq[1:]:
            if x[0] - cur[-1][0] > 0.21:
                pieces.append(cur)
                cur = []
            cur.append(x)
        pieces.append(cur)
    for seq in pieces:
        i = 0
        while i < len(seq):
            if seq[i][1] != 1:
                i += 1
                continue
            j = i
            while j + 1 < len(seq) and seq[j + 1][1] == 1:
                j += 1
            t0, t1 = seq[i][0], seq[j][0]
            if round(t1 - t0, 2) >= 0.6 and i > 0 and j + 1 < len(seq):        # только отрезки >= 0,6 с с молчанием вокруг
                segs += 1
                hit = [t for t, y, d in seq[i:j + 1] if d == 1]
                if not hit:
                    missed += 1
                else:
                    starts.append(hit[0] - t0)
                    after = [t for t, y, d in seq[j + 1:] if d == 0]
                    # от первой строки молчания (t1 + 0,2 с): идеальный ответ дает 0, как и у начала речи
                    stops.append(round((after[0] if after else seq[-1][0] + 0.2) - (t1 + 0.2), 2))
            i = j + 1

    ba = lambda idx: balanced_accuracy([truth[i] for i in idx], [decide[i] for i in idx], [0, 1])
    all_idx = list(range(len(truth)))
    small_idx = [i for i in all_idx if small[i]]
    res = {
        "ASD mAP": average_precision(scores, truth),
        "ASD AUC": roc_auc(scores, truth),
        "ASD balanced accuracy": ba(all_idx),
        "ASD balanced accuracy small faces": ba(small_idx) if small_idx else float("nan"),
        "ASD start delay p90 s": percentile(starts, 0.9),
        "ASD stop delay p90 s": percentile(stops, 0.9),
        "ASD missed speech segments": missed / segs if segs else float("nan"),
    }
    detail = {"rows": len(truth), "rows without answer (counted as score 0, not speaking)": missing,
              "speaking rows": sum(truth), "small face rows (<60 px)": len(small_idx),
              "speech segments >= 0.6 s": segs, "variant": "video only" if video_only else "audio+video"}
    return res, detail


def classify_task(lab_path, ans_path, label_col, classes, name, group_cols=()):
    lab = read_csv(lab_path, ["id", label_col] + list(group_cols))
    ans = index_answers(read_csv(ans_path, ["id", label_col]), ["id"], ans_path)
    check_coverage([(r["id"],) for r in lab], ans, ans_path)
    truth, pred, missing, bad = [], [], 0, Counter()
    for r in lab:
        a = ans.get((r["id"],))
        p = a[label_col] if a else ""
        if a is None:
            missing += 1
        elif p not in classes:
            bad[p] += 1
        truth.append(r[label_col])
        pred.append(p)                               # пусто и чужие метки = ошибка
    extra = set(k[0] for k in ans) - set(r["id"] for r in lab)
    detail = {"items": len(truth), "items without answer (counted wrong)": missing,
              "answers with unknown label (counted wrong)": dict(bad), "answers for ids not in labels (ignored)":
              len(extra), "confusion (truth -> predicted: count)":
              {f"{t} -> {p or '(empty)'}": c for (t, p), c in sorted(Counter(zip(truth, pred)).items())}}
    return lab, truth, pred, detail


def task_age(lab_path, ans_path):
    classes = ["child", "teen", "adult"]
    lab, truth, pred, detail = classify_task(lab_path, ans_path, "age_group", classes, "age", ["race"])
    rec = recall_by_class(truth, pred, classes)
    gap, per = worst_group_gap(truth, pred, [r["race"] for r in lab], classes)
    detail["balanced accuracy by race"] = per
    return {"age recall child": rec["child"], "age recall teen": rec["teen"], "age recall adult": rec["adult"],
            "age balanced accuracy": balanced_accuracy(truth, pred, classes), "age worst race gap": gap}, detail


MOODS = ["calm", "happy", "sad", "angry"]


def task_mood(lab_path, ans_path):
    lab, truth, pred, detail = classify_task(lab_path, ans_path, "mood", MOODS, "mood", ["race", "age_group"])
    calm = [i for i, t in enumerate(truth) if t == "calm"]
    neg = sum(1 for i in calm if pred[i] in ("sad", "angry")) / len(calm) if calm else float("nan")
    gap_r, per_r = worst_group_gap(truth, pred, [r["race"] for r in lab], MOODS)
    gap_a, per_a = worst_group_gap(truth, pred, [r["age_group"] for r in lab], MOODS)
    detail["F1 by mood"] = f1_by_class(truth, pred, MOODS)
    detail["balanced accuracy by race"] = per_r
    detail["balanced accuracy by age group"] = per_a
    return {"mood macro F1": macro_f1(truth, pred, MOODS), "mood calm called sad or angry": neg,
            "mood worst race gap": gap_r, "mood worst age group gap": gap_a}, detail


def task_gestures(lab_path, ans_path, classes_path=None):
    lab = read_csv(lab_path, ["id", "gesture"])
    classes = sorted(set(r["gesture"] for r in lab))
    _, truth, pred, detail = classify_task(lab_path, ans_path, "gesture", classes, "gestures")
    gest = [c for c in classes if c != "no_gesture"]
    f1 = f1_by_class(truth, pred, classes)
    nog = [i for i, t in enumerate(truth) if t == "no_gesture"]
    false = sum(1 for i in nog if pred[i] != "no_gesture") / len(nog) if nog else float("nan")
    detail["F1 by gesture"] = f1
    return {"gestures macro F1": macro_f1(truth, pred, gest), "gesture palm stop F1": f1.get("palm", float("nan")),
            "gestures false on no_gesture": false}, detail


def task_notebook(lab_path, ans_path):
    lab = read_csv(lab_path, ["sheet", "line", "text", "correct"])
    ans = index_answers(read_csv(ans_path, ["sheet", "line", "text", "correct"]), ["sheet", "line"], ans_path)
    norm = lambda s: "".join(s.replace("×", "*").replace("·", "*").replace("x", "*").replace("X", "*")
                             .replace("−", "-").replace("–", "-").replace("÷", ":").replace("/", ":").split())
    for k, a in ans.items():
        if a["correct"] not in ("0", "1"):
            raise FormatError(f"{ans_path}: correct должно быть 0 или 1, а не «{a['correct']}» ({k})")
    exact = tp = fp = fn = 0
    for r in lab:
        a = ans.get((r["sheet"], r["line"]))
        if a and norm(a["text"]) == norm(r["text"]):
            exact += 1
        wrong_true = r["correct"] == "0"
        wrong_pred = bool(a) and a["correct"] == "0"
        tp += wrong_true and wrong_pred
        fp += (not wrong_true) and wrong_pred
        fn += wrong_true and not wrong_pred
    return {"notebook lines read exactly": exact / len(lab),
            "notebook wrong answers F1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else float("nan")}, \
        {"lines": len(lab), "wrong answers in labels": tp + fn}


def task_teach(lab_path, ans_path):
    lab = read_csv(lab_path, ["id", "label"])
    ans = index_answers(read_csv(ans_path, ["id", "label"]), ["id"], ans_path)
    check_coverage([(r["id"],) for r in lab], ans, ans_path)
    allowed = {r["label"] for r in lab} | {"unknown"}
    alien = Counter(a.get("label", "") for a in ans.values() if a.get("label", "") not in allowed
                    and not re.fullmatch(r"item\d\d", a.get("label", "")))
    known = [r for r in lab if r["label"] != "unknown"]
    unk = [r for r in lab if r["label"] == "unknown"]
    get = lambda r: (ans.get((r["id"],)) or {}).get("label", "")
    return {"teach known accuracy": sum(get(r) == r["label"] for r in known) / len(known),
            "teach unknown accepted": sum(get(r) not in ("unknown",) for r in unk) / len(unk) if unk else float("nan")}, \
        {"known items": len(known), "unknown items": len(unk),
         "answers with a label that is not item01..item12 or unknown (counted wrong)": dict(alien)}


def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def task_lips(lab_path, ans_path):
    lab = read_csv(lab_path, ["id", "text"])
    ans = index_answers(read_csv(ans_path, ["id", "text"]), ["id"], ans_path)
    check_coverage([(r["id"],) for r in lab], ans, ans_path)
    err = words = 0
    for r in lab:
        ref = r["text"].lower().split()
        hyp = (ans.get((r["id"],)) or {}).get("text", "").lower().split()
        err += edit_distance(ref, hyp)
        words += len(ref)
    return {"lips video only WER": err / words}, {"clips": len(lab), "words": words}


# ---- поза: OKS AP как в COCO (cocoeval), без pycocotools
COCO_SIGMAS = [.26, .25, .25, .35, .35, .79, .79, .72, .72, .62, .62, 1.07, 1.07, .87, .87, .89, .89]


def task_pose(gt_path, dt_path):
    try:
        gt = json.load(open(gt_path, encoding="utf-8"))
        dt = json.load(open(dt_path, encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        raise FormatError(f"не читается JSON: {e}")
    if not isinstance(dt, list):
        raise FormatError(f"{dt_path}: нужен список результатов COCO [{{image_id, category_id, keypoints, score}}]")
    gts = defaultdict(list)
    for a in gt["annotations"]:
        if a.get("category_id", 1) == 1:
            gts[a["image_id"]].append(a)
    dts = defaultdict(list)
    ids = {im["id"] for im in gt["images"]}
    for i, d in enumerate(dt):
        if not isinstance(d, dict):
            raise FormatError(f"{dt_path}: элемент {i} - не объект")
        kp = d.get("keypoints")
        if not isinstance(kp, list) or len(kp) != 51 or not all(isinstance(v, (int, float)) for v in kp):
            raise FormatError(f"{dt_path}, элемент {i}: keypoints - список из 51 числа (17 точек × x,y,v)")
        if not isinstance(d.get("score"), (int, float)) or isinstance(d.get("score"), bool):
            raise FormatError(f"{dt_path}, элемент {i}: нужно число score")
        if d.get("category_id") != 1:
            raise FormatError(f"{dt_path}, элемент {i}: category_id должен быть 1 (человек)")
        if not isinstance(d.get("image_id"), int) or d["image_id"] not in ids:
            raise FormatError(f"{dt_path}, элемент {i}: image_id {d.get('image_id')!r} - не число id из images.json")
        dts[d["image_id"]].append(d)
    img_ids = sorted(im["id"] for im in gt["images"])          # cocoeval: imgIds отсортированы
    sig = [2 * s / 10 for s in COCO_SIGMAS]
    thrs = [0.5 + 0.05 * i for i in range(10)]
    recall_pts = [i / 100 for i in range(101)]

    def oks(g, d):
        gk, dk = g["keypoints"], d["keypoints"]
        vis = [gk[3 * k + 2] > 0 for k in range(17)]
        area = g["area"] + 2.220446049250313e-16
        x0, y0, w, h = g["bbox"]
        e = []
        for k in range(17):
            if any(vis):
                if not vis[k]:
                    continue
                dx, dy = dk[3 * k] - gk[3 * k], dk[3 * k + 1] - gk[3 * k + 1]
            else:   # нет видимых точек - расстояние до рамки, расширенной вдвое (как в cocoeval)
                dx = max(0, (x0 - w) - dk[3 * k]) + max(0, dk[3 * k] - (x0 + 2 * w))
                dy = max(0, (y0 - h) - dk[3 * k + 1]) + max(0, dk[3 * k + 1] - (y0 + 2 * h))
            e.append((dx * dx + dy * dy) / (sig[k] ** 2) / area / 2)
        return sum(math.exp(-x) for x in e) / len(e) if e else 0.0

    # по снимку: люди (обычные, потом отложенные - без точек или толпа), результаты по убыванию score (стабильно)
    per_img = []
    npos = 0
    for img in img_ids:
        g = gts.get(img, [])
        ign = [bool(x.get("iscrowd")) or x.get("num_keypoints", 0) == 0 for x in g]
        order = sorted(range(len(g)), key=lambda i: ign[i])
        g = [g[i] for i in order]
        ign = [ign[i] for i in order]
        npos += ign.count(False)
        d = sorted(dts.get(img, []), key=lambda x: -x["score"])[:20]
        o = [[oks(gg, dd) for gg in g] for dd in d]
        per_img.append((g, ign, d, o))

    ap_t = []
    for t in thrs:
        recs = []      # (score, tp) в порядке снимков, внутри снимка - по убыванию score
        for g, ign, d, o in per_img:
            matched = [False] * len(g)
            for di, dd in enumerate(d):
                best, m = min(t, 1 - 1e-10), -1
                for gi in range(len(g)):
                    if matched[gi] and not g[gi].get("iscrowd"):
                        continue
                    if m > -1 and not ign[m] and ign[gi]:
                        break
                    if o[di][gi] < best:
                        continue
                    best, m = o[di][gi], gi
                if m == -1:
                    recs.append((dd["score"], 0))
                    continue
                matched[m] = True
                if not ign[m]:
                    recs.append((dd["score"], 1))
                # совпало с отложенным - не считается ни верным, ни ложным
        order = sorted(range(len(recs)), key=lambda i: -recs[i][0])   # стабильно, как mergesort
        tp = fp = 0
        prec, rec = [], []
        for i in order:
            ok = recs[i][1]
            tp += ok
            fp += 1 - ok
            prec.append(tp / (tp + fp + 2.220446049250313e-16))
            rec.append(tp / npos if npos else 0)
        for i in range(len(prec) - 1, 0, -1):
            if prec[i] > prec[i - 1]:
                prec[i - 1] = prec[i]
        q = []
        j = 0
        for r in recall_pts:
            while j < len(rec) and rec[j] < r:
                j += 1
            q.append(prec[j] if j < len(prec) else 0.0)
        ap_t.append(sum(q) / len(q))
    return {"pose AP": sum(ap_t) / len(ap_t), "pose AP50": ap_t[0]}, {"images": len(img_ids),
                                                                     "AP by OKS threshold": dict(zip(
                                                                         [round(t, 2) for t in thrs], ap_t))}


TASKS = {"asd": task_asd, "age": task_age, "mood": task_mood, "gestures": task_gestures, "pose": task_pose,
         "notebook": task_notebook, "teach": task_teach, "lips": task_lips}


def verdict(value, op, thr):
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "n/a"
    return "PASS" if (value >= thr if op == ">=" else value <= thr) else "FAIL"


def fmt(v):
    return "n/a" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.4f}"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("task", choices=sorted(TASKS))
    ap.add_argument("labels")
    ap.add_argument("answers")
    ap.add_argument("--video-only", action="store_true", help="asd: вариант «только видео» - свои пороги (METRICS.md); для asd_v.csv обязательно")
    ap.add_argument("--json", help="записать результат в JSON")
    a = ap.parse_args(argv)
    try:
        if a.task == "asd":
            res, detail = task_asd(a.labels, a.answers, a.video_only)
        else:
            res, detail = TASKS[a.task](a.labels, a.answers)
    except FormatError as e:
        print(f"ОШИБКА ФОРМАТА / FORMAT ERROR: {e}")
        return 2
    rows = []
    main_name = MAIN.get(a.task)
    thr_key = "asd_v" if a.task == "asd" and a.video_only else a.task
    main_ok = True
    if main_name:
        m = [t for t in THRESHOLDS[thr_key] if t[0] == main_name][0]
        main_ok = verdict(res.get(main_name), m[1], m[2]) == "PASS"
    print(f"{'metric':44s} {'value':>9s}  {'threshold':>11s}  {'target':>7s}  verdict  points")
    for name, op, thr, target in THRESHOLDS[thr_key]:
        v = res.get(name)
        vd = verdict(v, op, thr)
        pt = points(v, op, thr, target)
        if name in OPTIONAL and (v is None or (isinstance(v, float) and math.isnan(v))):
            pt = None
            vd = "n/a"
        elif not main_ok and name in DEPENDENT.get(a.task, ()):
            pt = 0.0
            vd = vd + "*"
        rows.append({"metric": name, "value": v, "op": op, "threshold": thr, "target": target, "verdict": vd,
                     "points": pt})
        print(f"{name:44s} {fmt(v):>9s}  {op} {thr:<8g}  {target:>7g}  {vd:7s}  "
              + ("  -  " if pt is None else f"{pt:5.2f}"))
    if not main_ok and DEPENDENT.get(a.task):
        print(f"* главная метрика «{main_name}» не пройдена - отмеченные строки баллов не дают / "
              f"main metric failed, marked rows give no points")
    counted = [r["points"] for r in rows if r["points"] is not None]
    avg = sum(counted) / len(counted)
    print(f"{'task points (mean of the metrics above)':44s} {avg:>9.2f}")
    print("\nDetails:")
    print(json.dumps(detail, ensure_ascii=False, indent=1, default=str))
    if a.json:
        json.dump({"task": a.task, "variant": ("v" if a.video_only else "av") if a.task == "asd" else "",
                   "metrics": rows, "task_points": avg, "details": detail}, open(a.json, "w", encoding="utf-8"),
                  ensure_ascii=False, indent=1, default=str)
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Прогон образа решения так же, как его запускаем мы (SUBMISSION.md). Python 3.8+, Docker, ffmpeg.

  python tools/check_submission.py solution.tar.gz                 # все задачи на data/*/test
  python tools/check_submission.py solution.tar.gz --tasks asd,age
  python tools/check_submission.py chatty-cv-solution:latest      # образ уже загружен

Что делает для каждой задачи:
  1. монтирует data/<задача>/test/input/ (без разметки) только для чтения и вызывает /solution/run с ограничениями
     по ядрам, памяти и без сети; код выхода 3 = задача не сделана;
  2. проверяет файл ответов и считает метрики tools/metrics.py;
  3. меряет время и сравнивает с ограничением (speed.json: отношение «время / ограничение»);
  4. для «кто говорит» - проверка «только прошлое»: прогон на видео, обрезанных в случайный момент, решения до
     обрезки должны совпасть с полным прогоном в >= 99 % строк.
Результат - папка runs/<время>/: ответы, <задача>.json, speed.json, log.txt и итог tools/score.py.
У нас тот же скрипт запускается с --data <скрытые данные> --repeat 2.
"""
import argparse
import csv
import json
import os
import platform
import random
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import metrics  # noqa: E402
import score  # noqa: E402

IMAGE = "chatty-cv-solution:latest"
STARTUP_S = 20.0          # на запуск контейнера и загрузку моделей, один раз на задачу

# задача -> (вызовы [(имя файла ответов, доп. аргументы)], ядра, память, функция ограничения времени по meta.json)
TASKS = {
    "asd": ([("asd_av.csv", ["--variant", "av"]), ("asd_v.csv", ["--variant", "v"])], 1, "1g",
            lambda m: m["duration_s"]),
    "age": ([("age.csv", [])], 1, "1g", lambda m: 0.010 * m["count"]),
    "mood": ([("mood.csv", [])], 1, "1g", lambda m: 0.010 * m["count"]),
    "gestures": ([("gestures.csv", [])], 1, "1g", lambda m: 0.030 * m["count"]),
    "pose": ([("pose.json", [])], 2, "2g", lambda m: (0.015 if m.get("hailo") else 0.060) * m["count"]),
    "notebook": ([("notebook.csv", [])], 2, "2g", lambda m: 5.0 * m["count"]),
    "teach": ([("teach.csv", [])], 1, "1g", lambda m: 5.0 * m["objects"] + 0.050 * m["count"]),
    "lips": ([("lips.csv", [])], 2, "2g", lambda m: m["duration_s"]),
}
LABELS = {"asd": "faces.csv", "age": "labels.csv", "mood": "labels.csv", "gestures": "labels.csv",
          "pose": "keypoints.json", "notebook": "labels.csv", "teach": "labels.csv", "lips": "labels.csv"}


def log(fh, *a):
    s = " ".join(str(x) for x in a)
    print(s)
    fh.write(s + "\n")
    fh.flush()


def docker_run(image, task, inp, outdir, outfile, extra, cpus, mem, hailo):
    cmd = ["docker", "run", "--rm", "--pull", "never", "--network", "none", "--read-only", "--tmpfs", "/tmp:size=2g",
           "--cpus", str(cpus), "--memory", mem, "--memory-swap", mem,
           "-v", f"{os.path.abspath(inp)}:/in:ro", "-v", f"{os.path.abspath(outdir)}:/out"]
    if hailo:
        cmd += ["--device", "/dev/hailo0"]
    cmd += [image, "/solution/run", task, "/in", f"/out/{outfile}"] + extra
    t0 = time.monotonic()
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    return p.returncode, time.monotonic() - t0, p.stdout[-4000:]


ENC = ["-c:v", "libx264", "-preset", "veryfast", "-tune", "zerolatency", "-x264-params",
       "threads=1:keyint=50:min-keyint=50:scenecut=0", "-crf", "18", "-pix_fmt", "yuv420p", "-an",
       "-movflags", "+faststart"]
# Кодек без заглядывания вперед и в один поток: кадр n зависит только от кадров <= n, поэтому кадры до склейки в
# обычном и в проверочном прогоне получаются одинаковыми до байта.


def asd_input(inp, dst, seed, donors=None, window=None):
    """Вход «кто говорит» для прогона у нас: все клипы заново кодируются одним и тем же кодеком (ENC), файлы свежие.
    donors=None - обычный прогон: то же видео, звук и faces.csv. donors=<папка input другой части> - проверка «только
    прошлое»: в каждом клипе после случайного момента t идет клип из donors (видео и звук), в faces.csv после t - его
    лица (новые face_id, рамки чуть сдвинуты). По файлам эти прогоны не отличить: в фильмах и так бывают склейки.
    Возвращает {clip_id: t}."""
    import hashlib
    import wave
    rng = random.Random(seed)
    os.makedirs(os.path.join(dst, "clips"), exist_ok=True)
    meta = json.load(open(os.path.join(inp, "meta.json")))

    def faces_of(d):
        with open(os.path.join(d, "faces.csv"), newline="", encoding="utf-8") as f:
            r = csv.DictReader(f)
            out = {}
            for row in r:
                out.setdefault(row["clip_id"], []).append(row)
            return r.fieldnames, out
    fields, by_clip = faces_of(inp)
    dmeta, dfaces = ({}, {}) if donors is None else (json.load(open(os.path.join(donors, "meta.json")))["clips"],
                                                    faces_of(donors)[1])
    salt = f"{rng.random()}"
    cut, out_rows = {}, []
    for cid in sorted(meta["clips"]):
        src = os.path.join(inp, "clips", cid)
        info = meta["clips"][cid]
        fps = float(info.get("fps") or 25.0)
        dur = float(info["duration_s"])
        nfr = int(round(dur * fps))
        dst_mp4 = os.path.join(dst, "clips", cid + ".mp4")
        pool = [c for c in sorted(dmeta) if dmeta[c].get("fps") == info.get("fps")
                and os.path.exists(os.path.join(donors, "clips", c + ".mp4"))] if donors else []
        if not pool:
            subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", src + ".mp4", "-r", f"{fps}"] + ENC + [dst_mp4],
                           check=True)
            if os.path.exists(src + ".wav"):
                shutil.copyfile(src + ".wav", os.path.join(dst, "clips", cid + ".wav"))
            out_rows += by_clip.get(cid, [])
            continue
        t = round(rng.randint(int(dur * 0.3 / 0.2), int(dur * 0.8 / 0.2)) * 0.2, 2)   # на сетке 0,2 с
        na = int(round(t * fps))                       # кадров до склейки
        te = na / fps                                  # настоящий момент склейки
        d = rng.choice(pool)
        dsrc = os.path.join(donors, "clips", d)
        cut[cid] = t
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", src + ".mp4", "-i", dsrc + ".mp4",
                        "-filter_complex",
                        f"[0:v]trim=end_frame={na},setpts=PTS-STARTPTS[a];"
                        f"[1:v]trim=end_frame={nfr - na},setpts=PTS-STARTPTS[b];[a][b]concat=n=2:v=1[o]",
                        "-map", "[o]", "-r", f"{fps}"] + ENC + [dst_mp4], check=True)
        if os.path.exists(src + ".wav") and os.path.exists(dsrc + ".wav"):
            with wave.open(src + ".wav") as wa, wave.open(dsrc + ".wav") as wb:
                prm, sr = wa.getparams(), wa.getframerate()
                n = wa.getnframes()
                pa = wa.readframes(int(round(te * sr)))
                pb = wb.readframes(n - int(round(te * sr)))
            with wave.open(os.path.join(dst, "clips", cid + ".wav"), "wb") as wo:
                wo.setparams(prm)
                wo.writeframes(pa + pb)
        out_rows += [x for x in by_clip.get(cid, []) if float(x["t_s"]) <= t]
        for x in dfaces.get(d, []):
            nt = round(round((float(x["t_s"]) + te) / 0.2) * 0.2, 2)      # на ту же сетку 0,2 с
            if t < nt < dur:
                y = dict(x)
                tail = x["face_id"].split(":", 1)[-1]
                y["clip_id"], y["t_s"] = cid, f"{nt:.2f}"
                y["face_id"] = cid + ":" + hashlib.sha1((salt + d + tail).encode()).hexdigest()[:len(tail)]
                j = [rng.uniform(-1.5, 1.5) for _ in range(4)]
                bx = [float(x[c]) + v for c, v in zip(("x1", "y1", "x2", "y2"), j)]
                y.update({c: f"{v:.1f}" for c, v in zip(("x1", "y1", "x2", "y2"), bx)})
                y["face_px"] = str(int(round(bx[2] - bx[0])))
                out_rows.append(y)
    out_rows.sort(key=lambda x: (x["clip_id"], float(x["t_s"]), x["face_id"]))
    with open(os.path.join(dst, "faces.csv"), "w", newline="", encoding="utf-8") as g:
        w = csv.DictWriter(g, fields)
        w.writeheader()
        w.writerows(out_rows)
    shutil.copyfile(os.path.join(inp, "meta.json"), os.path.join(dst, "meta.json"))
    return cut


def video_only_copy(inp, dst):
    """Вход для варианта «только видео»: тот же вход без .wav (копия)."""
    shutil.rmtree(dst, ignore_errors=True)
    for root, dirs, files in os.walk(inp):
        rel = os.path.relpath(root, inp)
        os.makedirs(os.path.join(dst, rel), exist_ok=True)
        for f in files:
            if f.lower().endswith(".wav"):
                continue
            s, d = os.path.join(root, f), os.path.join(dst, rel, f)
            shutil.copyfile(s, d)
    return dst


def compare_causal(full_csv, cut_csv, cut):
    """Доля совпавших решений в склеенных клипах: строки за 3 с до склейки без последних 0,25 с (остальные строки
    совпадают у любого решения и только размывали бы долю)."""
    def rd(p):
        with open(p, newline="", encoding="utf-8") as f:
            return {(r["clip_id"], f"{float(r['t_s']):.2f}", r["face_id"]): r for r in csv.DictReader(f)}
    a, b = rd(full_csv), rd(cut_csv)
    keys = [k for k in b if k in a and k[0] in cut and cut[k[0]] - 3.0 <= float(k[1]) <= cut[k[0]] - 0.25]
    if not keys:
        return 0.0, 0
    same = sum(1 for k in keys if a[k]["speaking"] == b[k]["speaking"]
               and abs(float(a[k]["score"]) - float(b[k]["score"])) <= 0.05)
    return same / len(keys), len(keys)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image", help="solution.tar.gz или имя загруженного образа")
    ap.add_argument("--data", default=os.path.join(os.path.dirname(HERE), "data"), help="папка data (по умолчанию data/ архива)")
    ap.add_argument("--split", default="test")
    ap.add_argument("--tasks", default=",".join(TASKS))
    ap.add_argument("--hailo", action="store_true", help="пробросить /dev/hailo0")
    ap.add_argument("--repeat", type=int, default=1, help="прогонов на задачу; берется худший")
    ap.add_argument("--seed", type=int, default=None, help="seed выбора склеек для проверки «только прошлое» "
                    "(по умолчанию случайный, печатается в журнал)")
    ap.add_argument("--donors", default=None, help="input другой части с клипами для вставок проверки «только "
                    "прошлое» (по умолчанию data/asd/dev/input, для --split dev - test)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    out = a.out or os.path.join("runs", time.strftime("%Y%m%d-%H%M%S"))
    os.makedirs(out, exist_ok=True)
    fh = open(os.path.join(out, "log.txt"), "w", encoding="utf-8")
    image = a.image
    if os.path.isfile(image):
        gb = os.path.getsize(image) / 1e9
        log(fh, f"размер {image}: {gb:.2f} ГБ" + ("  - БОЛЬШЕ 3 ГБ, такой образ не примем" if gb > 3.0 else ""))
        log(fh, "docker load", image)
        p = subprocess.run(f"gunzip -c '{image}' | docker load" if image.endswith(".gz") else ["docker", "load", "-i", image],
                           shell=image.endswith(".gz"), stdout=subprocess.PIPE, text=True)
        if p.returncode:
            log(fh, "НЕ ЗАГРУЗИЛСЯ ОБРАЗ / image load failed")
            return 2
        image = IMAGE
    arch = subprocess.run(["docker", "image", "inspect", "-f", "{{.Architecture}}", image], stdout=subprocess.PIPE,
                          text=True).stdout.strip()
    if not arch:
        log(fh, f"НЕТ ОБРАЗА / image not found: {image}. Загрузите: docker load -i solution.tar.gz "
                f"(образ должен называться {IMAGE})")
        return 2
    log(fh, f"image {image}, architecture {arch}, this machine {platform.machine()}")
    if arch != "arm64":
        log(fh, "ВНИМАНИЕ: образ не arm64 - на нашем Pi 5 он не запустится. Сдавать нужно linux/arm64.")

    if a.seed is None:
        a.seed = random.SystemRandom().randrange(1 << 30)
    log(fh, f"seed проверки «только прошлое»: {a.seed}")
    speed = {}
    for task in [t for t in a.tasks.split(",") if t]:
        calls, cpus, mem, limit_fn = TASKS[task]
        base = os.path.join(a.data, task, a.split)
        inp = os.path.join(base, "input")
        if not os.path.isdir(inp):
            log(fh, f"[{task}] нет {inp} - пропуск")
            continue
        meta = json.load(open(os.path.join(inp, "meta.json")))
        if task == "asd" and not all(os.path.exists(os.path.join(inp, "clips", c + ".mp4")) for c in meta["clips"]):
            log(fh, f"[{task}] нет клипов в {inp}/clips - сначала соберите их: python tools/prepare_asd.py {base}")
            speed[task] = None
            continue
        meta["hailo"] = a.hailo
        limit = limit_fn(meta) + STARTUP_S
        if task == "asd":
            donors = a.donors or os.path.join(a.data, "asd", "test" if a.split == "dev" else "dev", "input")
            dm = os.path.join(donors, "meta.json")
            if not (os.path.exists(dm) and all(os.path.exists(os.path.join(donors, "clips", c + ".mp4"))
                                               for c in json.load(open(dm))["clips"])):
                log(fh, f"[{task}] для проверки «только прошлое» нужны клипы другой части: соберите их - "
                        f"python tools/prepare_asd.py {os.path.dirname(donors)}")
                speed[task] = None
                continue
            log(fh, f"[{task}] перекодирую клипы (обычный прогон и проверка «только прошлое»)...")
            asd_main = os.path.join(out, "asd_input", "main")
            asd_cut = os.path.join(out, "asd_input", "causal")
            shutil.rmtree(os.path.join(out, "asd_input"), ignore_errors=True)
            asd_input(inp, asd_main, a.seed)
            cut = asd_input(inp, asd_cut, a.seed, donors=donors)
        worst_ratio, done = 0.0, True
        for fname, extra in calls:
            name = fname.rsplit(".", 1)[0]
            worst = None
            for rep in range(a.repeat):
                rd = os.path.join(out, f"rep{rep}")
                os.makedirs(rd, exist_ok=True)
                run_in = asd_main if task == "asd" else inp
                if task == "asd" and "v" in extra:          # вариант «только видео»: звука во входе нет вовсе
                    run_in = video_only_copy(asd_main, os.path.join(out, "asd_input", "main_v"))
                code, sec, tail = docker_run(image, task, run_in, rd, fname, extra, cpus, mem, a.hailo)
                if code == 3:
                    log(fh, f"[{task}] {fname}: не сделано (код 3)")
                    done = False
                    break
                if code != 0 or not os.path.exists(os.path.join(rd, fname)):
                    log(fh, f"[{task}] {fname}: ОШИБКА запуска, код {code}\n{tail}")
                    done = False
                    break
                jpath = os.path.join(rd, name + ".json")
                margs = [task, os.path.join(base, LABELS[task]), os.path.join(rd, fname), "--json", jpath]
                if task == "asd" and "v" in extra:
                    margs.append("--video-only")
                if metrics.main(margs) != 0:
                    done = False
                    break
                res = json.load(open(jpath))
                ratio = sec / limit
                log(fh, f"[{task}] {fname} прогон {rep + 1}: {sec:.1f} с из {limit:.1f} (x{ratio:.2f}), "
                        f"баллы {res['task_points']:.2f}")
                if worst is None or res["task_points"] < worst[0]:
                    worst = (res["task_points"], jpath, os.path.join(rd, fname))
                worst_ratio = max(worst_ratio, ratio)
            if not done:
                break
            shutil.copy(worst[1], os.path.join(out, name + ".json"))
            shutil.copy(worst[2], os.path.join(out, fname))
            if task == "asd":
                tmp = os.path.join(out, f"causal_{name}")
                shutil.rmtree(tmp, ignore_errors=True)
                os.makedirs(tmp)
                cut_in = video_only_copy(asd_cut, os.path.join(out, "asd_input", "causal_v")) if "v" in extra \
                    else asd_cut
                code, sec, tail = docker_run(image, task, cut_in, tmp, fname, extra, cpus, mem, a.hailo)
                share, n = compare_causal(os.path.join(out, fname), os.path.join(tmp, fname), cut) if code == 0 else (0.0, 0)
                ok = share >= 0.99
                log(fh, f"[{task}] {fname} проверка «только прошлое»: совпало {share:.3f} из {n} строк - "
                        f"{'OK' if ok else 'НЕ ПРОЙДЕНА: решения зависят от будущих кадров, задача не засчитана'}")
                if not ok:
                    os.remove(os.path.join(out, name + ".json"))
                    done = False
                    break
        if task == "asd":
            speed["asd"] = worst_ratio if done else None
        else:
            speed[task] = worst_ratio if done else None
        if done and worst_ratio > 2.0:
            log(fh, f"[{task}] время больше ограничения вдвое - задача не засчитана")
            for fname, _ in calls:
                p = os.path.join(out, fname.rsplit(".", 1)[0] + ".json")
                if os.path.exists(p):
                    os.remove(p)
    json.dump(speed, open(os.path.join(out, "speed.json"), "w"), indent=1)
    r = score.score(out)
    json.dump(r, open(os.path.join(out, "score.json"), "w"), ensure_ascii=False, indent=1)
    log(fh, json.dumps(r, ensure_ascii=False, indent=1))
    log(fh, f"Итог без отчёта: {r['total']} (отчёт добавляет до 5). Папка: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

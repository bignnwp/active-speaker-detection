#!/usr/bin/env python3
"""Скачать видео для задачи «кто говорит» и собрать клипы (dev и test) «как с камеры робота".

  python tools/prepare_asd.py data/asd/dev
  python tools/prepare_asd.py data/asd/test

Видео фильмов AVA-ActiveSpeaker мы не раздаем (у них нет открытой лицензии): этот скрипт берет нужные 4-минутные
отрезки с публичного хранилища AVA (s3.amazonaws.com/ava-dataset) и превращает их в клипы ровно так же, как мы
готовили свою копию: разметка (faces.csv, input/faces.csv) уже лежит в архиве и от вас не зависит.

Нужно: Python 3.9+, numpy, opencv-python, ffmpeg и ffprobe в PATH, около 1 ГБ места и интернет (качает ~300 МБ;
скорость хранилища бывает низкой - скрипт повторяет попытки и продолжает с места остановки, запускайте снова).

Что делает для каждой строки <split>/manifest.tsv (фильм, с какой секунды, сколько секунд):
 1. качает отрезок без перекодирования (ffmpeg -ss -t -c copy) в <split>/raw/;
 2. находит точное время первого кадра (отрезок начинается с ключевого кадра до запрошенного момента);
 3. режет на клипы по 24 с, пропускает через камеру робота (build/robot_camera.py, профиль candidate) и пишет
    input/clips/<clip>.mp4 и .wav. Проверка: в конце сверяет список клипов с input/meta.json.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "build"))
URL = "https://s3.amazonaws.com/ava-dataset/trainval/"


def probe(args):
    return subprocess.run(["./ffprobe.exe", "-v", "error"] + args, capture_output=True, text=True).stdout.strip()


def good(path, need):
    if not os.path.exists(path):
        return False
    d = probe(["-show_entries", "format=duration", "-of", "csv=p=0", path])
    a = probe(["-select_streams", "a", "-show_entries", "stream=index", "-of", "csv=p=0", path])
    try:
        return bool(a) and float(d) >= need - 2
    except ValueError:
        return False


def fetch(film, start, dur, out):
    for attempt in range(1, 6):
        if good(out, dur):
            return True
        print(f"  качаю {film} {start}-{start + dur} с (попытка {attempt})", flush=True)
        subprocess.run(["./ffmpeg.exe", "-loglevel", "error", "-y", "-ss", str(start), "-t", str(dur), "-i", URL + film,
                        "-c", "copy", out + ".part.mkv"])
        if good(out + ".part.mkv", dur):
            os.replace(out + ".part.mkv", out)
    return good(out, dur)


def keyframe_before(film, start):
    for _ in range(5):
        out = probe(["-select_streams", "v", "-read_intervals", f"{start - 20}%{start + 1}", "-show_entries",
                     "packet=pts_time,flags", "-of", "csv=p=0", URL + film])
        ks = [float(l.split(",")[0]) for l in out.splitlines() if "K" in l.split(",")[-1]
              and float(l.split(",")[0]) <= start + 1e-4]
        if ks:
            return ks[-1]
    return None


def main(split_dir, profile="candidate", salt="public"):
    import make_asd
    man = [l.rstrip("\n").split("\t") for l in open(os.path.join(split_dir, "manifest.tsv")) if l.strip()
           and not l.startswith("#")]
    raw = os.path.join(split_dir, "raw")
    os.makedirs(raw, exist_ok=True)
    listing = []
    for film, labels, start, dur, *fixed in man:            # fixed: окно без полос "x0,y0,x1,y1" и fps фильма
        start, dur = float(start), float(dur)
        out = os.path.join(raw, film.split(".")[0] + ".mkv")
        if not fetch(film, start, dur, out):
            sys.exit(f"не скачался {film}: запустите скрипт еще раз позже")
        kf = keyframe_before(film, start)
        if kf is None:
            sys.exit(f"не удалось узнать ключевой кадр {film}: запустите скрипт еще раз позже")
        vstart = probe(["-select_streams", "v", "-show_entries", "stream=start_time", "-of", "csv=p=0", out])
        listing.append("\t".join([out, os.path.join(split_dir, labels), f"{kf:.6f}", f"{dur:.0f}", vstart]
                                 + (fixed + ["", ""])[:2]))
    meta_path = os.path.join(split_dir, "input", "meta.json")
    init = not os.path.exists(meta_path)          # первая сборка (у нас): разметки еще нет - пишем ее
    expected = None if init else json.load(open(meta_path))
    tmp = tempfile.mkdtemp(dir=split_dir, prefix=".build_")    # тот же диск: перенос без копии; при сбое не удаляем
    if True:
        lst = os.path.join(tmp, "list.tsv")
        open(lst, "w").write("\n".join(listing) + "\n")
        make_asd.build(profile, salt, tmp, lst)
        got = json.load(open(os.path.join(tmp, "input", "meta.json")))
        os.makedirs(os.path.join(split_dir, "input", "clips"), exist_ok=True)
        if init:
            for f in ("faces.csv", os.path.join("input", "faces.csv"), os.path.join("input", "meta.json")):
                shutil.copy(os.path.join(tmp, f), os.path.join(split_dir, f))
            expected = got
        if sorted(got["clips"]) != sorted(expected["clips"]):
            sys.exit("клипы не совпали с input/meta.json - напишите нам, приложите вывод скрипта")
        os.makedirs(os.path.join(split_dir, "input", "clips"), exist_ok=True)
        for f in os.listdir(os.path.join(tmp, "input", "clips")):
            shutil.move(os.path.join(tmp, "input", "clips", f), os.path.join(split_dir, "input", "clips", f))
        a = open(os.path.join(tmp, "faces.csv")).read()
        b = open(os.path.join(split_dir, "faces.csv")).read()
        print("разметка совпала" if a == b else "ВНИМАНИЕ: разметка отличается от архива - напишите нам")
    shutil.rmtree(tmp, ignore_errors=True)
    print("готово:", len(expected["clips"]), "клипов в", os.path.join(split_dir, "input", "clips"))


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print(__doc__)
        sys.exit(0 if len(sys.argv) > 1 else 2)
    # для сборки у нас: prepare_asd.py <папка> [профиль соль]; кандидату нужны только значения по умолчанию
    main(*sys.argv[1:4])

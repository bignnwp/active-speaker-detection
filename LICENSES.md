# Лицензии и авторы данных

Открытые части задания (`data/*/dev`, `data/*/test`) собраны из наборов ниже. Мы изменили каждый снимок или клип:
обрезали до кадра 640×480 (тетрадь — 1280×960), добавили искажения камеры робота (`build/robot_camera.py`),
переименовали файлы случайными именами и пересчитали разметку под новый кадр. Где лицензия требует
«распространять на тех же условиях» (ShareAlike), изменённые снимки распространяются на тех же условиях.

Используя эти данные, соблюдайте лицензии исходных наборов. Использовать их для своего решения задания можно; если
переносите модель в продукт — проверьте лицензии весов и данных, на которых учили (это часть отчёта, README §5).

| задача | набор | авторы | лицензия | что взято, что изменено |
|---|---|---|---|---|
| кто говорит | AVA-ActiveSpeaker (разметка) | Roth et al., Google, 2019 | CC BY 4.0 | разметка лиц и «говорит» для 24 фильмов обучающей части; рамки пересчитаны под кадр робота. **Видео не распространяем**: `tools/prepare_asd.py` качает их из хранилища AVA (s3.amazonaws.com/ava-dataset) у вас |
| возраст | FairFace | Kärkkäinen, Joo, 2021 | CC BY 4.0 | снимки лиц из train (dev) и val (test), уменьшены и искажены; интервалы возраста сведены в 3 класса |
| настроение | CREMA-D | Cao, Cooper, Keutmann, Gur, Nenkova, Verma, 2014 | Open Database License (база) / Database Contents License (содержимое) | один кадр из середины ролика, лицо вырезано и искажено; метки — голосование зрителей «лицо без звука» |
| жесты | HaGRIDv2 | Kapitanov, Kvanchiani, Nagaev, Kraynov, Makhliarchuk, 2024 | лицензия HaGRID (по смыслу CC BY-SA 4.0: указание авторства, те же условия) — текст в репозитории hukenovs/hagrid | снимки 512 px из проверочной части, окно вокруг руки, искажения камеры |
| поза | COCO 2017 (val) | Lin et al., 2014; снимки — авторы Flickr | разметка — CC BY 4.0; снимки — только с лицензиями COCO 4 (CC BY 2.0), 5 (CC BY-SA 2.0), 7 (без известных ограничений), 8 (работа правительства США) | кадр обрезан и искажён, точки пересчитаны; список исходных снимков — `data/pose/*/sources.csv` |
| тетрадь | синтетика | CrazyBots | CC BY 4.0 | листы нарисованы программой; цифры — рукописные шрифты Google Fonts под SIL Open Font License 1.1 (Caveat, Patrick Hand, Kalam, Indie Flower, Gochi Hand, Handlee, Architects Daughter, Shadows Into Light) |
| научи и узнай | CORe50 | Lomonaco, Maltoni, 2017 | CC BY 4.0 | кадры 350 px, увеличены до 640×480 и пропущены через искажения камеры; номера предметов скрыты метками `itemNN` |
| чтение по губам | GRID audiovisual corpus | Cooke, Barker, Cunningham, Shao, 2006 | CC BY 4.0 | видео дикторов без звука, кадр 640×480, искажения камеры |

Скрипты и тексты задания (`tools/`, `build/`, `*.md`) — CrazyBots, можно использовать для выполнения задания.

---

**English.** Open parts are derived from: AVA-ActiveSpeaker labels (CC BY 4.0; videos are not redistributed,
`tools/prepare_asd.py` downloads them from the AVA bucket), FairFace (CC BY 4.0), CREMA-D (ODbL / DbCL), HaGRIDv2
(HaGRID license, attribution + share-alike), COCO 2017 val (annotations CC BY 4.0; only images under COCO licenses
4, 5, 7, 8), synthetic notebook sheets drawn with SIL OFL fonts, CORe50 (CC BY 4.0), GRID corpus (CC BY 4.0). Every
image/clip was cropped, degraded by the robot camera model, renamed and relabelled; share-alike material stays under
the same terms. Respect the original licenses.

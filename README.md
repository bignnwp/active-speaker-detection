# Active Speaker Detection (ASD)

Экспериментальная система определения говорящего по аудио- и видеоданным.

## Архитектура

- **Audio branch:** band RMS, MFCC, Delta MFCC, Delta-Delta MFCC.
- **Visual branch:** HOG-признаки области рта, геометрия лица и временные изменения.
- **Fusion:** объединение вероятностей аудио- и визуальных моделей через Logistic Regression.

## Результаты

Оценка на отложенной выборке из 24 клипов:

| Модель | Precision | Recall | F1 |
|---|---:|---:|---:|
| Audio | 0.4173 | 0.7514 | 0.5366 |
| Visual | 0.3837 | 0.5546 | 0.4536 |
| Audio + Visual (OOF) | **0.4413** | **0.7650** | **0.5597** |

Fusion улучшила F1 на 0.0231 относительно аудиомодели.

## Основные скрипты

| Скрипт | Назначение |
|---|---|
| `build_visual_dataset.py` | Извлечение визуальных признаков |
| `train_visual_model.py` | Обучение визуальной модели |
| `build_audio_predictions.py` | Извлечение аудиопризнаков и предсказания |
| `train_fusion_oof.py` | Обучение и оценка OOF fusion |
| `analyze_clip_errors.py` | Анализ ошибок по клипам |
| `inspect_selected_errors.py` | Анализ выбранных ошибок |

## Установка

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Запуск эксперимента
python build_visual_dataset.py
python train_visual_model.py
python build_audio_predictions.py
python train_fusion_oof.py
python analyze_clip_errors.py
python inspect_selected_errors.py


Данные должны находиться в data/asd/dev/. Исходные видео и аудиофайлы в репозиторий не включаются.
## Артефакты
Результаты сохраняются в data/asd/dev/:
- visual_dataset.npz
- audio_predictions.npz
- visual_predictions.npz
- fusion_oof_predictions.npz
- clip_error_analysis.csv
- selected_clip_errors.csv
## Ограничения
- Оценка fusion выполнена на одном отложенном разбиении: 24 тестовых клипа.
- Визуальная модель использует базовые HOG-признаки, а не полноценную модель распознавания артикуляции.
- Движение рта не всегда означает речь.
- Система является исследовательским прототипом, а не готовым промышленным решением.
## Воспроизводимость
Для основного эксперимента используется разбиение по клипам с seed=42. OOF-предсказания базовых моделей формируются с помощью GroupKFold по идентификаторам клипов.

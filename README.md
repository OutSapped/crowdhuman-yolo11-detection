# Детекция людей в толпе (CrowdHuman + YOLO11n)

Практическая работа № 1 (тема 5) по дисциплине «Прикладной искусственный интеллект».
Задача: сформировать и проанализировать выборку из 5 000 изображений датасета CrowdHuman, подготовить разметку и обучить детектор находить всех людей на изображениях толпы, включая частично перекрытых и плохо видимых.

## Исходный датасет

- Официальная страница: https://crowdhuman.org (Shao et al., 2018, `arXiv:1805.00123`).
- Зеркало для воспроизводимой загрузки пакета `train01` и разметки `annotation_train.odgt`: Hugging Face ([`sshao0516/CrowdHuman`](https://huggingface.co/datasets/sshao0516/CrowdHuman)).
- Сформированная выборка: 5 000 изображений (0 битых файлов), 100 206 валидных боксов класса `person` (`fbox`, исключены теги `mask` — 19 815 объектов, а также записи с `extra.ignore == 1`; всего отфильтровано 22 956 из 123 162 объектов `gtboxes`).
- Средняя плотность: 20.04 человека на кадр (медиана 14.0, максимум 295), средний коэффициент видимости `vbox / fbox` — 0.682 (29.0% объектов имеют видимость ниже 0.5).
- Разбиение (`seed=42`, 80/10/10): `train` — 4 000 изображений (79 748 боксов), `val` — 500 изображений (9 874 бокса), `test` — 500 изображений (10 584 бокса).

![Распределения плотности толпы и коэффициента видимости](results/eda_distributions.png)

## Структура репозитория

- `configs/data.yaml` — конфигурация датасета в формате YOLO.
- `src/prepare_crowdhuman.py` — загрузка `train01`, первичный анализ (EDA), конвертация `.odgt` в YOLO и разбиение выборки.
- `src/train_and_eval.py` — обучение `yolo11n.pt` (20 эпох, `imgsz=640`, `batch=16`, `seed=42`, GPU Tesla T4, длительность 0.584 ч), оценка на `val` и `test`.
- `results/` — график EDA (`eda_distributions.png`), журнал обучения по эпохам (`results.csv`) и примеры предсказаний на тестовой выборке (`val_batch0_pred.jpg`–`val_batch2_pred.jpg`).

## Запуск

```bash
pip install -r requirements.txt
python src/prepare_crowdhuman.py
python src/train_and_eval.py
```

## Модель и протокол оценки

- Архитектура: одностадийный детектор `YOLO11n` (Ultralytics, предобучение на COCO), дообучение на 1 классе (`person`, боксы полного силуэта `fbox`).
- Выбор весов: лучший checkpoint `best.pt` выбирается по валидационной выборке (`val`), а тестовая выборка (`test`, 500 изображений, 10 584 бокса) используется только для итоговой оценки.
- Ограничения: оценка выполнена при разрешении входа `640 × 640` и одном фиксированном `seed=42`; в режиме `fbox` при сильных перекрытиях в плотной толпе рамки соседних людей могут накладываться друг на друга.

## Метрики качества (YOLO11n, 20 эпох, imgsz=640)

| Выборка | Изображений | Боксов `person` | Precision | Recall | mAP@50 | mAP@50-95 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `val` | 500 | 9 874 | 0.846 | 0.704 | 0.813 | 0.495 |
| `test` | 500 | 10 584 | 0.8373 | 0.6914 | 0.8069 | 0.4904 |

![Примеры предсказаний YOLO11n на тестовой выборке](results/val_batch0_pred.jpg)

## Веса модели

Обученные веса `best.pt` (5.23 MB по интерфейсу GitHub Releases, fused `YOLO11n`, 101 слой, 2 597 051 параметр, 6.4 GFLOPs) опубликованы в релизе `v1.0`: https://github.com/OutSapped/crowdhuman-yolo11-detection/releases/tag/v1.0

## Методические источники

- Shao S., Zhao Z., Li B. et al. CrowdHuman: A Benchmark for Detecting Human in a Crowd // arXiv preprint arXiv:1805.00123. — 2018.
- Jocher, G. Ultralytics YOLO11 / G. Jocher, J. Qiu. — 2024. — URL: https://github.com/ultralytics/ultralytics (дата обращения: 25.12.2026). — Текст : электронный.
- Lin T.-Y., Maire M., Belongie S. et al. Microsoft COCO: Common Objects in Context // ECCV. — 2014. — P. 740–755.
- Padilla R., Passos W. L., Dias T. L. B. et al. A Comparative Analysis of Object Detection Metrics with a Companion Open-Source Toolkit // Electronics. — 2021. — Vol. 10, № 3. — Art. 279.

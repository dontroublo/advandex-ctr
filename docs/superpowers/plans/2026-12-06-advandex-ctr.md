# Advandex CTR — план выполнения

> Исполнение: в этой сессии, по одному разделу шаблона за ход. После каждого раздела: прогон, коммит, пуш, ожидание «дальше».

**Цель:** заполнить разделы 0–12 в `ad_click_ctr.ipynb` так, чтобы Restart & Run All проходил на платформе.
**Архитектура:** один пайплайн sklearn принимает сырые строки (генерация признаков → `ColumnTransformer` из трёх веток → модель). Калибровка — isotonic на отдельной calib-выборке.
**Стек:** pandas, numpy, matplotlib, seaborn, scikit-learn, joblib.
**Спецификация:** `docs/superpowers/specs/2026-12-06-advandex-ctr-design.md`

## Общие ограничения

- Только готовые классы sklearn, свои трансформеры не пишем (решение пользователя). Ориентир — sklearn 1.6.1; версию на платформе проверим при сдаче.
- `RANDOM_SEED = 42` передаётся во все `random_state`.
- Тест (`X_test`, `y_test`) не используется до раздела 8.
- Текст шаблона не меняем. Ячейки кода и выводов добавляем только внутри разделов.
- Коммиты: `feat|fix|docs: <по-русски> (раздел N)`, без строк соавторства.

## Проверка каждого раздела

```bash
.venv/bin/python -c "import nbformat, nbclient; nb = nbformat.read('ad_click_ctr.ipynb', 4); nbclient.NotebookClient(nb, timeout=3600, kernel_name='python3').execute(); nbformat.write(nb, 'ad_click_ctr.ipynb')"
```

Ожидаемый результат: нет исключений, а в выводах нет `Warning`, который означал бы ошибку.

## Имена, которые разделы передают друг другу

| Раздел | Создаёт |
|---|---|
| 1 | `RANDOM_SEED`, `DATA_PATH`, `df` |
| 2 | `DROP_COLS` (`id`, `device_ip`, `device_id`, `hour`), `add_time_features(data: pd.DataFrame) -> pd.DataFrame`, `NUM_COLS`, `OHE_COLS`, `TE_COLS`, `TARGET = 'click'` |
| 3 | `X_train, y_train` (32 000), `X_calib, y_calib` (8 000), `X_test, y_test` (10 000), `cv = StratifiedKFold(5, shuffle=True, random_state=RANDOM_SEED)` |
| 4 | `build_preprocessor(num_cols, ohe_cols, te_cols) -> Pipeline` (шаги `features` → `columns` → `variance`; в ветке `te` — `TargetEncoder(smooth=20, cv=5)`) |
| 5 | `SELECTED_FEATURES: list[str]` (исходные столбцы после генерации времени) |
| 6 | `make_model(estimator, features) -> Pipeline`, `cv_results` таблица |
| 7 | `grid_logreg`, `grid_svc`, `top10` |
| 8 | `final_model` (обученный пайплайн), `final_name` |
| 9 | `calibrated_model`, `ece(y, p, n_bins=10)`, `mce(y, p, n_bins=10)` |
| 12 | `preprocessor.joblib`, `calibrated_model.joblib`, `selected_features.joblib` (в папке проекта, без `os` и `json`) |

## Задачи

- [x] **Раздел 0–1.** Название проекта; импорты всего стека; `requirements.txt` из `__version__`; настройки отображения; `RANDOM_SEED`; загрузка по локальному пути (перед сдачей заменить на `/datasets/...`); проверки выводом на экран, без assert.
- [x] **Раздел 2.** EDA 2.1–2.8 по спецификации. Связи с таргетом считаем только на `train_eda`, полученном тем же `train_test_split`, что и в разделе 3.
- [x] **Раздел 3.** Двойное стратифицированное разбиение. Проверка: доли кликов совпадают до 0,005; `X_train.index` ⊂ индекса `train_eda`.
- [x] **Раздел 4.** Препроцессор на классах sklearn. Проверка: после `fit` на train нет NaN; кодировщик на train даёт OOF-значения, отличные от `transform`.
- [x] **Раздел 5.** Фильтр Спирмена + выбор k по CV (k = 20); `VarianceThreshold(0.001)`; обёртка `RFECV` из sklearn; итог `SELECTED_FEATURES` — 15 признаков.
- [x] **Раздел 6.** Dummy / LogReg / SVC на `cv`; SVC на полном train (~47 с на 5 фолдов).
- [x] **Раздел 7.** GridSearchCV: LogReg C × class_weight × smooth (24), SVC C × class_weight (6); лучший LogReg C=0.1, smooth=10, PR-AUC 0,431; SVC на подвыборке 10 000 строк (на платформе полный train шёл слишком долго): C=0.1 balanced 0,414.
- [x] **Раздел 8.** LogReg, SVC и Dummy на train; тест: LogReg PR-AUC 0,408, Brier 0,124; веса с оговорками про шкалы.
- [x] **Раздел 9.** Кривые; сигмоида для SVC; isotonic через `FrozenEstimator` на calib; Brier, ECE, MCE. LogReg уже откалибрована (ECE 0,008 → 0,011), SVC: Brier 0,203 → 0,124.
- [x] **Раздел 10.** Таблица до/после (Dummy, LogReg, SVC; Brier, ECE, MCE, Log Loss, PR-AUC) + вывод.
- [x] **Раздел 11.** Характеристики Dummy и финальной модели, метрики до/после калибровки, топ-5 признаков, ответы на 4 вопроса, 5 рекомендаций.
- [x] **Раздел 12.** Сохранение трёх .joblib, загрузка, `np.allclose` на тесте и на новых строках (неизвестный сайт, пропуски).
- [x] **Финал.** Путь `/datasets/...`, README, `%pip install scikit-learn==1.6.1` первой ячейкой; Run All на платформе прошёл, проект отправлен на ревью 2026-12-06.

## Что проверить при ревью

1. Платформа: на ней стоит sklearn с `TargetEncoder` (≥ 1.3) и `FrozenEstimator` (≥ 1.6), иначе ноутбук упадёт.
2. Утечка: target-кодировщик на train использует OOF, иначе CV PR-AUC завышен.
3. Неизвестная категория в тесте или в новых данных: кодировщик возвращает общий CTR, OHE — нули.
4. Новые данные без столбцов `id`, `device_ip`, `device_id`: удаление выполняется с `errors='ignore'`.
5. Перезапуск: результаты воспроизводимы при повторном Run All (один и тот же `RANDOM_SEED`).

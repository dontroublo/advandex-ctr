# Advandex CTR — план выполнения

> Исполнение: в этой сессии, по одному разделу шаблона за ход. После каждого раздела: прогон, коммит, пуш, ожидание «дальше».

**Цель:** заполнить разделы 0–12 в `ad_click_ctr.ipynb` так, чтобы Restart & Run All проходил на sklearn 0.24.1.
**Архитектура:** один пайплайн sklearn принимает сырые строки (генерация признаков → `ColumnTransformer` из трёх веток → модель). Калибровка — isotonic на отдельной calib-выборке.
**Стек:** pandas, numpy, matplotlib, seaborn, scikit-learn, joblib.
**Спецификация:** `docs/superpowers/specs/2026-12-06-advandex-ctr-design.md`

## Общие ограничения

- Код совместим с sklearn 0.24.1 и 1.6.1. Не используем `TargetEncoder`, `FrozenEstimator`, `get_feature_names_out`, `sparse_output`, `set_output`.
- `RANDOM_SEED = 42` передаётся во все `random_state`.
- Тест (`X_test`, `y_test`) не используется до раздела 8.
- Текст шаблона не меняем. Ячейки кода и выводов добавляем только внутри разделов.
- Коммиты: `feat|fix|docs: <по-русски> (раздел N)`, без строк соавторства.

## Проверка каждого раздела

```bash
.venv/bin/python -c "import nbformat, nbclient; nb = nbformat.read('ad_click_ctr.ipynb', 4); nbclient.NotebookClient(nb, timeout=3600, kernel_name='python3').execute(); nbformat.write(nb, 'ad_click_ctr.ipynb')"
```

Запуск в Anaconda: та же команда через `/Users/dancho/opt/anaconda3/bin/python`, но запись в копию в scratchpad. Ожидаемый результат: нет исключений, а в выводах нет `Warning`, который означал бы ошибку.

## Имена, которые разделы передают друг другу

| Раздел | Создаёт |
|---|---|
| 1 | `RANDOM_SEED`, `DATA_PATH`, `df` |
| 2 | `DROP_COLS` (`id`, `device_ip`, `device_id`, `hour`), `add_time_features(data: pd.DataFrame) -> pd.DataFrame`, `NUM_COLS`, `OHE_COLS`, `TE_COLS`, `TARGET = 'click'` |
| 3 | `X_train, y_train` (32 000), `X_calib, y_calib` (8 000), `X_test, y_test` (10 000), `cv = StratifiedKFold(5, shuffle=True, random_state=RANDOM_SEED)` |
| 4 | `QuantileClipper(lower=0.01, upper=0.99)`, `SmoothedTargetEncoder(smoothing=20, n_folds=5, random_state=RANDOM_SEED)` (OOF в `fit_transform`), `build_preprocessor(num_cols, ohe_cols, te_cols) -> Pipeline` (шаги `features` → `columns` → `variance`) |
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
- [ ] **Раздел 4.** Два трансформера и препроцессор. Проверка: после `fit` на train нет NaN; кодировщик на train даёт OOF-значения, отличные от `transform`.
- [ ] **Раздел 5.** Фильтр Спирмена + выбор k по CV; `VarianceThreshold(0.001)`; жадное обратное удаление; итог `SELECTED_FEATURES`.
- [ ] **Раздел 6.** Dummy / LogReg / SVC на `cv`; замер времени SVC через `%%time`, при > 120 с обучаем на подвыборке.
- [ ] **Раздел 7.** GridSearchCV с сетками из спецификации; топ-10.
- [ ] **Раздел 8.** Обучение на train; на тесте PR-AUC, Brier, Log Loss; веса.
- [ ] **Раздел 9.** Кривые; сигмоида для SVC; isotonic `cv='prefit'` на calib; Brier, ECE, MCE.
- [ ] **Раздел 10.** Таблица до/после + вывод.
- [ ] **Раздел 11.** Итоговая таблица, выводы, рекомендации.
- [ ] **Раздел 12.** Сохранение, загрузка, `np.allclose` предсказаний.
- [ ] **Финал.** Прогон в Anaconda, README для портфолио.

## Что проверить при ревью

1. Платформа: ноутбук не падает на sklearn 0.24.1 (запуск в Anaconda 0.24.2).
2. Утечка: target-кодировщик на train использует OOF, иначе CV PR-AUC завышен.
3. Неизвестная категория в тесте или в новых данных: кодировщик возвращает общий CTR, OHE — нули.
4. Новые данные без столбцов `id`, `device_ip`, `device_id`: удаление выполняется с `errors='ignore'`.
5. Перезапуск: результаты воспроизводимы при повторном Run All (один и тот же `RANDOM_SEED`).

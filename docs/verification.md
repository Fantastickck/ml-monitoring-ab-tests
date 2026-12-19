# Проверка работы

1. Запустить стенд по README и проверить контейнеры.

   ```bash
   docker compose ps
   ```

2. В Airflow включить `retraining_pipeline`, нажать Trigger DAG и открыть Graph.
   В логе `check_drift` ожидается PSI около 11,50. Все семь задач должны
   завершиться успешно.
3. В MLflow открыть эксперимент `automl` и сравнить F1 четырёх алгоритмов.
   В Models / `digit-parity` проверить версии и стадии.
4. Во время A/B-теста можно посмотреть распределение трафика и изменить долю B.

   ```bash
   curl http://localhost:8000/experiment
   curl -X POST http://localhost:8000/traffic \
     -H 'Content-Type: application/json' -d '{"traffic_b": 40}'
   ```

   Начальная доля 50% (`ML_TRAFFIC_B=50` в `.env`). В контрольном прогоне
   для показа динамической настройки изменили её на 40%.
   После завершения эксперимента `/traffic` возвращает 409.
5. Посмотреть результат задачи `evaluate_ab` и сохранённые отчёты.

   ```bash
   docker compose exec airflow ls /app/work/reports
   docker compose exec airflow cat "/app/work/reports/<experiment_id>.json"
   ```

   Подставить ID из имени файла. JSON содержит метрики и решение. CSV содержит
   входные признаки, версии, прогнозы и фактические ответы.

   Те же данные доступны в браузере через Flask:

   - `GET /experiments/<experiment_id>` возвращает версии, долю B и число заявок.
   - `GET /experiments/<experiment_id>/report` возвращает метрики и решение.
   - `GET /requests/<request_id>` возвращает запись прогноза по ID из CSV.
6. Если кандидат продвинут, запустить DAG снова. При тех же данных ожидается
   PSI = 0, задачи после `drift_exceeded` переходят в `skipped`.

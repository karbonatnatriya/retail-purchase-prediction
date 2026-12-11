# СРО №2 — прогноз повторной покупки клиентов (UCI Online Retail)

Продолжение СРО №1. Задача: по истории покупок до даты среза предсказать, купит ли клиент в следующие 60 дней.

## Состав
| Файл | Назначение |
|---|---|
| `sro2_online_retail.ipynb` | Основной ноутбук (Colab: Runtime → Run all). Данные скачиваются с UCI; если сайт недоступен, положите `customer_data.csv` рядом или задайте `RETAIL_CSV`. |
| `retail_ml.py` | Общий код: очистка, признаки, метрики, PSI, скоринг (создаётся первой ячейкой ноутбука) |
| `app.py` | Дашборд Streamlit |
| `score_batch.py` | Пакетный скоринг из командной строки |
| `artifacts/` | Модель, метрики, таблицы сравнения (создаёт ноутбук) |
| `demo/` | Пример входа и результата скоринга |
| `figures/` | Рисунки для отчёта |

## Быстрый старт
```bash
pip install -r requirements.txt
streamlit run app.py
python score_batch.py --input demo/sample_transactions.csv --date 2011-12-10 --output demo/sample_scored.csv
```

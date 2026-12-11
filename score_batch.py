"""Пакетный скоринг клиентов.

Пример:
    python score_batch.py --input demo/sample_transactions.csv --date 2011-12-10 --output demo/sample_scored.csv

Вход  — CSV с транзакциями в формате UCI Online Retail (InvoiceNo, StockCode, Description,
        Quantity, InvoiceDate, UnitPrice, CustomerID, Country).
Выход — CSV: клиент, давность, частота, сумма, вероятность покупки в ближайшие 60 дней, сегмент.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd

import retail_ml as R


def main() -> None:
    parser = argparse.ArgumentParser(description="Пакетный скоринг клиентов по истории транзакций")
    parser.add_argument("--input", required=True, help="CSV с транзакциями")
    parser.add_argument("--date", required=True, help="Дата среза YYYY-MM-DD (история берётся строго до неё)")
    parser.add_argument("--output", default="scored_customers.csv", help="Куда сохранить результат")
    parser.add_argument("--model", default="artifacts/model_bundle.joblib", help="Файл с обученной моделью")
    parser.add_argument("--encoding", default="ISO-8859-1", help="Кодировка входного CSV")
    args = parser.parse_args()

    for p in (args.input, args.model):
        if not Path(p).exists():
            raise SystemExit(f"Файл не найден: {p}")

    raw = pd.read_csv(args.input, encoding=args.encoding)
    required = {"InvoiceNo", "StockCode", "Quantity", "InvoiceDate", "UnitPrice", "CustomerID", "Country"}
    missing = required - set(raw.columns)
    if missing:
        raise SystemExit(f"Во входном файле нет столбцов: {sorted(missing)}")

    bundle = joblib.load(args.model)
    scored = R.score_customers(bundle, raw, args.date)
    scored.to_csv(args.output, index=False)
    print(f"Оценено клиентов: {len(scored)}; результат: {args.output}")
    print(scored["segment"].value_counts().to_string())


if __name__ == "__main__":
    main()

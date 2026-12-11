"""
retail_ml.py — ядро проекта СРО №2 «Прогноз повторной покупки клиента (Online Retail)».

Модуль используется одновременно:
  * в ноутбуке (обучение и оценка модели),
  * в Streamlit-дашборде (app.py),
  * в пакетном скоринге (score_batch.py).
Единый код подготовки признаков исключает расхождение между обучением и использованием модели
(training/serving skew).

Постановка задачи (бинарная классификация):
    На дату среза T (cutoff) по истории покупок ДО T предсказать, совершит ли клиент
    хотя бы одну покупку в течение следующих HORIZON_DAYS дней [T, T + HORIZON_DAYS).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

RANDOM_STATE = 42
HORIZON_DAYS = 60

# Служебные позиции чеков (доставка, комиссии, ручные корректировки) — это не товары.
SERVICE_STOCK_CODES = {
    "POST", "D", "DOT", "M", "m", "S", "B", "C2", "CRUK", "PADS",
    "BANK CHARGES", "AMAZONFEE",
}

# Базовые признаки (классический RFM) и расширенный набор после Feature Engineering.
BASE_FEATURES = ["recency_days", "frequency", "monetary"]
EXTENDED_FEATURES = BASE_FEATURES + [
    "tenure_days",
    "avg_order_value",
    "avg_basket_lines",
    "total_items",
    "n_products",
    "active_months",
    "orders_last_30d",
    "orders_last_90d",
    "revenue_last_90d",
    "order_trend",
    "mean_gap_days",
    "std_gap_days",
    "recency_to_gap",
    "n_cancel_invoices",
    "cancel_share",
    "is_uk",
]


# --------------------------------------------------------------------------- #
# 1. Загрузка и очистка данных (продолжение очистки из СРО №1)
# --------------------------------------------------------------------------- #
def clean_transactions(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Очищает сырые транзакции и возвращает (продажи, отмены).

    Правила совпадают с СРО №1 (дубликаты, отмены, Quantity/UnitPrice > 0, Revenue),
    плюс: удаляются строки без CustomerID (клиентская модель требует идентификатора)
    и служебные позиции (доставка, комиссии).
    """
    df = raw.copy()
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    df["InvoiceNo"] = df["InvoiceNo"].astype(str)
    df["StockCode"] = df["StockCode"].astype(str)
    df = df.drop_duplicates().dropna(subset=["InvoiceDate", "CustomerID"])
    df["CustomerID"] = df["CustomerID"].astype(int)

    is_cancel = df["InvoiceNo"].str.startswith("C")
    cancels = df[is_cancel].copy()

    sales = df[
        ~is_cancel
        & (df["Quantity"] > 0)
        & (df["UnitPrice"] > 0)
        & ~df["StockCode"].isin(SERVICE_STOCK_CODES)
    ].copy()
    sales["Revenue"] = sales["Quantity"] * sales["UnitPrice"]
    return sales.reset_index(drop=True), cancels.reset_index(drop=True)


# --------------------------------------------------------------------------- #
# 2. Формирование «снимка» клиентов на дату среза
# --------------------------------------------------------------------------- #
def build_snapshot(
    sales: pd.DataFrame,
    cancels: pd.DataFrame,
    cutoff: str | pd.Timestamp,
    horizon_days: int = HORIZON_DAYS,
    with_target: bool = True,
) -> pd.DataFrame:
    """Строит признаки клиентов на дату `cutoff` строго по данным ДО этой даты.

    Строка = клиент, у которого есть хотя бы одна покупка до `cutoff`.
    Целевая переменная `target` = 1, если клиент купил что-либо в [cutoff, cutoff + horizon).
    Утечки нет: во всех признаках используются только записи с InvoiceDate < cutoff.
    """
    cutoff = pd.Timestamp(cutoff)
    day = pd.Timedelta(days=1)

    hist = sales[sales["InvoiceDate"] < cutoff]
    inv = (
        hist.groupby(["CustomerID", "InvoiceNo"])
        .agg(
            InvoiceDate=("InvoiceDate", "min"),
            Revenue=("Revenue", "sum"),
            Quantity=("Quantity", "sum"),
            Lines=("StockCode", "size"),
        )
        .reset_index()
        .sort_values(["CustomerID", "InvoiceDate"])
    )
    inv["gap_days"] = inv.groupby("CustomerID")["InvoiceDate"].diff().dt.total_seconds() / 86400

    g = inv.groupby("CustomerID")
    feat = pd.DataFrame(
        {
            "frequency": g.size(),
            "monetary": g["Revenue"].sum(),
            "total_items": g["Quantity"].sum(),
            "avg_basket_lines": g["Lines"].mean(),
            "first_date": g["InvoiceDate"].min(),
            "last_date": g["InvoiceDate"].max(),
            "mean_gap_days": g["gap_days"].mean(),
            "std_gap_days": g["gap_days"].std(),
            "active_months": inv.assign(m=inv["InvoiceDate"].dt.to_period("M"))
            .groupby("CustomerID")["m"]
            .nunique(),
        }
    )
    feat["recency_days"] = (cutoff - feat["last_date"]) / day
    feat["tenure_days"] = (cutoff - feat["first_date"]) / day
    feat["avg_order_value"] = feat["monetary"] / feat["frequency"]
    feat["n_products"] = hist.groupby("CustomerID")["StockCode"].nunique()

    # Недавняя активность и её динамика
    def _count_in(days_from: int, days_to: int) -> pd.Series:
        mask = (inv["InvoiceDate"] >= cutoff - days_from * day) & (
            inv["InvoiceDate"] < cutoff - days_to * day
        )
        return inv[mask].groupby("CustomerID").size()

    feat["orders_last_30d"] = _count_in(30, 0)
    feat["orders_last_90d"] = _count_in(90, 0)
    orders_prev_90d = _count_in(180, 90)
    feat["revenue_last_90d"] = inv[inv["InvoiceDate"] >= cutoff - 90 * day].groupby(
        "CustomerID"
    )["Revenue"].sum()
    feat[["orders_last_30d", "orders_last_90d", "revenue_last_90d"]] = feat[
        ["orders_last_30d", "orders_last_90d", "revenue_last_90d"]
    ].fillna(0)
    feat["order_trend"] = feat["orders_last_90d"] - orders_prev_90d.reindex(feat.index).fillna(0)
    feat["recency_to_gap"] = feat["recency_days"] / feat["mean_gap_days"].clip(lower=1)

    # Возвраты/отмены до даты среза
    c_hist = cancels[cancels["InvoiceDate"] < cutoff]
    n_cancel = c_hist.groupby("CustomerID")["InvoiceNo"].nunique()
    feat["n_cancel_invoices"] = n_cancel.reindex(feat.index).fillna(0)
    feat["cancel_share"] = feat["n_cancel_invoices"] / (feat["n_cancel_invoices"] + feat["frequency"])

    country = hist.sort_values("InvoiceDate").groupby("CustomerID")["Country"].last()
    feat["is_uk"] = (country.reindex(feat.index) == "United Kingdom").astype(int)

    feat = feat.drop(columns=["first_date", "last_date"])
    feat.insert(0, "cutoff", cutoff)

    if with_target:
        future = sales[
            (sales["InvoiceDate"] >= cutoff)
            & (sales["InvoiceDate"] < cutoff + horizon_days * day)
        ]["CustomerID"].unique()
        feat["target"] = feat.index.isin(future).astype(int)

    feat.index.name = "CustomerID"
    return feat.reset_index()


def build_dataset(
    sales: pd.DataFrame,
    cancels: pd.DataFrame,
    cutoffs: list[str],
    horizon_days: int = HORIZON_DAYS,
) -> pd.DataFrame:
    """Объединяет снимки на несколько дат среза в одну обучающую таблицу."""
    parts = [build_snapshot(sales, cancels, c, horizon_days) for c in cutoffs]
    return pd.concat(parts, ignore_index=True)


# --------------------------------------------------------------------------- #
# 3. Модели
# --------------------------------------------------------------------------- #
def _log1p_abs(x):
    return np.log1p(np.abs(x))


def make_logreg(features: list[str] | None = None) -> Pipeline:
    """Baseline: логистическая регрессия на log-преобразованных признаках."""
    return Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("log", FunctionTransformer(_log1p_abs)),
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
        ]
    )


def make_hgb(**params) -> HistGradientBoostingClassifier:
    """Градиентный бустинг над деревьями (допускает пропуски в признаках)."""
    return HistGradientBoostingClassifier(random_state=RANDOM_STATE, **params)


# --------------------------------------------------------------------------- #
# 4. Метрики
# --------------------------------------------------------------------------- #
def best_f1_threshold(y_true, proba) -> float:
    """Порог, максимизирующий F1 (подбирается ТОЛЬКО на валидации)."""
    prec, rec, thr = precision_recall_curve(y_true, proba)
    f1 = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-12, None)
    return float(thr[np.argmax(f1)])


def evaluate_binary(y_true, proba, threshold: float = 0.5, top_share: float = 0.2) -> dict:
    """Набор метрик бинарной классификации + Lift в топ-`top_share` клиентов."""
    y_true = np.asarray(y_true)
    proba = np.asarray(proba)
    pred = (proba >= threshold).astype(int)
    k = max(1, int(round(len(y_true) * top_share)))
    top_idx = np.argsort(-proba)[:k]
    prec_top = y_true[top_idx].mean()
    return {
        "ROC-AUC": roc_auc_score(y_true, proba),
        "PR-AUC": average_precision_score(y_true, proba),
        "Accuracy": accuracy_score(y_true, pred),
        "Precision": precision_score(y_true, pred, zero_division=0),
        "Recall": recall_score(y_true, pred, zero_division=0),
        "F1": f1_score(y_true, pred, zero_division=0),
        "Brier": brier_score_loss(y_true, proba),
        f"Precision@{int(top_share * 100)}%": prec_top,
        f"Lift@{int(top_share * 100)}%": prec_top / y_true.mean(),
    }


# --------------------------------------------------------------------------- #
# 5. Мониторинг дрейфа
# --------------------------------------------------------------------------- #
def psi(expected, actual, bins: int = 10, eps: float = 1e-4) -> float:
    """Population Stability Index между эталонным и новым распределением признака.

    Интерпретация: < 0.1 — стабильно; 0.1–0.25 — умеренный дрейф; > 0.25 — сильный дрейф.
    """
    expected = pd.Series(expected).dropna().to_numpy()
    actual = pd.Series(actual).dropna().to_numpy()
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:  # признак почти константен
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)
    e, a = np.clip(e, eps, None), np.clip(a, eps, None)
    return float(np.sum((a - e) * np.log(a / e)))


def psi_table(reference: pd.DataFrame, current: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """PSI по списку признаков, отсортированный по убыванию."""
    rows = [(f, psi(reference[f], current[f])) for f in features]
    out = pd.DataFrame(rows, columns=["feature", "PSI"]).sort_values("PSI", ascending=False)
    out["status"] = pd.cut(
        out["PSI"], [-np.inf, 0.1, 0.25, np.inf], labels=["стабильно", "умеренный дрейф", "сильный дрейф"]
    )
    return out.reset_index(drop=True)


# --------------------------------------------------------------------------- #
# 6. Использование модели (пакетный скоринг)
# --------------------------------------------------------------------------- #
def score_customers(bundle: dict, raw_transactions: pd.DataFrame, cutoff: str) -> pd.DataFrame:
    """Возвращает таблицу клиентов с вероятностью покупки и рекомендацией.

    bundle — словарь, сохранённый ноутбуком (model, features, threshold, horizon_days).
    """
    sales, cancels = clean_transactions(raw_transactions)
    snap = build_snapshot(sales, cancels, cutoff, bundle["horizon_days"], with_target=False)
    proba = bundle["model"].predict_proba(snap[bundle["features"]])[:, 1]
    out = snap[["CustomerID", "recency_days", "frequency", "monetary"]].copy()
    out["purchase_proba"] = proba.round(4)
    out["segment"] = np.select(
        [proba >= bundle["threshold"], proba >= bundle["threshold"] / 2],
        ["Скорее купит", "Зона риска"],
        default="Высокий риск оттока",
    )
    return out.sort_values("purchase_proba").reset_index(drop=True)

"""Дашборд Streamlit: прогноз повторной покупки клиентов (СРО №2, Online Retail).

Запуск:  streamlit run app.py
Требует папку artifacts/ (создаётся ноутбуком sro2_online_retail.ipynb) и модуль retail_ml.py.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve

import retail_ml as R  # noqa: F401  (нужен для загрузки сохранённой модели)

ART = Path("artifacts")
st.set_page_config(page_title="Прогноз покупки клиентов", page_icon="🛒", layout="wide")


@st.cache_data
def load_tables() -> dict:
    return {
        "metrics": json.loads((ART / "metrics.json").read_text(encoding="utf-8")),
        "monthly": pd.read_csv(ART / "monthly.csv"),
        "latest": pd.read_csv(ART / "latest_scored.csv"),
        "test": pd.read_csv(ART / "test_scored.csv", parse_dates=["cutoff"]),
        "cmp_test": pd.read_csv(ART / "comparison_test.csv"),
        "cmp_val": pd.read_csv(ART / "comparison_val.csv"),
        "importance": pd.read_csv(ART / "importance.csv"),
        "psi": pd.read_csv(ART / "psi.csv"),
        "drift": pd.read_csv(ART / "drift_by_cutoff.csv"),
    }


@st.cache_resource
def load_bundle() -> dict:
    return joblib.load(ART / "model_bundle.joblib")


if not (ART / "model_bundle.joblib").exists():
    st.error("Не найдена папка artifacts/. Сначала выполните ноутбук sro2_online_retail.ipynb.")
    st.stop()

T, bundle = load_tables(), load_bundle()
M = T["metrics"]
thr = bundle["threshold"]

st.title("🛒 Прогноз покупки клиентов в ближайшие 60 дней")
st.caption(
    f"Данные: UCI Online Retail, {M['data']['period'][0][:10]} — {M['data']['period'][1][:10]}. "
    f"Модель: градиентный бустинг, порог {thr:.2f}. Суммы указаны в фунтах стерлингов (£)."
)

tab_overview, tab_quality, tab_customers, tab_monitor = st.tabs(
    ["Обзор бизнеса", "Качество модели", "Клиенты и скоринг", "Мониторинг"]
)

# ---------------------------------------------------------------- Обзор
with tab_overview:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Клиентов в базе", f"{M['data']['customers']:,}".replace(",", " "))
    c2.metric("Выручка за период, £", f"{M['data']['revenue_gbp'] / 1e6:.2f} млн")
    c3.metric("Заказов", f"{int(T['monthly']['orders'].sum()):,}".replace(",", " "))
    latest = T["latest"]
    share_risk = (latest["segment"] == "Высокий риск оттока").mean()
    c4.metric("Клиентов с высоким риском оттока", f"{share_risk:.0%}")

    left, right = st.columns(2)
    metric_name = left.radio("Показатель по месяцам", ["Выручка, £", "Заказы", "Активные клиенты"], horizontal=True)
    col = {"Выручка, £": "revenue", "Заказы": "orders", "Активные клиенты": "customers"}[metric_name]
    fig = px.line(T["monthly"], x="Month", y=col, markers=True, labels={"Month": "Месяц", col: metric_name})
    fig.update_layout(title=f"{metric_name} по месяцам (последний месяц неполный: данные до 09.12.2011)")
    left.plotly_chart(fig, width="stretch")

    fig = px.histogram(latest, x="purchase_proba", nbins=30, color="segment",
                       labels={"purchase_proba": "Вероятность покупки за 60 дней", "count": "Клиентов"},
                       title="Распределение вероятности покупки по клиентам")
    fig.update_layout(yaxis_title="Клиентов", legend_title="Сегмент")
    right.plotly_chart(fig, width="stretch")

# ---------------------------------------------------------------- Качество
with tab_quality:
    best_row = T["cmp_test"].iloc[-1]
    base_row = T["cmp_test"][T["cmp_test"]["модель"].str.startswith("Baseline")].iloc[0]
    q1, q2, q3, q4 = st.columns(4)
    q1.metric("ROC-AUC (тест)", f"{best_row['ROC-AUC']:.3f}", f"{best_row['ROC-AUC'] - base_row['ROC-AUC']:+.3f} к baseline")
    q2.metric("PR-AUC (тест)", f"{best_row['PR-AUC']:.3f}", f"{best_row['PR-AUC'] - base_row['PR-AUC']:+.3f} к baseline")
    q3.metric("Precision@20% (тест)", f"{best_row['Precision@20%']:.2f}")
    q4.metric("Lift@20% (тест)", f"{best_row['Lift@20%']:.2f}×")

    test = T["test"]
    cutoff_options = ["Все срезы"] + sorted(test["cutoff"].dt.strftime("%Y-%m-%d").unique())
    chosen = st.selectbox("Срез тестовой выборки", cutoff_options)
    d = test if chosen == "Все срезы" else test[test["cutoff"].dt.strftime("%Y-%m-%d") == chosen]
    threshold = st.slider("Порог классификации", 0.1, 0.9, float(thr), 0.01)

    a, b, c = st.columns(3)
    fpr, tpr, _ = roc_curve(d["target"], d["purchase_proba"])
    fig = go.Figure(go.Scatter(x=fpr, y=tpr, name="модель"))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], name="случайно", line=dict(dash="dash")))
    fig.update_layout(title="ROC-кривая", xaxis_title="Доля ложных срабатываний", yaxis_title="Полнота (TPR)")
    a.plotly_chart(fig, width="stretch")

    prec, rec, _ = precision_recall_curve(d["target"], d["purchase_proba"])
    fig = go.Figure(go.Scatter(x=rec, y=prec, name="модель"))
    fig.add_hline(y=d["target"].mean(), line_dash="dash", annotation_text="доля покупателей")
    fig.update_layout(title="Precision–Recall", xaxis_title="Recall", yaxis_title="Precision")
    b.plotly_chart(fig, width="stretch")

    cm = confusion_matrix(d["target"], (d["purchase_proba"] >= threshold).astype(int))
    fig = px.imshow(cm, text_auto=True, x=["не купит", "купит"], y=["не купил", "купил"],
                    labels=dict(x="Прогноз", y="Факт", color="Клиентов"), title=f"Матрица ошибок (порог {threshold:.2f})")
    c.plotly_chart(fig, width="stretch")

    tn, fp, fn, tp = cm.ravel()
    st.info(
        f"**Интерпретация.** При пороге {threshold:.2f} модель находит {tp / (tp + fn):.0%} реальных покупателей "
        f"(полнота) и права в {tp / max(tp + fp, 1):.0%} случаев, когда предсказывает покупку (точность). "
        "Повышение порога снижает число ложных тревог, но пропускает больше покупателей."
    )
    st.subheader("Сравнение моделей на тестовой выборке")
    st.dataframe(T["cmp_test"].set_index("модель").round(3), width="stretch")
    imp = T["importance"].head(10).iloc[::-1]
    st.plotly_chart(px.bar(imp, x="importance", y="feature", orientation="h",
                           labels={"importance": "Снижение ROC-AUC при перемешивании", "feature": "Признак"},
                           title="Что сильнее всего влияет на прогноз"), width="stretch")

# ---------------------------------------------------------------- Клиенты
with tab_customers:
    st.subheader("Список клиентов по сегментам (срез на 10.12.2011)")
    seg = st.multiselect("Сегмент", sorted(latest["segment"].unique()), default=["Высокий риск оттока"])
    min_money = st.slider("Минимальная сумма покупок, £", 0, int(latest["monetary"].quantile(0.99)), 0, 50)
    view = latest[latest["segment"].isin(seg) & (latest["monetary"] >= min_money)].sort_values("monetary", ascending=False)
    st.write(f"Найдено клиентов: **{len(view)}** — приоритет для персональных предложений: клиенты с наибольшей суммой покупок.")
    show_cols = ["CustomerID", "recency_days", "frequency", "monetary", "purchase_proba", "segment"]
    st.dataframe(view[show_cols].round(2), width="stretch", hide_index=True)
    st.download_button("Скачать список (CSV)", view[show_cols].to_csv(index=False).encode("utf-8"), "customers_segment.csv")

    st.subheader("Сценарий «что если» для одного клиента")
    cid = st.selectbox("Клиент", latest["CustomerID"].tolist())
    row = latest[latest["CustomerID"] == cid].iloc[0]
    r_days = st.slider("Дней с последней покупки", 0, 400, int(row["recency_days"]))
    o90 = st.slider("Заказов за последние 90 дней", 0, 15, int(row["orders_last_90d"]))
    x = row[bundle["features"]].to_frame().T.astype(float)
    x["recency_days"], x["orders_last_90d"] = r_days, o90
    p = float(bundle["model"].predict_proba(x)[0, 1])
    base_p = float(row["purchase_proba"])
    k1, k2 = st.columns(2)
    k1.metric("Вероятность покупки (исходная)", f"{base_p:.0%}")
    k2.metric("Вероятность покупки (сценарий)", f"{p:.0%}", f"{p - base_p:+.0%}")
    st.caption("Показатели, не затронутые сценарием, берутся из истории клиента. Это иллюстрация чувствительности модели, а не причинно-следственный прогноз.")

# ---------------------------------------------------------------- Мониторинг
with tab_monitor:
    st.subheader("Дрейф данных и качества")
    st.plotly_chart(px.line(T["drift"], x="срез", y="ROC-AUC", color="выборка", markers=True,
                            title="ROC-AUC по датам среза", labels={"срез": "Дата среза"}), width="stretch")
    dd = T["drift"].melt(id_vars=["выборка", "срез"], value_vars=["доля target=1", "средняя вероятность"], var_name="показатель")
    st.plotly_chart(px.line(dd, x="срез", y="value", color="показатель", markers=True,
                            title="Фактическая доля покупателей и средняя предсказанная вероятность",
                            labels={"срез": "Дата среза", "value": "Доля"}), width="stretch")
    p_df = T["psi"].head(10)
    fig = px.bar(p_df, x="макс. PSI", y="feature", orientation="h", title="PSI признаков (максимум по новым срезам)",
                 labels={"feature": "Признак"})
    fig.add_vline(x=0.1, line_dash="dash", line_color="orange"); fig.add_vline(x=0.25, line_dash="dash", line_color="red")
    st.plotly_chart(fig, width="stretch")
    st.warning("PSI > 0,25 у части признаков отчасти структурный (данные начинаются в декабре 2010, история клиентов «стареет»). "
               "Решение о переобучении принимается по совокупности: PSI + ROC-AUC на созревших метках + калибровка.")

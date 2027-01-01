import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Retail Pulse", page_icon="🛍️", layout="wide")


@st.cache_data
def load_data():
    rfm = pd.read_csv("rfm_with_segments.csv")
    demand = pd.read_csv("daily_demand_final.csv", dtype={"StockCode": str}, parse_dates=["Date"])
    return rfm, demand


@st.cache_resource
def load(name):
    return joblib.load(f"{name}.pkl")


def predict(kind, values):
    scaler = load(f"scaler_{kind}")
    row = pd.DataFrame([values], columns=scaler.feature_names_in_)
    return load(f"best_{kind}_model").predict(scaler.transform(row))[0]


rfm, demand = load_data()
st.sidebar.title("🛍️ Retail Pulse")
page = st.sidebar.radio("Go to", ["Overview", "Customers", "Demand forecast", "Churn and value", "Model results"])
st.title(page)

if page == "Overview":
    a, b, c, d = st.columns(4)
    a.metric("Customers", f"{len(rfm):,}", border=True)
    b.metric("Revenue", f"£{rfm.Monetary.sum() / 1e6:.2f}M", border=True)
    c.metric("Churn rate", f"{rfm.Churn.mean():.1%}", border=True, help="No purchase in 90+ days")
    d.metric("Products tracked", demand.StockCode.nunique(), border=True)
    st.subheader("Units sold per day (tracked products)")
    st.plotly_chart(px.line(demand.groupby("Date", as_index=False).Quantity.sum(), x="Date", y="Quantity"))

elif page == "Customers":
    summary = rfm.groupby("SegmentName").agg(
        Customers=("Customer ID", "count"), Revenue=("Monetary", "sum"),
        Avg_days_since_order=("Recency", "mean"), Avg_orders=("Frequency", "mean")).reset_index()
    st.plotly_chart(px.bar(summary, x="SegmentName", y="Revenue", color="SegmentName"))
    st.dataframe(summary.round(1), hide_index=True)
    segment = st.selectbox("See customers in a segment", summary.SegmentName)
    st.dataframe(rfm[rfm.SegmentName == segment], hide_index=True)

elif page == "Demand forecast":
    code = st.selectbox("Product code", sorted(demand.StockCode.unique()))
    history = demand[demand.StockCode == code].sort_values("Date")
    last = history.iloc[-1]
    day = st.date_input("Forecast date", last.Date + pd.Timedelta(days=1), min_value=last.Date + pd.Timedelta(days=1))
    price = st.number_input("Unit price (£)", min_value=0.0, value=float(last.Price))
    if st.button("Predict demand", type="primary"):
        encoded = load("le_stock").transform(load("le_stock").classes_[[int(last.StockCodeEnc)]])[0]
        units = predict("demand", [encoded, price, day.month, day.weekday(), day.isocalendar()[1],
                                   last.Quantity, history.Quantity.tail(7).mean()])
        st.metric("Expected units", f"{max(units, 0):.0f}")
        st.caption(f"Uses sales up to {last.Date:%d %b %Y}. This is a rough estimate (see Model results).")
    st.plotly_chart(px.line(history, x="Date", y="Quantity"))

elif page == "Churn and value":
    a, b = st.columns(2)
    recency = a.number_input("Days since last order", 0, 1000, 30)
    frequency = a.number_input("Number of orders", 1, 500, 5)
    aov = b.number_input("Average order value (£)", 0.0, value=20.0, help="Average value per purchase line")
    quantity = b.number_input("Total items bought", 1, value=300)
    monetary = b.number_input("Total spend so far (£)", 0.0, value=1500.0)
    if st.button("Predict", type="primary"):
        churn = predict("churn", [frequency, monetary, aov, quantity])
        value = predict("clv", [recency, frequency, aov, quantity])
        x, y = st.columns(2)
        x.metric("Churn risk", "High" if churn == 1 else "Low", border=True)
        y.metric("Estimated customer value", f"£{max(value, 0):,.0f}", border=True)

else:
    for title, name in [("Churn", "churn"), ("Customer value", "clv"), ("Demand", "demand")]:
        st.subheader(title)
        st.dataframe(pd.read_csv(f"{name}_results.csv").round(3), hide_index=True)

import streamlit as st
import pandas as pd
import plotly.express as px
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
import statsmodels.api as sm
from scipy.stats import f_oneway
 
# ----------------------------------------------------------
# PAGE CONFIGURATION
# ----------------------------------------------------------
st.set_page_config(
    page_title="Advanced Sales Dashboard",
    page_icon="",
    layout="wide"
)

st.title("Advanced Interactive Sales Dashboard + Statistical Models")

# ----------------------------------------------------------
# FILE UPLOADER
# ----------------------------------------------------------
uploaded_file = st.file_uploader("Upload Sales CSV File", type=["csv"])

# ----------------------------------------------------------
# DATA LOADING
# ----------------------------------------------------------
@st.cache_data(ttl=600)
def load_data(file):
    file.seek(0)
    try:
        df = pd.read_csv(file, encoding="utf-8")
    except:
        df = pd.read_csv(file, encoding="latin1")
    return df

# ----------------------------------------------------------
# MAIN APP LOGIC
# ----------------------------------------------------------
if uploaded_file is not None:

    df = load_data(uploaded_file)

    # ========== DATA CLEANING ==========
    st.header("Data Cleaning")
    st.write("Raw Data Sample:", df.head())
    st.write("Rows before cleaning:", df.shape[0])

    df = df.drop_duplicates()
    df = df.dropna()

    if "ORDERDATE" in df.columns:
        df["ORDERDATE"] = pd.to_datetime(df["ORDERDATE"], errors="coerce")
        df = df.dropna(subset=["ORDERDATE"])

    st.write("Rows after cleaning:", df.shape[0])

    # ========== FILTERS ==========
    st.sidebar.header("Filters")

    df_filtered = df.copy()

    if "TERRITORY" in df.columns:
        region = st.sidebar.multiselect(
            "Select Territory:",
            df["TERRITORY"].unique(),
            default=df["TERRITORY"].unique()
        )
        df_filtered = df_filtered[df_filtered["TERRITORY"].isin(region)]

    if "PRODUCTLINE" in df.columns:
        product_line = st.sidebar.multiselect(
            "Select Product Line:",
            df["PRODUCTLINE"].unique(),
            default=df["PRODUCTLINE"].unique()
        )
        df_filtered = df_filtered[df_filtered["PRODUCTLINE"].isin(product_line)]

    if "ORDERDATE" in df.columns:
        years = df_filtered["ORDERDATE"].dt.year.unique()
        selected_years = st.sidebar.multiselect(
            "Select Year:",
            sorted(years),
            default=sorted(years)
        )
        df_filtered = df_filtered[df_filtered["ORDERDATE"].dt.year.isin(selected_years)]


    # ========== KPI METRICS ==========
    st.header("📈 Executive Summary")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        total_sales = df_filtered["SALES"].sum()
        st.metric("Total Revenue", f"${total_sales:,.2f}")

    with col2:
        avg_sales = df_filtered["SALES"].mean()
        st.metric("Avg Order Value", f"${avg_sales:,.2f}")

    with col3:
        orders = df_filtered["ORDERNUMBER"].nunique()
        st.metric("Total Orders", f"{orders:,}")

    with col4:
        top_product = df_filtered["PRODUCTLINE"].value_counts().idxmax()
        st.metric("Top Product Line", top_product)

    st.markdown("---")

    # ----------------------------------------------------------
    # VISUALIZATIONS
    # ----------------------------------------------------------
    st.header("📊 Visualizations")

    # SALES TREND
    if "ORDERDATE" in df_filtered.columns:
        df_time = df_filtered.set_index("ORDERDATE").resample("M")["SALES"].sum().reset_index()
        fig = px.line(df_time, x="ORDERDATE", y="SALES", title="📅 Monthly Sales Trend")
        st.plotly_chart(fig, use_container_width=True)

    # SALES BY PRODUCT LINE
    if "PRODUCTLINE" in df_filtered.columns:
        sales_by_product = df_filtered.groupby("PRODUCTLINE")["SALES"].sum().reset_index()
        fig2 = px.bar(sales_by_product, x="PRODUCTLINE", y="SALES", title="📦 Sales by Product Line")
        st.plotly_chart(fig2, use_container_width=True)

    # ----------------------------------------------------------
    # 📌 PART 2 — STATISTICAL MODELS SECTION
    # ----------------------------------------------------------
    st.header("📚 Statistical Models & Analysis")

    # ==========================================================
    # 1️⃣ CORRELATION ANALYSIS
    # ==========================================================
    st.subheader("1️⃣ Correlation Analysis (Heatmap)")

    if "QUANTITYORDERED" in df_filtered.columns:
        numeric_cols = ["SALES", "QUANTITYORDERED", "PRICEEACH", "MSRP"]
        available_cols = [c for c in numeric_cols if c in df_filtered.columns]

        corr = df_filtered[available_cols].corr()

        st.write("Correlation Matrix:")
        st.dataframe(corr)

        fig, ax = plt.subplots(figsize=(5, 4))
        sns.heatmap(corr, annot=True, cmap="Blues", ax=ax)
        st.pyplot(fig)

    # ==========================================================
    # 2️ SIMPLE LINEAR REGRESSION (Quantity → Sales)
    # ==========================================================
    st.subheader("2️⃣ Simple Linear Regression: Quantity → Sales")

    if "QUANTITYORDERED" in df_filtered.columns:

        X = df_filtered[["QUANTITYORDERED"]]
        y = df_filtered["SALES"]

        model = LinearRegression()
        model.fit(X, y)

        st.write(f"📌 Coefficient: {model.coef_[0]:.4f}")
        st.write(f"📌 Intercept: {model.intercept_:.4f}")

        fig = px.scatter(df_filtered, x="QUANTITYORDERED", y="SALES", title="Regression Fit")
        fig.add_scatter(x=df_filtered["QUANTITYORDERED"], 
                        y=model.predict(X), 
                        mode='lines', 
                        name='Regression Line')
        st.plotly_chart(fig, use_container_width=True)

    # ==========================================================
    # 3️⃣ MULTIPLE REGRESSION (Quantity + Price → Sales)
    # ==========================================================
    st.subheader("3️⃣ Multiple Regression (Quantity + Price → Sales)")

    if "QUANTITYORDERED" in df_filtered.columns and "PRICEEACH" in df_filtered.columns:

        X = df_filtered[["QUANTITYORDERED", "PRICEEACH"]]
        X = sm.add_constant(X)
        y = df_filtered["SALES"]

        model2 = sm.OLS(y, X).fit()
        st.write(model2.summary())

    # ==========================================================
    # 4️⃣ ANOVA (Compare Sales Across Product Lines)
    # ==========================================================
    st.subheader("4️⃣ ANOVA — Compare Mean Sales Across Product Lines")

    if "PRODUCTLINE" in df_filtered.columns:

        groups = []
        for line in df_filtered["PRODUCTLINE"].unique():
            groups.append(df_filtered[df_filtered["PRODUCTLINE"] == line]["SALES"])

        anova_result = f_oneway(*groups)
        st.write("ANOVA Result:", anova_result)

        if anova_result.pvalue < 0.05:
            st.success("✅ There is a statistically significant difference between product line sales.")
        else:
            st.warning("⚠️ No significant difference between product line sales.")

    # ----------------------------------------------------------
    # DOWNLOAD
    # ----------------------------------------------------------
    st.header("⬇️ Download Cleaned & Filtered Data")

    st.download_button(
        "Download CSV",
        df_filtered.to_csv(index=False).encode("utf-8"),
        "filtered_data.csv",
        "text/csv"
    )

else:
    st.info("📂 Please upload a CSV file to begin analysis.")

"""
Final Project Data Mining and Visualization (K) - Kelompok 7
Market Basket Analysis (Apriori vs FP-Growth) pada data ritel online.

Anggota:
1. Rijalul Sholeh (5003241097)
2. Farros Raditya Ahmad Sifana (5003241017)
3. Raisa Azalia Gavra Kyla Az Zahra (5003241084)

Jalankan dengan:  streamlit run app.py
"""

import io
from pathlib import Path
from collections import defaultdict
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from mlxtend.frequent_patterns import apriori, association_rules, fpgrowth
from mlxtend.preprocessing import TransactionEncoder

# ---------------------------------------------------------------------------
# KONFIGURASI
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Market Basket Analysis | KEL 7 DMV",
    page_icon="🛒",
    layout="wide",
)

plt.rcParams.update({"axes.grid": True, "grid.alpha": 0.3})

DEFAULT_FILE = "Assignment-1_Data.xlsx"
APP_DIR = Path(__file__).resolve().parent
# Lokasi yang dicek otomatis (berurutan) untuk dataset bawaan
DEFAULT_CANDIDATES = [
    APP_DIR / DEFAULT_FILE,
    APP_DIR / "data" / DEFAULT_FILE,
    Path.cwd() / DEFAULT_FILE,
    Path.cwd() / "data" / DEFAULT_FILE,
]
REQUIRED_COLS = ["BillNo", "Itemname", "Quantity", "Date", "Price", "CustomerID", "Country"]
NONBARANG = {
    "POSTAGE", "DOTCOM POSTAGE", "CARRIAGE", "BANK CHARGES", "MANUAL",
    "DISCOUNT", "AMAZON FEE", "CRUK COMMISSION", "ADJUST BAD DEBT",
    "SAMPLES", "PADS",
}


# ---------------------------------------------------------------------------
# FUNGSI BANTU TAMPILAN
# ---------------------------------------------------------------------------
def show(fig):
    """Tampilkan figure matplotlib lalu bebaskan memorinya."""
    st.pyplot(fig, clear_figure=True)
    plt.close(fig)


def barh(series, title, xlabel, ylabel, n=15, color=None, figsize=(11, 6)):
    fig, ax = plt.subplots(figsize=figsize)
    series.head(n).sort_values().plot(kind="barh", ax=ax, color=color)
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    fig.tight_layout()
    show(fig)


def fmt_int(x):
    return f"{int(x):,}"


# ---------------------------------------------------------------------------
# PEMUATAN & PERSIAPAN DATA (di-cache)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Membaca dataset otomatis dari file lokal (pertama kali sekitar 30 detik)...")
def load_data_from_path(path: str, mtime: float) -> pd.DataFrame:
    """Baca dataset dari disk. `mtime` ikut jadi kunci cache: file berubah -> dibaca ulang."""
    if path.lower().endswith(".csv"):
        return pd.read_csv(path)
    return pd.read_excel(path)


@st.cache_resource(show_spinner="Membaca dataset yang diunggah...")
def load_data(_content: bytes, key: str, filename: str) -> pd.DataFrame:
    if filename.lower().endswith(".csv"):
        return pd.read_csv(io.BytesIO(_content))
    return pd.read_excel(io.BytesIO(_content))


@st.cache_resource(show_spinner="Membersihkan tipe data dan membuat fitur baru...")
def prepare(_df_raw: pd.DataFrame, key: str) -> pd.DataFrame:
    """Setara bagian 2.3-2.4 dan 4 notebook: konversi tipe + feature engineering."""
    df = _df_raw.copy()
    for col in ["Quantity", "Price"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce", dayfirst=True)

    df["Revenue"] = df["Quantity"] * df["Price"]
    df["Year"] = df["Date"].dt.year
    df["Month"] = df["Date"].dt.month
    df["Day"] = df["Date"].dt.day
    df["DayName"] = df["Date"].dt.day_name()
    df["YearMonth"] = df["Date"].dt.to_period("M")
    df["TransactionType"] = np.select(
        [df["Quantity"] < 0, df["Quantity"] == 0, df["Quantity"] > 0],
        ["Return/Negative Quantity", "Zero Quantity", "Positive Quantity"],
        default="Unknown",
    )
    return df


@st.cache_resource(show_spinner="Preprocessing data transaksi...")
def preprocess(_df: pd.DataFrame, key: str):
    """Pemisahan penjualan + pembersihan untuk association rule mining."""
    df_sales = _df[(_df["Quantity"] > 0) & (_df["Price"] > 0)]
    df = df_sales[REQUIRED_COLS].copy()
    df["Itemname"] = (
        df["Itemname"].str.strip().str.upper().str.replace(r"\s+", " ", regex=True)
    )
    df["BillNo"] = df["BillNo"].astype("string").str.strip()

    tahap = {"Penjualan positif": len(df)}
    df = df.dropna(subset=["BillNo", "Itemname", "Date"])
    df = df.loc[df["BillNo"].ne("") & df["Itemname"].ne("")]
    tahap["Identitas produk, nota, dan waktu valid"] = len(df)

    df = df.loc[
        ~df["BillNo"].str.startswith("C") & df["Quantity"].gt(0) & df["Price"].gt(0)
    ]
    tahap["Pembelian dengan jumlah dan harga positif"] = len(df)

    df = df.loc[~df["Itemname"].isin(NONBARANG)]
    tahap["Setelah penyaringan entri nonbarang"] = len(df)

    df = df.drop_duplicates().copy()
    tahap["Setelah penghapusan duplikat identik"] = len(df)

    audit = pd.Series(tahap, name="Baris tersisa").to_frame()
    audit["Dihapus pada tahap ini"] = -audit["Baris tersisa"].diff().fillna(0).astype(int)
    return df, audit


@st.cache_resource(show_spinner="Menyusun keranjang belanja...")
def build_baskets(_df: pd.DataFrame, key: str, train_ratio: float):
    nota = (
        _df.groupby("BillNo")
        .agg(waktu=("Date", "min"), jenis=("Itemname", "nunique"))
        .sort_values("waktu")
    )
    baris_produk = _df[["BillNo", "Itemname"]].drop_duplicates()
    keranjang = baris_produk.groupby("BillNo")["Itemname"].agg(list).reindex(nota.index)
    batas = nota.waktu.iloc[int(train_ratio * len(nota))].normalize()
    latih = keranjang[nota.waktu < batas]
    uji = keranjang[nota.waktu >= batas]
    return nota, baris_produk, keranjang, batas, latih, uji


def label(produk):
    return " + ".join(sorted(produk))


@st.cache_resource(show_spinner="Menjalankan Apriori & FP-Growth, membentuk aturan, dan mengevaluasi...")
def run_mining(_df, key, train_ratio, min_sup, min_conf, max_len):
    nota, baris_produk, keranjang, batas, latih, uji = build_baskets(_df, key, train_ratio)

    encoder = TransactionEncoder()
    matriks = encoder.fit(latih).transform(latih, sparse=True)
    X = pd.DataFrame.sparse.from_spmatrix(matriks, index=latih.index, columns=encoder.columns_)

    sering = np.asarray(matriks.sum(axis=0)).ravel() / len(latih) >= min_sup
    fitur = X.loc[:, sering]
    out = {
        "params": (train_ratio, min_sup, min_conf, max_len),
        "n_latih": len(latih),
        "n_uji": len(uji),
        "batas": batas,
        "n_fitur_total": X.shape[1],
        "n_fitur": fitur.shape[1],
        "preview_X": X.iloc[:5, :5].sparse.to_dense().astype(int),
        "error": None,
    }
    if fitur.shape[1] == 0:
        out["error"] = "Tidak ada produk yang memenuhi min support. Turunkan nilai min support."
        return out

    hasil, waktu = {}, {}
    for nama, fungsi in [("Apriori", apriori), ("FP-Growth", fpgrowth)]:
        awal = perf_counter()
        opsi = {"low_memory": True} if nama == "Apriori" else {}
        hasil[nama] = fungsi(fitur, min_support=min_sup, max_len=max_len, use_colnames=True, **opsi)
        waktu[nama] = perf_counter() - awal

    def indeks(tabel):
        return {tuple(sorted(s)): round(v, 10) for s, v in zip(tabel.itemsets, tabel.support)}

    out["identik"] = indeks(hasil["Apriori"]) == indeks(hasil["FP-Growth"])
    out["perbandingan"] = pd.DataFrame(
        [{"Algoritma": k, "Itemset": len(v), "Waktu (detik)": round(waktu[k], 3)}
         for k, v in hasil.items()]
    )

    ringkas = hasil["FP-Growth"].assign(
        kombinasi=lambda d: d.itemsets.map(label),
        panjang=lambda d: d.itemsets.map(len),
    )
    out["top_itemset"] = (
        ringkas.query("panjang >= 2").nlargest(10, "support")[["kombinasi", "support"]]
        .reset_index(drop=True)
    )

    # ---- Association rules ----
    try:
        aturan = association_rules(
            hasil["FP-Growth"], num_itemsets=len(latih),
            metric="confidence", min_threshold=min_conf,
        )
    except Exception:
        aturan = pd.DataFrame()

    if aturan.empty:
        out["aturan"] = pd.DataFrame()
        out["n_lolos"] = 0
        return out

    aturan = aturan.loc[aturan.lift.gt(1) & aturan.consequents.map(len).eq(1)].copy()
    if aturan.empty:
        out["aturan"] = pd.DataFrame()
        out["n_lolos"] = 0
        return out

    aturan["A"] = aturan.antecedents.map(label)
    aturan["B"] = aturan.consequents.map(label)
    aturan = aturan.sort_values(
        ["lift", "support", "A", "B"], ascending=[False, False, True, True]
    ).reset_index(drop=True)

    # ---- Evaluasi pada data uji ----
    nota_uji = defaultdict(set)
    for nomor, barang in uji.items():
        for produk in barang:
            nota_uji[produk].add(nomor)

    def metrik_uji(a, b):
        ada_a = set.intersection(*(nota_uji[x] for x in a))
        ada_b = set.intersection(*(nota_uji[x] for x in b))
        bersama = len(ada_a & ada_b)
        conf = bersama / len(ada_a) if ada_a else np.nan
        lift = conf / (len(ada_b) / len(uji)) if ada_b else np.nan
        return bersama, bersama / len(uji), conf, lift

    kolom = ["nota_bersama_uji", "support_uji", "confidence_uji", "lift_uji"]
    aturan[kolom] = [metrik_uji(a, b) for a, b in zip(aturan.antecedents, aturan.consequents)]
    aturan["lolos_uji"] = (
        aturan.support_uji.ge(min_sup)
        & aturan.confidence_uji.ge(min_conf)
        & aturan.lift_uji.gt(1)
    )
    out["n_lolos"] = int(aturan["lolos_uji"].sum())
    # frozenset dibuang agar tabel mudah ditampilkan
    out["aturan"] = aturan.drop(columns=["antecedents", "consequents"])
    return out


def get_mining():
    """Jalankan (atau ambil dari cache) pemodelan sesuai parameter sidebar saat ini."""
    df_clean, _ = preprocess(df, data_key)
    return run_mining(df_clean, data_key, train_ratio, min_sup, min_conf, max_len)


# ---------------------------------------------------------------------------
# SIDEBAR: SUMBER DATA & NAVIGASI
# ---------------------------------------------------------------------------
st.sidebar.title("🛒 Market Basket Analysis")
st.sidebar.caption("Final Project DMV (K) - Kelompok 7")

default_path = next((p for p in DEFAULT_CANDIDATES if p.exists()), None)

with st.sidebar.expander("📂 Sumber data", expanded=default_path is None):
    uploaded = st.file_uploader(
        "Ganti dengan dataset lain (opsional)", type=["xlsx", "xls", "csv"]
    )

if uploaded is not None:
    df_raw = load_data(uploaded.getvalue(), f"{uploaded.name}-{uploaded.size}", uploaded.name)
    data_key = f"upload-{uploaded.name}-{uploaded.size}"
    st.sidebar.info(f"Dataset: **{uploaded.name}** (unggahan)")
elif default_path is not None:
    df_raw = load_data_from_path(str(default_path), default_path.stat().st_mtime)
    data_key = f"{default_path}-{default_path.stat().st_mtime}"
    st.sidebar.success(f"Dataset otomatis terbaca: **{default_path.name}**")
else:
    st.title("🛒 Market Basket Analysis: Apriori vs FP-Growth")
    st.warning(
        f"File **{DEFAULT_FILE}** tidak ditemukan. Letakkan di folder yang sama dengan "
        f"`app.py` (`{APP_DIR}`) atau unggah lewat sidebar. Kolom yang dibutuhkan: "
        + ", ".join(REQUIRED_COLS)
    )
    st.stop()

missing_cols = [c for c in REQUIRED_COLS if c not in df_raw.columns]
if missing_cols:
    st.error(f"Kolom berikut tidak ditemukan pada dataset: {', '.join(missing_cols)}")
    st.stop()

df = prepare(df_raw, data_key)

SECTIONS = [
    "1. Ringkasan Data",
    "2. Kualitas Data",
    "3. Eksplorasi Distribusi",
    "4. Analisis Revenue",
    "5. Preprocessing & Statistik",
    "6. Pemodelan Association Rule",
    "7. Evaluasi",
    "8. Kesimpulan",
]
section = st.sidebar.radio("Navigasi", SECTIONS)

with st.sidebar.expander("⚙️ Parameter pemodelan", expanded=False):
    train_ratio = st.slider("Proporsi data latih (kronologis)", 0.5, 0.95, 0.80, 0.05)
    min_sup = st.slider("Min support", 0.005, 0.10, 0.02, 0.005, format="%.3f")
    min_conf = st.slider("Min confidence", 0.10, 0.95, 0.50, 0.05)
    max_len = st.slider("Panjang maksimum itemset", 2, 4, 3)

# ---------------------------------------------------------------------------
# HEADER
# ---------------------------------------------------------------------------
st.title("🛒 Market Basket Analysis: Apriori vs FP-Growth")
st.caption(
    "Final Project Data Mining and Visualization (K) · Rijalul Sholeh (5003241097) · "
    "Farros Raditya Ahmad Sifana (5003241017) · Raisa Azalia Gavra Kyla Az Zahra (5003241084)"
)
st.divider()

# ===========================================================================
# 1. RINGKASAN DATA
# ===========================================================================
if section == SECTIONS[0]:
    st.header("Ringkasan Data")
    c = st.columns(4)
    c[0].metric("Jumlah baris", fmt_int(len(df)))
    c[1].metric("Jumlah kolom (asli)", df_raw.shape[1])
    c[2].metric("Transaksi unik", fmt_int(df["BillNo"].nunique()))
    c[3].metric("Produk unik", fmt_int(df["Itemname"].nunique()))
    c = st.columns(4)
    c[0].metric("Pelanggan unik", fmt_int(df["CustomerID"].nunique()))
    c[1].metric("Negara", df["Country"].nunique())
    c[2].metric("Total revenue (net)", f"{df['Revenue'].sum():,.2f}")
    c[3].metric("Rata-rata revenue/baris", f"{df['Revenue'].mean():,.2f}")

    t1, t2, t3, t4 = st.tabs(["Head & Tail", "Struktur Data", "Statistik Deskriptif", "Nilai Unik"])
    with t1:
        st.subheader("5 baris pertama")
        st.dataframe(df_raw.head(), width="stretch")
        st.subheader("5 baris terakhir")
        st.dataframe(df_raw.tail(), width="stretch")
    with t2:
        struktur = pd.DataFrame({
            "Variable": df_raw.columns,
            "Data Type": df_raw.dtypes.astype(str).values,
            "Non-Null": df_raw.notnull().sum().values,
            "Missing": df_raw.isnull().sum().values,
            "Unique": df_raw.nunique().values,
        })
        st.dataframe(struktur, width="stretch", hide_index=True)
    with t3:
        st.subheader("Variabel numerik")
        st.dataframe(df[["Quantity", "Price"]].describe(), width="stretch")
        st.subheader("Seluruh variabel")
        st.dataframe(df_raw.describe(include="all").T.astype(str), width="stretch")
    with t4:
        for col in df_raw.columns:
            with st.expander(f"{col} ({df_raw[col].nunique():,} nilai unik)"):
                st.write(df_raw[col].dropna().unique()[:10])

# ===========================================================================
# 2. KUALITAS DATA
# ===========================================================================
elif section == SECTIONS[1]:
    st.header("Kualitas Data")

    st.subheader("Missing value")
    missing = pd.DataFrame({
        "Missing Count": df_raw.isnull().sum(),
        "Missing (%)": df_raw.isnull().mean() * 100,
    }).sort_values("Missing (%)", ascending=False)
    st.dataframe(missing.style.format({"Missing (%)": "{:.2f}"}), width="stretch")

    st.subheader("Duplikasi")
    dup = df_raw.duplicated()
    st.metric("Jumlah baris duplikat (seluruh kolom)", fmt_int(dup.sum()))
    with st.expander("Contoh baris duplikat"):
        st.dataframe(df_raw[df_raw.duplicated(keep=False)].head(20), width="stretch")

    st.subheader("Nilai tidak valid")
    c = st.columns(4)
    c[0].metric("Quantity negatif", fmt_int((df["Quantity"] < 0).sum()))
    c[1].metric("Quantity nol", fmt_int((df["Quantity"] == 0).sum()))
    c[2].metric("Price negatif", fmt_int((df["Price"] < 0).sum()))
    c[3].metric("Price nol", fmt_int((df["Price"] == 0).sum()))

    st.subheader("Tanggal")
    c = st.columns(3)
    c[0].metric("Tanggal tidak valid", fmt_int(df["Date"].isna().sum()))
    c[1].metric("Tanggal paling awal", str(df["Date"].min()))
    c[2].metric("Tanggal paling akhir", str(df["Date"].max()))

    st.subheader("BillNo")
    bill_freq = df["BillNo"].value_counts()
    c = st.columns(2)
    c[0].metric("BillNo unik", fmt_int(df["BillNo"].nunique()))
    c[1].metric("BillNo dengan >1 baris", fmt_int((bill_freq > 1).sum()))
    st.caption("Frekuensi karakter pertama BillNo (prefix 'C' menandakan kemungkinan retur):")
    st.dataframe(
        df["BillNo"].astype(str).str[0].value_counts().rename("Frekuensi").to_frame(),
        width="stretch",
    )

    st.subheader("Kategori")
    kat = pd.DataFrame({
        "Nilai unik": [df[c].nunique() for c in ["Itemname", "CustomerID", "Country"]],
        "Missing": [df[c].isnull().sum() for c in ["Itemname", "CustomerID", "Country"]],
    }, index=["Itemname", "CustomerID", "Country"])
    st.dataframe(kat, width="stretch")

# ===========================================================================
# 3. EKSPLORASI DISTRIBUSI
# ===========================================================================
elif section == SECTIONS[2]:
    st.header("Eksplorasi Distribusi")
    numeric_cols = ["Quantity", "Price"]

    t1, t2, t3, t4, t5, t6 = st.tabs(
        ["Numerik", "Produk", "Negara", "Pelanggan & Nota", "Waktu", "Feature Engineering"]
    )

    with t1:
        st.dataframe(df[numeric_cols].describe().T, width="stretch")
        clip = st.checkbox(
            "Potong outlier (persentil 1-99) agar bentuk distribusi terbaca", value=True
        )
        c = st.columns(2)
        for i, col in enumerate(numeric_cols):
            s = df[col].dropna()
            if clip:
                s = s[(s >= s.quantile(0.01)) & (s <= s.quantile(0.99))]
            with c[i]:
                fig, ax = plt.subplots(figsize=(6, 4))
                ax.hist(s, bins=50, edgecolor="black")
                ax.set(title=f"Distribution of {col}", xlabel=col, ylabel="Frequency")
                show(fig)
                fig, ax = plt.subplots(figsize=(6, 3))
                ax.boxplot(s, orientation="horizontal")
                ax.set(title=f"Boxplot of {col}", xlabel=col)
                show(fig)

    with t2:
        item_freq = df["Itemname"].value_counts()
        st.dataframe(item_freq.head(20).rename("Frekuensi").to_frame(), width="stretch")
        barh(item_freq, "Top 15 Most Frequent Products", "Frequency", "Product")

    with t3:
        country_freq = df["Country"].value_counts()
        st.dataframe(country_freq.head(20).rename("Frekuensi").to_frame(), width="stretch")
        barh(country_freq, "Top 15 Countries by Transaction Rows", "Frequency", "Country")

    with t4:
        cust_freq = df["CustomerID"].value_counts()
        st.dataframe(cust_freq.head(20).rename("Frekuensi").to_frame(), width="stretch")
        c = st.columns(2)
        c[0].metric("Total pelanggan unik", fmt_int(df["CustomerID"].nunique()))
        c[1].metric("Total transaksi unik", fmt_int(df["BillNo"].nunique()))
        st.metric("Rata-rata baris per transaksi", f"{df.groupby('BillNo').size().mean():.2f}")

    with t5:
        date_freq = (
            df.dropna(subset=["Date"]).set_index("Date").resample("ME").size()
        )
        fig, ax = plt.subplots(figsize=(13, 5))
        date_freq.plot(ax=ax)
        ax.set(title="Monthly Transaction Rows", xlabel="Month", ylabel="Number of Rows")
        plt.setp(ax.get_xticklabels(), rotation=45)
        show(fig)

    with t6:
        st.caption("Variabel baru: Revenue, Year, Month, Day, DayName, YearMonth, TransactionType.")
        st.dataframe(df.head(), width="stretch")
        st.dataframe(
            df[["Quantity", "Price", "Revenue", "Year", "Month", "Day",
                "YearMonth", "TransactionType"]].describe(include="all").T.astype(str),
            width="stretch",
        )

# ===========================================================================
# 4. ANALISIS REVENUE
# ===========================================================================
elif section == SECTIONS[3]:
    st.header("Analisis Revenue")

    product_revenue = df.groupby("Itemname")["Revenue"].sum().sort_values(ascending=False)
    product_quantity = df.groupby("Itemname")["Quantity"].sum().sort_values(ascending=False)
    country_revenue = df.groupby("Country")["Revenue"].sum().sort_values(ascending=False)
    country_quantity = df.groupby("Country")["Quantity"].sum().sort_values(ascending=False)
    monthly_revenue = df.dropna(subset=["Date"]).groupby("YearMonth")["Revenue"].sum()

    tabs = st.tabs([
        "Price vs Quantity", "Revenue Bulanan", "Produk", "Negara",
        "Pelanggan", "Nilai Transaksi", "Korelasi", "Produk x Negara",
        "Revenue Bulanan per Negara", "Ringkasan",
    ])

    with tabs[0]:
        sample = df[["Price", "Quantity"]].dropna()
        if len(sample) > 30000:
            sample = sample.sample(30000, random_state=42)
            st.caption("Scatter memakai sampel acak 30.000 baris agar tetap ringan.")
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.scatter(sample["Price"], sample["Quantity"], alpha=0.3)
        ax.set(title="Relationship between Price and Quantity", xlabel="Price", ylabel="Quantity")
        show(fig)
        st.dataframe(df[["Quantity", "Price"]].corr(), width="stretch")

    with tabs[1]:
        fig, ax = plt.subplots(figsize=(13, 5))
        ax.plot(monthly_revenue.index.astype(str), monthly_revenue.values, marker="o")
        ax.set(title="Monthly Revenue Trend", xlabel="Month", ylabel="Revenue")
        plt.setp(ax.get_xticklabels(), rotation=45)
        show(fig)
        st.dataframe(monthly_revenue.to_frame("Revenue"), width="stretch")

    with tabs[2]:
        c = st.columns(2)
        with c[0]:
            st.dataframe(product_revenue.head(20).to_frame("Revenue"), width="stretch")
            barh(product_revenue, "Top 15 Products by Revenue", "Revenue", "Product", figsize=(7, 6))
        with c[1]:
            st.dataframe(product_quantity.head(20).to_frame("Quantity"), width="stretch")
            barh(product_quantity, "Top 15 Products by Quantity Sold", "Total Quantity", "Product", figsize=(7, 6))

    with tabs[3]:
        c = st.columns(2)
        with c[0]:
            st.dataframe(country_revenue.head(20).to_frame("Revenue"), width="stretch")
            barh(country_revenue, "Top 15 Countries by Revenue", "Revenue", "Country", figsize=(7, 6))
        with c[1]:
            st.dataframe(country_quantity.head(20).to_frame("Quantity"), width="stretch")

    with tabs[4]:
        customer_analysis = (
            df.groupby("CustomerID")
            .agg(
                Total_Transaction=("BillNo", "nunique"),
                Total_Quantity=("Quantity", "sum"),
                Total_Revenue=("Revenue", "sum"),
            )
            .sort_values("Total_Revenue", ascending=False)
        )
        st.dataframe(customer_analysis.head(20), width="stretch")
        barh(customer_analysis["Total_Revenue"], "Top 15 Customers by Revenue", "Revenue", "Customer ID")

        st.subheader("Pola transaksi pelanggan")
        customer_pattern = (
            df.groupby("CustomerID")
            .agg(
                Transaction_Count=("BillNo", "nunique"),
                Product_Count=("Itemname", "nunique"),
                Total_Quantity=("Quantity", "sum"),
                Total_Revenue=("Revenue", "sum"),
            )
        )
        st.dataframe(customer_pattern.describe(), width="stretch")
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.scatter(customer_pattern["Transaction_Count"], customer_pattern["Total_Revenue"], alpha=0.4)
        ax.set(title="Customer Transaction Count vs Revenue",
               xlabel="Number of Transactions", ylabel="Total Revenue")
        show(fig)

    with tabs[5]:
        transaction_analysis = df.groupby("BillNo").agg(
            Total_Items=("Quantity", "sum"),
            Transaction_Value=("Revenue", "sum"),
            Unique_Products=("Itemname", "nunique"),
        )
        st.dataframe(transaction_analysis.describe(), width="stretch")
        st.dataframe(
            transaction_analysis.sort_values("Transaction_Value", ascending=False).head(20),
            width="stretch",
        )
        tv = transaction_analysis["Transaction_Value"].dropna()
        clip = st.checkbox("Potong outlier (persentil 1-99)", value=True, key="clip_tv")
        if clip:
            tv = tv[(tv >= tv.quantile(0.01)) & (tv <= tv.quantile(0.99))]
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.hist(tv, bins=50, edgecolor="black")
        ax.set(title="Distribution of Transaction Value", xlabel="Transaction Value", ylabel="Frequency")
        show(fig)

    with tabs[6]:
        correlation = df[["Quantity", "Price", "Revenue"]].corr()
        st.dataframe(correlation, width="stretch")
        fig, ax = plt.subplots(figsize=(7, 5))
        im = ax.imshow(correlation, cmap="coolwarm", vmin=-1, vmax=1)
        fig.colorbar(im, ax=ax, label="Correlation")
        ax.set_xticks(range(len(correlation.columns)), correlation.columns)
        ax.set_yticks(range(len(correlation.columns)), correlation.columns)
        ax.grid(False)
        for i in range(len(correlation)):
            for j in range(len(correlation)):
                ax.text(j, i, f"{correlation.iloc[i, j]:.2f}", ha="center", va="center")
        ax.set_title("Correlation Matrix")
        show(fig)

    with tabs[7]:
        top_c = country_revenue.head(10).index
        top_p = product_revenue.head(10).index
        sub = df[df["Country"].isin(top_c) & df["Itemname"].isin(top_p)]
        pivot = pd.pivot_table(sub, index="Itemname", columns="Country",
                               values="Revenue", aggfunc="sum", fill_value=0)
        st.dataframe(pivot, width="stretch")
        fig, ax = plt.subplots(figsize=(12, 7))
        im = ax.imshow(pivot, aspect="auto", cmap="YlOrRd")
        fig.colorbar(im, ax=ax, label="Revenue")
        ax.set_xticks(range(len(pivot.columns)), pivot.columns, rotation=45, ha="right")
        ax.set_yticks(range(len(pivot.index)), pivot.index)
        ax.grid(False)
        ax.set_title("Product Revenue by Country")
        fig.tight_layout()
        show(fig)

    with tabs[8]:
        top5 = country_revenue.head(5).index
        monthly_country = (
            df[df["Country"].isin(top5)]
            .groupby(["YearMonth", "Country"])["Revenue"].sum()
            .unstack(fill_value=0)
        )
        st.dataframe(monthly_country, width="stretch")
        fig, ax = plt.subplots(figsize=(13, 6))
        for ctry in monthly_country.columns:
            ax.plot(monthly_country.index.astype(str), monthly_country[ctry], marker="o", label=ctry)
        ax.set(title="Monthly Revenue by Country", xlabel="Month", ylabel="Revenue")
        plt.setp(ax.get_xticklabels(), rotation=45)
        ax.legend()
        fig.tight_layout()
        show(fig)

    with tabs[9]:
        c = st.columns(3)
        c[0].metric("Bulan revenue tertinggi", str(monthly_revenue.idxmax()))
        c[1].metric("Bulan revenue terendah", str(monthly_revenue.idxmin()))
        c[2].metric("Total revenue", f"{df['Revenue'].sum():,.2f}")
        c = st.columns(2)
        with c[0]:
            st.write("**Top 5 produk (revenue)**")
            st.dataframe(product_revenue.head(5).to_frame("Revenue"), width="stretch")
            st.write("**Bottom 5 produk (revenue)**")
            st.dataframe(product_revenue.tail(5).to_frame("Revenue"), width="stretch")
        with c[1]:
            st.write("**Top 5 negara (revenue)**")
            st.dataframe(country_revenue.head(5).to_frame("Revenue"), width="stretch")
            st.write("**Bottom 5 negara (revenue)**")
            st.dataframe(country_revenue.tail(5).to_frame("Revenue"), width="stretch")

        st.subheader("Pemisahan data penjualan dan retur")
        df_sales = df[(df["Quantity"] > 0) & (df["Price"] > 0)]
        df_return = df[df["Quantity"] < 0]
        ring = pd.DataFrame({
            "Baris": [len(df), len(df_sales), len(df_return)],
            "Revenue": [df["Revenue"].sum(), df_sales["Revenue"].sum(), df_return["Revenue"].sum()],
        }, index=["Seluruh data (net)", "Penjualan positif", "Retur (Quantity negatif)"])
        st.dataframe(ring.style.format({"Baris": "{:,.0f}", "Revenue": "{:,.2f}"}),
                     width="stretch")

# ===========================================================================
# 5. PREPROCESSING & STATISTIK
# ===========================================================================
elif section == SECTIONS[4]:
    st.header("Preprocessing, Statistik, dan Ekstraksi Fitur")
    df_clean, audit = preprocess(df, data_key)

    st.subheader("Audit tahapan pembersihan data")
    c = st.columns([1, 1])
    with c[0]:
        st.dataframe(audit.style.format("{:,.0f}"), width="stretch")
    with c[1]:
        fig, ax = plt.subplots(figsize=(7, 3.5))
        audit["Baris tersisa"].iloc[::-1].plot(kind="barh", ax=ax, color="#327593")
        ax.set(xlabel="Baris tersisa", ylabel="")
        fig.tight_layout()
        show(fig)

    nota, baris_produk, keranjang, batas, latih, uji = build_baskets(df_clean, data_key, train_ratio)
    populer = baris_produk["Itemname"].value_counts()

    st.subheader("Summary statistik")
    c = st.columns(4)
    c[0].metric("Periode", f"{nota.waktu.min():%d-%m-%Y} s.d. {nota.waktu.max():%d-%m-%Y}")
    c[1].metric("Nota", fmt_int(len(nota)))
    c[2].metric("Produk", fmt_int(len(populer)))
    c[3].metric("Negara", df_clean["Country"].nunique())

    c = st.columns(2)
    with c[0]:
        st.dataframe(df_clean[["Quantity", "Price"]].describe().round(2), width="stretch")
    with c[1]:
        st.caption("Jumlah jenis produk per nota")
        st.dataframe(
            nota.jenis.describe(percentiles=[.25, .5, .75, .9, .99]).to_frame().round(2),
            width="stretch",
        )

    bulanan = nota.groupby(nota.waktu.dt.to_period("M")).size()
    fig, ax = plt.subplots(1, 2, figsize=(14, 5), layout="constrained")
    bulanan.plot.bar(ax=ax[0], color="#327593")
    ax[0].set(title="Jumlah nota per bulan", xlabel="Bulan", ylabel="Jumlah nota")
    populer.head(10).sort_values().plot.barh(ax=ax[1], color="#418573")
    ax[1].set(title="10 produk yang muncul di nota terbanyak", xlabel="Jumlah nota", ylabel="")
    show(fig)
    st.info(
        f"Produk teratas: **{populer.index[0]}** muncul pada {populer.iloc[0]:,} nota "
        f"({populer.iloc[0] / len(nota):.1%}). Median keranjang: {nota.jenis.median():g} jenis. "
        f"Bulan terakhir hanya tercakup sampai {nota.waktu.max():%d-%m-%Y}."
    )

    st.subheader("Pembagian data latih dan uji (kronologis)")
    c = st.columns(3)
    c[0].metric("Batas awal data uji", f"{batas:%d-%m-%Y}")
    c[1].metric("Nota latih", fmt_int(len(latih)))
    c[2].metric("Nota uji", fmt_int(len(uji)))

# ===========================================================================
# 6. PEMODELAN
# ===========================================================================
elif section == SECTIONS[5]:
    st.header("Pemodelan Association Rule (Apriori & FP-Growth)")
    st.write(
        "Keranjang belanja dibentuk per nota, lalu dipecah secara kronologis menjadi data latih "
        "dan data uji. Frequent itemset dicari dengan **Apriori** dan **FP-Growth**, kemudian "
        "aturan asosiasi dibentuk dari data latih."
    )
    st.write(
        f"Parameter saat ini: proporsi latih **{train_ratio:.0%}**, min support **{min_sup:.3f}**, "
        f"min confidence **{min_conf:.2f}**, panjang maks itemset **{max_len}** "
        "(ubah di sidebar > Parameter pemodelan, hasil dihitung ulang otomatis)."
    )

    res = get_mining()
    if res["error"]:
        st.error(res["error"])
    else:
        c = st.columns(4)
        c[0].metric("Nota latih", fmt_int(res["n_latih"]))
        c[1].metric("Nota uji", fmt_int(res["n_uji"]))
        c[2].metric("Fitur produk (total)", fmt_int(res["n_fitur_total"]))
        c[3].metric("Produk memenuhi min support", fmt_int(res["n_fitur"]))

        with st.expander("Contoh matriks transaksi (one-hot, 5x5)"):
            st.dataframe(res["preview_X"], width="stretch")

        st.subheader("10 kombinasi produk dengan support tertinggi")
        st.dataframe(
            res["top_itemset"].style.format({"support": "{:.4f}"}),
            width="stretch", hide_index=True,
        )

        st.subheader("Aturan asosiasi (data latih)")
        aturan = res["aturan"]
        if aturan.empty:
            st.warning(
                "Tidak ada aturan yang memenuhi min confidence dan lift > 1. "
                "Coba turunkan min support atau min confidence."
            )
        else:
            st.success(
                f"{len(aturan)} aturan lolos pada data latih. "
                "Urutan ditetapkan dari lift data latih."
            )
            st.dataframe(
                aturan[["A", "B", "support", "confidence", "lift"]]
                .rename(columns={"A": "Antecedent (A)", "B": "Consequent (B)"})
                .style.format({"support": "{:.4f}", "confidence": "{:.4f}", "lift": "{:.4f}"}),
                width="stretch", hide_index=True,
            )

# ===========================================================================
# 7. EVALUASI
# ===========================================================================
elif section == SECTIONS[6]:
    st.header("Evaluasi Hasil Analisis dan Pemodelan")
    res = get_mining()

    if res["error"]:
        st.error(res["error"])
    else:
        st.subheader("Perbandingan algoritma")
        if res["identik"]:
            st.success("Itemset dan nilai support dari Apriori dan FP-Growth identik.")
        else:
            st.error("Itemset Apriori dan FP-Growth berbeda.")

        c = st.columns([1, 1])
        with c[0]:
            st.dataframe(res["perbandingan"], width="stretch", hide_index=True)
        with c[1]:
            fig, ax = plt.subplots(figsize=(6, 3))
            ax.bar(res["perbandingan"]["Algoritma"], res["perbandingan"]["Waktu (detik)"],
                   color=["#327593", "#418573"])
            ax.set(ylabel="Waktu (detik)", title="Waktu eksekusi")
            fig.tight_layout()
            show(fig)

        st.subheader("Evaluasi aturan pada data uji")
        aturan = res["aturan"]
        if aturan.empty:
            st.warning("Tidak ada aturan untuk dievaluasi.")
        else:
            c = st.columns(3)
            c[0].metric("Aturan pada data latih", len(aturan))
            c[1].metric("Lolos 3 ambang pada data uji", res["n_lolos"])
            c[2].metric("Persentase stabil", f"{res['n_lolos'] / len(aturan):.1%}")
            st.caption(
                "Sebuah aturan dianggap stabil jika pada data uji support >= min support, "
                "confidence >= min confidence, dan lift > 1."
            )

            top_n = st.slider("Jumlah aturan teratas yang ditampilkan", 5, min(50, len(aturan)),
                              min(10, len(aturan)))
            tampil = aturan.head(top_n)
            st.dataframe(
                tampil[["A", "B", "nota_bersama_uji", "support_uji", "confidence",
                        "confidence_uji", "lift", "lift_uji", "lolos_uji"]]
                .rename(columns={"A": "Antecedent (A)", "B": "Consequent (B)"})
                .style.format({
                    "support_uji": "{:.4f}", "confidence": "{:.4f}", "confidence_uji": "{:.4f}",
                    "lift": "{:.4f}", "lift_uji": "{:.4f}",
                }),
                width="stretch", hide_index=True,
            )

            fig, ax = plt.subplots(figsize=(7, 6))
            warna = np.where(aturan["lolos_uji"], "#418573", "#c0504d")
            ax.scatter(aturan["confidence"], aturan["confidence_uji"], c=warna, alpha=0.8)
            lo = float(np.nanmin([aturan["confidence"].min(), aturan["confidence_uji"].min()]))
            ax.plot([lo, 1], [lo, 1], "--", color="gray", label="Latih = Uji")
            ax.set(xlabel="Confidence (latih)", ylabel="Confidence (uji)",
                   title="Stabilitas confidence: latih vs uji (hijau = lolos)")
            ax.legend()
            show(fig)

# ===========================================================================
# 8. KESIMPULAN
# ===========================================================================
else:
    st.header("Kesimpulan")
    st.caption(
        "Angka di bawah merupakan kesimpulan dari notebook dengan dataset dan parameter default "
        "(min support 2%, min confidence 50%, panjang maks itemset 3, data latih 80%)."
    )
    st.markdown(
        """
### 1. Gambaran Data
Dataset berisi 522.064 baris transaksi ritel online periode 1 Desember 2010 – 9 Desember 2011, mencakup 21.663 nota, 4.185 produk, 4.297 pelanggan, dan 30 negara. Data didominasi oleh United Kingdom (±93% baris). Data mentah memiliki beberapa masalah kualitas, yaitu CustomerID hilang sebesar 25,7%, 5.286 baris duplikat, 1.336 transaksi retur (Quantity negatif), 2.511 baris dengan harga nol, serta entri non-barang seperti POSTAGE, MANUAL, dan Adjust bad debt.

### 2. Temuan Eksplorasi Data (EDA)
- Pendapatan tertinggi terjadi pada **November 2011** dan terendah pada **Februari 2011**. Penjualan meningkat sejak September, yang mengindikasikan pola musiman menjelang akhir tahun.
- Produk yang paling sering dibeli adalah **WHITE HANGING HEART T-LIGHT HOLDER**, diikuti JUMBO BAG RED RETROSPOT dan REGENCY CAKESTAND 3 TIER.
- Korelasi antara Quantity dan Price hampir nol, sehingga harga tidak berpengaruh langsung terhadap jumlah pembelian per baris.
- Distribusi Quantity dan Price sangat menceng dengan outlier ekstrem, sehingga data perlu dibersihkan sebelum pemodelan.

### 3. Hasil Preprocessing
Setelah hanya mengambil transaksi penjualan (Quantity dan Price positif), menyeragamkan nama produk, membuang entri non-barang, dan menghapus duplikat, tersisa **512.115 baris, 19.384 nota, dan 3.990 produk**, dengan median 15 jenis produk per keranjang. Data kemudian dibagi secara kronologis menjadi data latih (15.455 nota, sebelum 26 Oktober 2011) dan data uji (3.929 nota).

### 4. Hasil Pemodelan (Association Rule Mining)
- Dengan min support 2%, algoritma **Apriori** dan **FP-Growth** menghasilkan **393 frequent itemset yang identik**, sehingga hasil pemodelan konsisten dan terverifikasi oleh dua algoritma berbeda.
- Pada implementasi ini, Apriori berjalan lebih cepat (2,24 detik) dibandingkan FP-Growth (11,24 detik) karena jumlah produk yang diproses sudah tersaring menjadi 293 produk.
- Dengan min confidence 50% dan lift > 1, terbentuk **64 aturan asosiasi** pada data latih.
- Kombinasi produk yang paling sering dibeli bersama umumnya berasal dari **seri atau desain yang sama**, misalnya JUMBO BAG PINK POLKADOT + JUMBO BAG RED RETROSPOT dan LUNCH BAG RED RETROSPOT + LUNCH BAG SUKI DESIGN.

### 5. Hasil Evaluasi
Sebanyak **30 dari 64 aturan (±47%)** tetap memenuhi ambang support, confidence, dan lift pada data uji. Artinya, aturan-aturan tersebut stabil dan tidak hanya berlaku pada periode data latih. Aturan terkuat yang tetap berlaku antara lain:
- **GARDENERS KNEELING PAD CUP OF TEA → GARDENERS KNEELING PAD KEEP CALM**, dengan confidence 0,71 pada data latih dan 0,74 pada data uji.
- **Seri REGENCY TEACUP AND SAUCER** (Green, Pink, Roses) saling memprediksi pembelian satu sama lain, dengan confidence data uji 0,73–0,85 dan lift di atas 20. Artinya, pelanggan yang membeli satu varian lebih dari 20 kali lebih mungkin membeli varian lainnya dibandingkan pelanggan secara umum.

### 6. Rekomendasi Bisnis
1. **Bundling produk satu seri.** Jual seri Regency Teacup (Green, Pink, Roses) dan Gardeners Kneeling Pad sebagai paket dengan harga khusus.
2. **Cross-selling dan rekomendasi.** Tampilkan produk pasangan sebagai "Produk yang sering dibeli bersama" saat pelanggan melihat atau membeli salah satunya.
3. **Penataan katalog.** Letakkan produk dari seri atau motif yang sama (misalnya Retrospot, Polkadot, Suki) secara berdampingan di katalog maupun halaman toko.
4. **Persiapan stok musiman.** Tambah stok produk-produk tersebut menjelang September–November, saat penjualan mencapai puncaknya.

### 7. Keterbatasan
- Data didominasi pelanggan United Kingdom, sehingga pola yang ditemukan belum tentu berlaku untuk negara lain.
- Periode data hanya sekitar satu tahun, sehingga pola musiman belum dapat dikonfirmasi dari tahun ke tahun.
- Ambang min support 2% membuat produk yang jarang dibeli tidak ikut dianalisis, padahal kombinasinya mungkin tetap bernilai.
- Sebanyak 34 aturan tidak lolos pada data uji, yang menunjukkan sebagian pola pembelian dapat berubah dari waktu ke waktu.
"""
    )

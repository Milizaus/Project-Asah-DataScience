"""Dashboard Analisis Data Pesanan Furnitur — Capstone Asah 2026 (Tim A26-CS022)."""

from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from scipy import stats
import streamlit as st

st.set_page_config(
    page_title="Dashboard Analisis Pesanan — A26-CS022",
    page_icon="🪑",
    layout="wide",
)

PROBLEM_STATUSES = ["Failed Delivery", "Cancelled", "Rescheduled"]

STATUS_COLORS = {
    "Delivered": "#2ecc71",
    "In Transit": "#3498db",
    "Pending": "#95a5a6",
    "Rescheduled": "#f39c12",
    "Failed Delivery": "#e74c3c",
    "Cancelled": "#c0392b",
}


@st.cache_data
def load_data() -> pd.DataFrame:
    """Memuat dataset bersih dari beberapa kemungkinan lokasi relatif."""
    candidates = [
        Path(__file__).resolve().parent.parent / "data" / "online_furniture_retailer_cleaned.csv",
        Path("data/online_furniture_retailer_cleaned.csv"),
        Path("../data/online_furniture_retailer_cleaned.csv"),
    ]
    data_path = next((p for p in candidates if p.exists()), None)
    if data_path is None:
        raise FileNotFoundError("File online_furniture_retailer_cleaned.csv tidak ditemukan.")
    df = pd.read_csv(data_path)
    df["is_problematic"] = df["delivery_status"].isin(PROBLEM_STATUSES)
    return df


def compute_spearman_safe(x: pd.Series, y: pd.Series) -> tuple[float | None, float | None]:
    """Menghitung korelasi Spearman dengan penjagaan jumlah data dan variasi."""
    if len(x) < 3 or x.nunique() < 2 or y.nunique() < 2:
        return None, None
    rho, pval = stats.spearmanr(x, y)
    return float(rho), float(pval)


def compute_pearson_safe(x: pd.Series, y: pd.Series) -> tuple[float | None, float | None]:
    """Menghitung korelasi Pearson dengan penjagaan jumlah data dan variasi."""
    if len(x) < 3 or x.nunique() < 2 or y.nunique() < 2:
        return None, None
    r, pval = stats.pearsonr(x, y)
    return float(r), float(pval)


def apply_sidebar_filters(df: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """Menampilkan filter global di sidebar dan mengembalikan dataframe terfilter serta mode rating."""
    st.sidebar.header("Filter Eksplorasi")

    categories = sorted(df["product_category"].unique())
    selected_cats = st.sidebar.multiselect(
        "Kategori Produk",
        options=categories,
        default=categories,
    )

    statuses = sorted(df["delivery_status"].unique())
    selected_statuses = st.sidebar.multiselect(
        "Status Pengiriman",
        options=statuses,
        default=statuses,
    )

    payments = sorted(df["payment_method"].unique())
    selected_payments = st.sidebar.multiselect(
        "Metode Pembayaran",
        options=payments,
        default=payments,
    )

    min_win, max_win = int(df["delivery_window_days"].min()), int(df["delivery_window_days"].max())
    win_range = st.sidebar.slider(
        "Delivery Window (Hari)",
        min_value=min_win,
        max_value=max_win,
        value=(min_win, max_win),
    )

    min_price, max_price = float(df["product_price"].min()), float(df["product_price"].max())
    price_range = st.sidebar.slider(
        "Product Price (USD)",
        min_value=round(min_price, 2),
        max_value=round(max_price, 2),
        value=(round(min_price, 2), round(max_price, 2)),
    )

    st.sidebar.divider()
    rating_scope = st.sidebar.radio(
        "Cakupan Analisis Rating (Q2 & Q3)",
        options=[
            "Semua Pesanan Ber-rating",
            "Hanya Status Delivered",
        ],
        help=(
            "Pada data sintetis terdapat 547 pesanan Pending/In Transit yang sudah "
            "memiliki rating. Gunakan opsi kedua untuk menguji sensitivitas khusus Delivered."
        ),
    )

    mask = (
        df["product_category"].isin(selected_cats)
        & df["delivery_status"].isin(selected_statuses)
        & df["payment_method"].isin(selected_payments)
        & df["delivery_window_days"].between(win_range[0], win_range[1])
        & df["product_price"].between(price_range[0], price_range[1])
    )
    return df[mask].copy(), rating_scope


def get_rated_subset(df_filtered: pd.DataFrame, rating_scope: str) -> pd.DataFrame:
    """Mengambil subset baris ber-rating sesuai toggle cakupan."""
    rated = df_filtered.dropna(subset=["customer_rating"]).copy()
    if rating_scope == "Hanya Status Delivered":
        rated = rated[rated["delivery_status"] == "Delivered"].copy()
    return rated


def render_kpis(df_filtered: pd.DataFrame, df_rated: pd.DataFrame) -> None:
    """Menampilkan 6 KPI utama di bagian atas dashboard."""
    total_orders = len(df_filtered)
    delivered_count = int((df_filtered["delivery_status"] == "Delivered").sum())
    delivered_pct = (delivered_count / total_orders) * 100
    problem_count = int(df_filtered["is_problematic"].sum())
    problem_pct = (problem_count / total_orders) * 100
    avg_rating = df_rated["customer_rating"].mean() if not df_rated.empty else np.nan
    avg_window = df_filtered["delivery_window_days"].mean()
    avg_order_val = df_filtered["total_amount"].mean()
    total_order_val = df_filtered["total_amount"].sum()

    cols = st.columns(6)
    cols[0].metric("Total Orders", f"{total_orders:,}")
    cols[1].metric("Delivered Rate", f"{delivered_pct:.2f}%", f"{delivered_count:,} order")
    cols[2].metric(
        "Problematic Rate",
        f"{problem_pct:.2f}%",
        f"{problem_count:,} order",
        delta_color="inverse",
    )
    cols[3].metric(
        "Avg Rating",
        f"{avg_rating:.2f} / 5.0" if pd.notna(avg_rating) else "N/A",
        f"n = {len(df_rated):,}",
    )
    cols[4].metric("Avg Delivery Window", f"{avg_window:.2f} hari")
    cols[5].metric("Avg Order Value", f"${avg_order_val:,.2f}", f"Total ${total_order_val:,.0f}")


def render_tab_q1(df_filtered: pd.DataFrame) -> None:
    """Tab Q1: Status & Risiko Pengiriman per Kategori Produk."""
    st.subheader("Q1: Distribusi Status Pengiriman & Kategori Paling Bermasalah")
    st.caption(
        "Status bermasalah mencakup: Failed Delivery, Cancelled, dan Rescheduled."
    )

    col1, col2 = st.columns(2)

    with col1:
        status_df = (
            df_filtered["delivery_status"]
            .value_counts()
            .rename_axis("delivery_status")
            .reset_index(name="Jumlah")
        )
        status_df["Persentase (%)"] = (status_df["Jumlah"] / len(df_filtered) * 100).round(2)

        fig_status = px.bar(
            status_df,
            x="delivery_status",
            y="Persentase (%)",
            color="delivery_status",
            color_discrete_map=STATUS_COLORS,
            text="Persentase (%)",
            hover_data=["Jumlah"],
            title="Persentase Pesanan per Delivery Status",
        )
        fig_status.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
        fig_status.update_layout(showlegend=False, yaxis_range=[0, max(status_df["Persentase (%)"].max() + 5, 25)])
        st.plotly_chart(fig_status, width="stretch")

    with col2:
        prob_cat = (
            df_filtered.groupby("product_category", as_index=False)["is_problematic"]
            .agg(total="count", problematic="sum", rate="mean")
        )
        prob_cat["problem_pct"] = (prob_cat["rate"] * 100).round(2)
        prob_cat = prob_cat.sort_values("problem_pct", ascending=False)
        mean_prob = float(df_filtered["is_problematic"].mean() * 100)

        fig_prob = px.bar(
            prob_cat,
            x="product_category",
            y="problem_pct",
            text="problem_pct",
            color="problem_pct",
            color_continuous_scale="Reds",
            hover_data=["total", "problematic"],
            title="Persentase Status Bermasalah per Kategori Produk",
        )
        fig_prob.add_hline(
            y=mean_prob,
            line_dash="dash",
            line_color="black",
            annotation_text=f"Rata-rata: {mean_prob:.2f}%",
        )
        fig_prob.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
        fig_prob.update_layout(
            coloraxis_showscale=False,
            yaxis_title="% Problematic",
            yaxis_range=[0, max(prob_cat["problem_pct"].max() + 10, 62)],
        )
        st.plotly_chart(fig_prob, width="stretch")

    # Stacked bar komposisi status per kategori
    ct_pct = pd.crosstab(
        df_filtered["product_category"],
        df_filtered["delivery_status"],
        normalize="index",
    ).mul(100).round(2)
    ct_long = ct_pct.reset_index().melt(
        id_vars="product_category",
        var_name="delivery_status",
        value_name="Persentase (%)",
    )
    fig_stack = px.bar(
        ct_long,
        x="product_category",
        y="Persentase (%)",
        color="delivery_status",
        color_discrete_map=STATUS_COLORS,
        title="Komposisi Delivery Status per Kategori Produk (100% Stacked)",
    )
    st.plotly_chart(fig_stack, width="stretch")

    with st.expander("Lihat Detail Tabel Crosstab Subkategori Produk"):
        sub_prob = (
            df_filtered.groupby(["product_category", "product_subcategory"], as_index=False)["is_problematic"]
            .agg(Total="count", Bermasalah="sum", Persentase_Bermasalah="mean")
        )
        sub_prob["Persentase_Bermasalah"] = (sub_prob["Persentase_Bermasalah"] * 100).round(2)
        st.dataframe(sub_prob.sort_values("Persentase_Bermasalah", ascending=False), width="stretch")


def render_tab_q2(df_rated: pd.DataFrame, rating_scope: str) -> None:
    """Tab Q2: Korelasi Jendela Pengiriman & Kepuasan Pelanggan."""
    st.subheader(f"Q2: Jendela Pengiriman (Delivery Window) vs Customer Rating ({rating_scope})")

    if df_rated.empty:
        st.warning("Tidak ada baris ber-rating pada kombinasi filter dan cakupan rating saat ini.")
        return

    rho, p_spear = compute_spearman_safe(df_rated["delivery_window_days"], df_rated["customer_rating"])
    r_pear, p_pear = compute_pearson_safe(df_rated["delivery_window_days"], df_rated["customer_rating"])

    stat_cols = st.columns(3)
    stat_cols[0].metric("Jumlah Baris Ber-rating", f"{len(df_rated):,}")
    stat_cols[1].metric(
        "Spearman rho",
        f"{rho:+.4f}" if rho is not None else "N/A",
        f"p = {p_spear:.4f}" if p_spear is not None else "Data kurang",
    )
    stat_cols[2].metric(
        "Pearson r",
        f"{r_pear:+.4f}" if r_pear is not None else "N/A",
        f"p = {p_pear:.4f}" if p_pear is not None else "Data kurang",
    )

    bins = [0, 3, 7, 10, 14]
    labels = ["1–3 hari", "4–7 hari", "8–10 hari", "11–14 hari"]
    df_rated["window_bin"] = pd.cut(
        df_rated["delivery_window_days"],
        bins=bins,
        labels=labels,
        include_lowest=True,
    )

    col1, col2 = st.columns(2)

    with col1:
        bin_stats = (
            df_rated.groupby("window_bin", observed=True, as_index=False)["customer_rating"]
            .agg(count="count", mean="mean", std="std")
        )
        bin_stats["mean"] = bin_stats["mean"].round(3)

        fig_bin = px.bar(
            bin_stats,
            x="window_bin",
            y="mean",
            text="mean",
            hover_data=["count", "std"],
            color="mean",
            color_continuous_scale="Blues",
            title="Rata-rata Customer Rating per Rentang Delivery Window",
        )
        fig_bin.update_traces(texttemplate="%{text:.3f}", textposition="outside")
        fig_bin.update_layout(
            coloraxis_showscale=False,
            xaxis_title="Rentang Delivery Window",
            yaxis_title="Mean Customer Rating",
            yaxis_range=[0, 5.2],
        )
        st.plotly_chart(fig_bin, width="stretch")

    with col2:
        daily = (
            df_rated.groupby("delivery_window_days", as_index=False)["customer_rating"]
            .agg(count="count", mean="mean")
        )
        daily["mean"] = daily["mean"].round(3)
        global_mean = float(df_rated["customer_rating"].mean())

        fig_line = px.line(
            daily,
            x="delivery_window_days",
            y="mean",
            markers=True,
            hover_data=["count"],
            title="Tren Rata-rata Rating per Hari (1–14 Hari)",
        )
        fig_line.add_hline(
            y=global_mean,
            line_dash="dash",
            line_color="gray",
            annotation_text=f"Mean: {global_mean:.2f}",
        )
        fig_line.update_layout(
            xaxis_title="Delivery Window (Hari)",
            yaxis_title="Mean Customer Rating",
            yaxis_range=[1.0, 5.2],
        )
        st.plotly_chart(fig_line, width="stretch")

    fig_scatter = px.scatter(
        df_rated,
        x="delivery_window_days",
        y="customer_rating",
        color="delivery_status",
        color_discrete_map=STATUS_COLORS,
        opacity=0.65,
        hover_data=["row_id", "product_category", "product_price"],
        title="Sebaran Delivery Window Days vs Customer Rating",
    )
    st.plotly_chart(fig_scatter, width="stretch")


def render_tab_q3(df_rated: pd.DataFrame, rating_scope: str) -> None:
    """Tab Q3: Nilai Pesanan (Product Price) vs Customer Rating per Kategori."""
    st.subheader(f"Q3: Harga Produk vs Customer Rating per Kategori ({rating_scope})")

    if len(df_rated) < 4 or df_rated["product_price"].nunique() < 4:
        st.warning("Jumlah data/variasi harga terfilter tidak cukup untuk membagi kuartil harga (butuh minimal 4 nilai harga unik).")
        return

    df_rated["price_quartile"] = pd.qcut(
        df_rated["product_price"],
        q=4,
        labels=["Q1 (rendah)", "Q2", "Q3", "Q4 (tinggi)"],
        duplicates="drop",
    )

    rho_all, p_all = compute_spearman_safe(df_rated["product_price"], df_rated["customer_rating"])
    st.info(
        f"Korelasi Spearman keseluruhan ({rating_scope}): "
        + (f"**rho = {rho_all:+.4f}, p = {p_all:.4f}**" if rho_all is not None else "**Data tidak mencukupi**")
    )

    col1, col2 = st.columns(2)

    with col1:
        q_bounds = df_rated.groupby("price_quartile", observed=True)["product_price"].agg(["min", "max"]).round(2)
        q_stats = df_rated.groupby("price_quartile", observed=True)["customer_rating"].agg(["count", "mean", "std"]).round(3)
        q_summary = pd.concat([q_bounds, q_stats], axis=1).reset_index()

        fig_q = px.bar(
            q_summary,
            x="price_quartile",
            y="mean",
            text="mean",
            hover_data=["min", "max", "count", "std"],
            color="mean",
            color_continuous_scale="Teal",
            title="Rata-rata Rating per Kuartil Harga (USD)",
        )
        fig_q.update_traces(texttemplate="%{text:.3f}", textposition="outside")
        fig_q.update_layout(coloraxis_showscale=False, yaxis_range=[0, 5.2], yaxis_title="Mean Rating")
        st.plotly_chart(fig_q, width="stretch")
        st.dataframe(q_summary, width="stretch")

    with col2:
        pivot = (
            df_rated.groupby(["product_category", "price_quartile"], observed=True)["customer_rating"]
            .mean()
            .unstack()
            .round(3)
        )
        fig_heat = go.Figure(
            data=go.Heatmap(
                z=pivot.values,
                x=[str(c) for c in pivot.columns],
                y=[str(r) for r in pivot.index],
                colorscale="RdYlGn",
                zmin=1,
                zmax=5,
                text=np.where(pd.isna(pivot.values), "NaN", np.round(pivot.values, 2).astype(str)),
                texttemplate="%{text}",
                hoverongaps=False,
            )
        )
        fig_heat.update_layout(
            title="Heatmap Mean Rating: Product Category × Price Quartile",
            xaxis_title="Price Quartile",
            yaxis_title="Product Category",
        )
        st.plotly_chart(fig_heat, width="stretch")

    # Scatter plot & korelasi per kategori
    fig_scat = px.scatter(
        df_rated,
        x="product_price",
        y="customer_rating",
        color="product_category",
        facet_col="product_category",
        facet_col_wrap=3,
        opacity=0.6,
        hover_data=["row_id", "delivery_status", "delivery_window_days"],
        title="Product Price (USD) vs Customer Rating per Kategori",
    )
    st.plotly_chart(fig_scat, width="stretch")

    cat_corrs = []
    for cat in sorted(df_rated["product_category"].unique()):
        sub = df_rated[df_rated["product_category"] == cat]
        r_c, p_c = compute_spearman_safe(sub["product_price"], sub["customer_rating"])
        cat_corrs.append(
            {
                "product_category": cat,
                "n": len(sub),
                "spearman_rho": round(r_c, 4) if r_c is not None else None,
                "p_value": round(p_c, 4) if p_c is not None else None,
                "Signifikan (alpha=0.05)": bool(p_c < 0.05) if p_c is not None else False,
            }
        )
    st.dataframe(pd.DataFrame(cat_corrs), width="stretch")


def render_tab_data_and_recs(df_filtered: pd.DataFrame, df_rated: pd.DataFrame) -> None:
    """Tab 4: Uji Statistik Lanjutan, Tabel Data Bersih, & Rekomendasi Aneka Furniture."""
    st.subheader("Uji Statistik Lanjutan (Data Terfilter)")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Uji Kruskal-Wallis pada `customer_rating`**")
        cat_groups = [g["customer_rating"].values for _, g in df_rated.groupby("product_category") if len(g) > 0]
        if len(cat_groups) >= 2:
            h_cat, p_cat = stats.kruskal(*cat_groups)
            st.write(f"- Antar `product_category`: `H = {h_cat:.4f}`, `p = {p_cat:.4f}`")
        else:
            st.write("- Antar `product_category`: butuh minimal 2 kategori ber-rating.")

        st_groups = [g["customer_rating"].values for _, g in df_rated.groupby("delivery_status") if len(g) > 0]
        if len(st_groups) >= 2:
            h_st, p_st = stats.kruskal(*st_groups)
            st.write(f"- Antar `delivery_status`: `H = {h_st:.4f}`, `p = {p_st:.4f}`")
        else:
            st.write("- Antar `delivery_status`: butuh minimal 2 status ber-rating.")

    with col2:
        st.markdown("**Uji Chi-Square Independensi**")
        ct_prob = pd.crosstab(df_filtered["product_category"], df_filtered["is_problematic"])
        if ct_prob.shape[0] >= 2 and ct_prob.shape[1] >= 2:
            chi2_p, p_chi_p, dof_p, _ = stats.chi2_contingency(ct_prob)
            st.write(f"- `product_category` vs `is_problematic`: `chi2 = {chi2_p:.4f}`, `dof = {dof_p}`, `p = {p_chi_p:.4f}`")
        else:
            st.write("- `product_category` vs `is_problematic`: butuh minimal 2 kategori & 2 status kelompok.")

        ct_full = pd.crosstab(df_filtered["product_category"], df_filtered["delivery_status"])
        if ct_full.shape[0] >= 2 and ct_full.shape[1] >= 2:
            chi2_f, p_chi_f, dof_f, _ = stats.chi2_contingency(ct_full)
            st.write(f"- `product_category` vs `delivery_status`: `chi2 = {chi2_f:.4f}`, `dof = {dof_f}`, `p = {p_chi_f:.4f}`")
        else:
            st.write("- `product_category` vs `delivery_status`: butuh minimal 2 kategori & 2 status.")

    st.divider()
    st.subheader("Rekomendasi Action Item untuk Aneka Furniture")
    st.markdown(
        """
1. **Strukturkan pencatatan pesanan digital** dengan field wajib: spesifikasi custom (ukuran, bahan kayu, finishing), foto referensi, nominal DP, target tanggal kirim, dan tanggal kirim aktual agar *on-time delivery rate* dapat diukur nyata.
2. **Pantau metrik operasional nyata per jenis produk:** tingkat keterlambatan jadwal (*on-time vs late*), tingkat retur/rework, dan penyebab kendala.
3. **Terapkan Quality Control bertingkat pada pesanan custom bernilai tinggi** melalui konfirmasi spesifikasi tertulis/foto sebelum produksi dan pengecekan ulang sebelum kirim.
4. **Kumpulkan rating pelanggan hanya setelah status `Delivered`** untuk mencegah data bias seperti anomali data sintetis.
        """
    )

    st.divider()
    st.subheader("Eksplorasi Data Bersih Terfilter")
    csv_bytes = df_filtered.drop(columns=["is_problematic"]).to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Unduh Data Terfilter (CSV)",
        data=csv_bytes,
        file_name="online_furniture_retailer_filtered.csv",
        mime="text/csv",
    )
    st.dataframe(df_filtered.drop(columns=["is_problematic"]), width="stretch")


def main() -> None:
    """Entry point aplikasi Streamlit."""
    st.title("🪑 Dashboard Analisis Pesanan & Pengiriman Furnitur")
    st.caption("Capstone Asah 2026 | Tim A26-CS022 — Pengasah Handal | Use Case: Aneka Furniture")

    st.warning(
        "**Catatan Konteks Data:** Dashboard ini menggunakan **dataset sintetis Kaggle** "
        "(*Online Furniture Orders 2025*, nominal USD) sebagai *proxy* untuk mendemonstrasikan "
        "metode monitoring dan analisis — **bukan** data transaksi operasional Aneka Furniture."
    )

    df = load_data()
    df_filtered, rating_scope = apply_sidebar_filters(df)

    if df_filtered.empty:
        st.warning("Tidak ada data yang cocok dengan kombinasi filter saat ini. Silakan ubah filter di sidebar.")
        st.stop()

    df_rated = get_rated_subset(df_filtered, rating_scope)
    render_kpis(df_filtered, df_rated)

    st.divider()
    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "📦 Q1: Status & Risiko",
            "⏱️ Q2: Delivery Window vs Rating",
            "💰 Q3: Harga vs Rating",
            "📋 Statistik, Data & Rekomendasi",
        ]
    )

    with tab1:
        render_tab_q1(df_filtered)
    with tab2:
        render_tab_q2(df_rated, rating_scope)
    with tab3:
        render_tab_q3(df_rated, rating_scope)
    with tab4:
        render_tab_data_and_recs(df_filtered, df_rated)


if __name__ == "__main__":
    main()

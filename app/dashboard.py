import streamlit as st
import pandas as pd
import os
from datetime import datetime
from collections import defaultdict
import plotly.graph_objects as go
import plotly.express as px
from tqdm.auto import tqdm
from base import PipelineLog, ProcessedCsvs, get_all_predictions, QualityResult
from config import PIPELINE_LOG_FILE, DATA_BASE_PATH
from base_sku import (
    get_available_dates, load_csv_for_date,
    get_summary_metrics,
    get_product_type_distribution, get_brand_distribution,
    get_brand_comparison, get_product_type_comparison,
    filter_dataframe, get_row_inference, get_row_truth,
    get_filter_options, get_superclass_distribution, get_superclass_counts
)
from base_quality import (
    get_available_quality_dates, load_quality_csv_for_date,
    get_quality_summary_metrics, get_quality_distribution,
    get_defect_stats_by_quality, get_quality_trend, QUALITY_COLOR_MAP,
)

st.set_page_config(
    page_title="Pipeline Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

log_file_path = PIPELINE_LOG_FILE

@st.cache_data
def fetch_data():
    all_interactions, all_predictions = get_all_predictions(log_file_path)
    log = PipelineLog(log_file_path)
    metadata_analysis = log.collect_product_type_stats()
    df_meta = pd.DataFrame(metadata_analysis)
    return all_interactions, all_predictions, log, metadata_analysis, df_meta

all_interactions, all_predictions, log, metadata_analysis, df_meta = fetch_data()

@st.cache_data
def fetch_sku_data(date):
    return load_csv_for_date(date)

@st.cache_data
def fetch_quality_data(date):
    return load_quality_csv_for_date(date)


def _render_sku_tab():
    st.subheader("🤖 SKU Classification")
    st.write("Conteúdo da aba de classificação de SKU aqui")

    available_dates = get_available_dates()

    if not available_dates:
        st.warning(f"No date folders found in `{DATA_BASE_PATH}`")
        return

    selected_date = st.selectbox("Select date", options=available_dates)

    df_sku = fetch_sku_data(selected_date)

    if df_sku.empty:
        st.warning(f"No CSV found for date `{selected_date}`")
        return

    st.success(f"Loaded {len(df_sku)} rows for {selected_date}")
    st.divider()

    # Summary metrics
    st.subheader("📊 Inference Analysis")
    metrics = get_summary_metrics(df_sku)
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Inferences", metrics['total'])
    with col2:
        st.metric("Unknown SKU", metrics['unknown_sku'], delta=f"{metrics['unknown_sku_pct']:.1f}%")
    with col3:
        st.metric("Correct SKU (known)", f"{metrics['correct_sku']}/{metrics['total_known']}")
    with col4:
        st.metric("Correct Brand", f"{metrics['correct_brand']}/{metrics['total']}")

    # Prediction accuracy rates
    truth_cols = {'brand_truth', 'product_type_truth', 'color_truth'}
    if truth_cols.issubset(df_sku.columns):
        st.divider()
        st.subheader("🎯 Prediction Accuracy")
        col1, col2, col3 = st.columns(3)
        with col1:
            rate = (df_sku['brand'] == df_sku['brand_truth']).mean() * 100
            st.metric("Brand Match Rate", f"{rate:.1f}%")
        with col2:
            rate = (df_sku['product_type'] == df_sku['product_type_truth']).mean() * 100
            st.metric("Product Type Match Rate", f"{rate:.1f}%")
        with col3:
            rate = (df_sku['color'] == df_sku['color_truth']).mean() * 100
            st.metric("Color Match Rate", f"{rate:.1f}%")

    st.divider()
    st.markdown("**Super Class Inference**")
    col1, col2 = st.columns(2)
    with col1:
        sc_status = get_superclass_distribution(df_sku)
        fig = px.pie(
            sc_status, values='count', names='status',
            title='Identified vs Unknown Super Class',
            color='status',
            color_discrete_map={
                'Unknown': '#FF6B6B',
                'Not Found': '#FFA94D',
                'Matched': '#51CF66',
                'Unmatched': '#339AF0'
            }
        )
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        sc_counts = get_superclass_counts(df_sku)
        fig = px.bar(
            sc_counts, x='super_class', y='count',
            title='Super Class Distribution (identified only)',
            color='super_class'
        )
        fig.update_layout(xaxis_tickangle=-45)
        st.plotly_chart(fig, use_container_width=True)

    # Distributions
    col1, col2 = st.columns(2)
    with col1:
        fig = px.bar(get_product_type_distribution(df_sku), x='product_type', y='count',
                    title='Predicted Product Type', color='product_type')
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        fig = px.bar(get_brand_distribution(df_sku), x='brand', y='count',
                    title='Predicted Brand', color='brand')
        st.plotly_chart(fig, use_container_width=True)

    # Comparisons
    col1, col2 = st.columns(2)
    with col1:
        brand_comp = get_brand_comparison(df_sku)
        if not brand_comp.empty:
            fig = px.bar(brand_comp, x='brand_truth', y='count', color='brand',
                        title='Brand Truth vs Predicted', barmode='group')
            st.plotly_chart(fig, use_container_width=True)
    with col2:
        pt_comp = get_product_type_comparison(df_sku)
        if not pt_comp.empty:
            fig = px.bar(pt_comp, x='product_type_truth', y='count', color='product_type',
                        title='Product Type Truth vs Predicted', barmode='group')
            st.plotly_chart(fig, use_container_width=True)

    st.divider()

    # Interaction viewer
    st.subheader("🖼️ Interaction Viewer")
    options = get_filter_options(df_sku)

    col1, col2 = st.columns([1, 2])
    with col1:
        filter_pt = st.selectbox("Filter by product type", options=options['product_types'])
        filter_brand = st.selectbox("Filter by brand", options=options['brands'])
        show_errors_only = st.checkbox("Show errors only", value=False)

    df_filtered = filter_dataframe(df_sku, product_type=filter_pt,
                                   brand=filter_brand, errors_only=show_errors_only)

    with col1:
        st.write(f"**{len(df_filtered)} interactions found**")
        st.download_button(
            "📥 Download filtered CSV",
            data=df_filtered.to_csv(index=False),
            file_name=f"sku_{selected_date}_filtered.csv",
            mime="text/csv",
        )
        selected_idx = st.selectbox(
            "Select interaction",
            options=list(range(len(df_filtered))),
            format_func=lambda i: (
                f"{df_filtered.iloc[i]['id_interacao']} — "
                f"{os.path.basename(df_filtered.iloc[i]['file'])}"
            )
        )

    if len(df_filtered) > 0:
        row = df_filtered.iloc[selected_idx]
        inference = get_row_inference(row)
        truth = get_row_truth(row)

        with col2:
            st.markdown("#### Inference Results")
            info_col1, info_col2 = st.columns(2)

            with info_col1:
                st.markdown("**Predicted**")
                st.write(f"🏷️ SKU: `{inference['skus']}`")
                st.write(f"🔍 Super Class: `{inference['super_class']}` ({inference['confidence']:.2%})")
                st.write(f"🎨 Color: `{inference['color']}` ({inference['color_confidence']:.2%})")
                st.write(f"🏭 Brand: `{inference['brand']}` ({inference['brand_confidence']:.2%})")
                st.write(f"📦 Product Type: `{inference['product_type']}` ({inference['product_type_confidence']:.2%})")

            with info_col2:
                st.markdown("**Ground Truth**")
                st.write(f"🏷️ SKU: `{truth['sku_truth']}`")
                st.write(f"🎨 Color: `{truth['color_truth']}` {'✅' if truth['color_match'] else '❌'}")
                st.write(f"🏭 Brand: `{truth['brand_truth']}` {'✅' if truth['brand_match'] else '❌'}")
                st.write(f"📦 Product Type: `{truth['product_type_truth']}` {'✅' if truth['product_type_match'] else '❌'}")

        # Image
        img_path = row.get('file', '')
        st.markdown("#### Image")
        full_img_path = os.path.join(DATA_BASE_PATH, selected_date,
                                     str(df_filtered.id_interacao.iloc[selected_idx]),
                                     img_path)
        if os.path.exists(full_img_path):
            from PIL import Image as PILImage
            img = PILImage.open(full_img_path).convert("RGB")
            img = img.resize((512, 512))
            st.image(img, caption=f"{row['id_interacao']} — {os.path.basename(img_path)}", width=512)
        else:
            st.warning(f"Image not found: {full_img_path}")


def _render_quality_tab():
    st.subheader("🔍 Quality Results")
    st.write("Resultados do modelo de classificação de qualidade por interação.")

    quality_dates = get_available_quality_dates()

    if not quality_dates:
        st.warning("No quality result CSVs found in the data folder.")
        return

    selected_quality_date = st.selectbox("Select date", options=quality_dates, key="quality_date")

    df_quality = fetch_quality_data(selected_quality_date)

    if df_quality.empty:
        st.warning(f"No quality CSV found for `{selected_quality_date}`.")
        return

    st.success(f"Loaded {len(df_quality)} interactions for {selected_quality_date}")

    # Multi-date trend (only rendered when more than one date is available)
    if len(quality_dates) > 1:
        st.divider()
        st.subheader("📅 Trend Over Time")
        trend_df = get_quality_trend()
        if len(trend_df) > 1:
            col1, col2 = st.columns(2)
            with col1:
                fig = px.line(
                    trend_df, x='date', y=['BOM (%)', 'MEDIO (%)', 'RUIM (%)'],
                    title='Quality Distribution Over Time',
                    markers=True,
                    color_discrete_map={
                        'BOM (%)': QUALITY_COLOR_MAP['BOM'],
                        'MEDIO (%)': QUALITY_COLOR_MAP['MEDIO'],
                        'RUIM (%)': QUALITY_COLOR_MAP['RUIM'],
                    },
                )
                st.plotly_chart(fig, use_container_width=True)
            with col2:
                fig = px.line(
                    trend_df, x='date', y='Avg Defect Area (%)',
                    title='Average Defect Area Over Time (%)',
                    markers=True,
                )
                st.plotly_chart(fig, use_container_width=True)

    st.divider()

    # Summary metrics
    st.subheader("📊 Summary")
    qm = get_quality_summary_metrics(df_quality)
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    with c1:
        st.metric("Total Interactions", qm['total'])
    with c2:
        st.metric("BOM", qm['bom'], delta=f"{qm['bom_pct']:.1f}%")
    with c3:
        st.metric("MEDIO", qm['medio'], delta=f"{qm['medio_pct']:.1f}%")
    with c4:
        st.metric("RUIM", qm['ruim'], delta=f"{qm['ruim_pct']:.1f}%")
    with c5:
        st.metric("Avg Defect Area", f"{qm['avg_area_pct']:.1f}%")
    with c6:
        st.metric("Avg Defect Count", f"{qm['avg_defects']:.1f}")

    st.divider()

    # Overview charts
    st.subheader("📈 Distributions")
    col1, col2 = st.columns(2)

    with col1:
        dist_df = get_quality_distribution(df_quality)
        fig = px.pie(
            dist_df, values='count', names='quality',
            title='Quality Classification Distribution',
            color='quality',
            color_discrete_map=QUALITY_COLOR_MAP,
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig = px.histogram(
            df_quality, x='defect_area_pct',
            color='selo_classificacao_qualidade',
            color_discrete_map=QUALITY_COLOR_MAP,
            nbins=30,
            title='Distribution of Total Defect Area',
            labels={
                'defect_area_pct': 'Defect Area (% of image)',
                'selo_classificacao_qualidade': 'Quality',
            },
        )
        fig.update_layout(barmode='overlay')
        fig.update_traces(opacity=0.75)
        st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)

    with col1:
        fig = px.box(
            df_quality, x='selo_classificacao_qualidade', y='defect_area_pct',
            color='selo_classificacao_qualidade',
            color_discrete_map=QUALITY_COLOR_MAP,
            title='Defect Area by Quality Class',
            labels={
                'selo_classificacao_qualidade': 'Quality',
                'defect_area_pct': 'Defect Area (%)',
            },
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig = px.box(
            df_quality, x='selo_classificacao_qualidade', y='sum_quantidade_defeitos',
            color='selo_classificacao_qualidade',
            color_discrete_map=QUALITY_COLOR_MAP,
            title='Defect Count by Quality Class',
            labels={
                'selo_classificacao_qualidade': 'Quality',
                'sum_quantidade_defeitos': 'Total Defect Count',
            },
        )
        st.plotly_chart(fig, use_container_width=True)

    # Defect type breakdown
    st.subheader("🔨 Defect Type Breakdown")
    col1, col2 = st.columns(2)

    with col1:
        fig = px.box(
            df_quality, x='selo_classificacao_qualidade', y='QTD_Amassados',
            color='selo_classificacao_qualidade',
            color_discrete_map=QUALITY_COLOR_MAP,
            title='Amassados (Dents) by Quality Class',
            labels={'selo_classificacao_qualidade': 'Quality', 'QTD_Amassados': 'Qty Amassados'},
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig = px.box(
            df_quality, x='selo_classificacao_qualidade', y='QTD_Riscos',
            color='selo_classificacao_qualidade',
            color_discrete_map=QUALITY_COLOR_MAP,
            title='Riscos (Scratches) by Quality Class',
            labels={'selo_classificacao_qualidade': 'Quality', 'QTD_Riscos': 'Qty Riscos'},
        )
        st.plotly_chart(fig, use_container_width=True)

    fig = px.scatter(
        df_quality, x='QTD_Amassados', y='QTD_Riscos',
        color='selo_classificacao_qualidade',
        color_discrete_map=QUALITY_COLOR_MAP,
        size='defect_area_pct',
        hover_data=['id_interacao', 'sum_quantidade_defeitos'],
        title='Amassados vs Riscos (bubble size = defect area %)',
        labels={
            'QTD_Amassados': 'Amassados',
            'QTD_Riscos': 'Riscos',
            'defect_area_pct': 'Defect Area (%)',
            'selo_classificacao_qualidade': 'Quality',
        },
    )
    st.plotly_chart(fig, use_container_width=True)

    # Stats section: multi-class → averages table; single class → percentile breakdown
    n_classes = df_quality['selo_classificacao_qualidade'].nunique()
    if n_classes > 1:
        st.subheader("📋 Averages by Quality Class")
        stats_df = get_defect_stats_by_quality(df_quality)
        stats_df.columns = ['Quality', 'Avg Area (%)', 'Avg Defects', 'Avg Amassados', 'Avg Riscos', 'Count']
        for col in ['Avg Area (%)', 'Avg Defects', 'Avg Amassados', 'Avg Riscos']:
            stats_df[col] = stats_df[col].round(2)
        st.dataframe(stats_df, use_container_width=True, hide_index=True)
    else:
        st.subheader("📋 Defect Distribution Breakdown")
        desc = (
            df_quality[['defect_area_pct', 'sum_quantidade_defeitos', 'QTD_Amassados', 'QTD_Riscos']]
            .describe()
            .T[['min', '25%', '50%', '75%', 'max', 'mean']]
            .round(2)
        )
        desc.index = ['Defect Area (%)', 'Defect Count', 'Amassados', 'Riscos']
        st.dataframe(desc, use_container_width=True)

        col1, col2 = st.columns(2)
        with col1:
            fig = px.histogram(
                df_quality, x='defect_area_pct', nbins=20,
                title='Defect Area Percentile Distribution',
                labels={'defect_area_pct': 'Defect Area (%)'},
            )
            for quantile, label in [(0.25, 'P25'), (0.5, 'P50'), (0.75, 'P75')]:
                val = df_quality['defect_area_pct'].quantile(quantile)
                fig.add_vline(x=val, line_dash='dash',
                              annotation_text=label, annotation_position='top right')
            st.plotly_chart(fig, use_container_width=True)
        with col2:
            fig = px.histogram(
                df_quality, x='sum_quantidade_defeitos', nbins=15,
                title='Defect Count Percentile Distribution',
                labels={'sum_quantidade_defeitos': 'Total Defects'},
            )
            for quantile, label in [(0.25, 'P25'), (0.5, 'P50'), (0.75, 'P75')]:
                val = df_quality['sum_quantidade_defeitos'].quantile(quantile)
                fig.add_vline(x=val, line_dash='dash',
                              annotation_text=label, annotation_position='top right')
            st.plotly_chart(fig, use_container_width=True)

    # Interaction explorer
    st.divider()
    st.subheader("🔎 Interaction Explorer")

    quality_options = ['All'] + sorted(df_quality['selo_classificacao_qualidade'].unique().tolist())
    filter_quality = st.selectbox("Filter by quality class", options=quality_options, key="quality_filter")

    df_q_filtered = df_quality.copy()
    if filter_quality != 'All':
        df_q_filtered = df_q_filtered[df_q_filtered['selo_classificacao_qualidade'] == filter_quality]

    display_df = (
        df_q_filtered[['id_interacao', 'selo_classificacao_qualidade',
                        'defect_area_pct', 'sum_quantidade_defeitos',
                        'QTD_Amassados', 'QTD_Riscos']]
        .rename(columns={
            'id_interacao': 'Interaction',
            'selo_classificacao_qualidade': 'Quality',
            'defect_area_pct': 'Defect Area (%)',
            'sum_quantidade_defeitos': 'Defect Count',
            'QTD_Amassados': 'Amassados',
            'QTD_Riscos': 'Riscos',
        })
        .sort_values('Defect Area (%)', ascending=False)
    )

    st.write(f"**{len(display_df)} interactions**")
    st.download_button(
        "📥 Download CSV",
        data=display_df.to_csv(index=False),
        file_name=f"quality_{selected_quality_date}_filtered.csv",
        mime="text/csv",
    )
    st.dataframe(display_df, use_container_width=True, hide_index=True)


def main():
    st.title("📊 Pipeline Dashboard")
    st.markdown("Real-time visualization of the pipeline.log execution data")

    with st.sidebar:
        st.title("🛠️ Controls")
        if st.button("🔄 Refresh Data"):
            st.cache_data.clear()
            st.rerun()
        st.divider()
        st.caption("Pipeline dashboard for AI quality and SKU classification results.")

    if not log.has_data():
        st.warning("No log data found in the file.")
        return

    main_tab1, main_tab2, main_tab3 = st.tabs(["📊 Pipeline Analysis", "🤖 SKU Classification", "🔍 Quality Results"])

    with main_tab1:
        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Total Log Entries", len(log.logs['timestamps']))

        with col2:
            st.metric("Processed Directories", len(log.logs['processed_dirs']))

        with col3:
            total_defects = log.get_total_defects('quantidade_defeitos')
            st.metric("Total Defects Found", int(total_defects))

        st.divider()

        tab1, tab2, tab3, tab4, tab5 = st.tabs([
            "📈 Timeline",
            "🔴 Defects Analysis",
            "✅ Quality Classification",
            "📋 Raw Logs",
            "📂 Visualize Interactions"
        ])

        with tab1:
            st.subheader("Pipeline Execution Timeline")

            time_counts = defaultdict(int)
            for ts in log.get_all_ts():
                date_hour = ts.replace(minute=0, second=0, microsecond=0)
                time_counts[date_hour] += 1

            sorted_times = sorted(time_counts.items())
            if sorted_times:
                df_timeline = pd.DataFrame({
                    'Timestamp': [t[0] for t in sorted_times],
                    'Operations': [t[1] for t in sorted_times]
                })
                fig = px.line(df_timeline, x='Timestamp', y='Operations',
                             title='Operations per Hour', markers=True)
                fig.update_layout(hovermode='x unified')
                st.plotly_chart(fig, use_container_width=True)

            log_level_counts = defaultdict(int)
            for level in log.logs['log_levels']:
                log_level_counts[level] += 1

            if log_level_counts:
                fig = px.pie(values=list(log_level_counts.values()),
                            names=list(log_level_counts.keys()),
                            title='Log Level Distribution')
                st.plotly_chart(fig, use_container_width=True)

        with tab2:
            msg_main = ('Nesta seção apresentamos os resultados da análise de defeitos de uma hierarquica, '
                        'iniciando com uma visão geral dos tipos de defeitos encontrados, seguida por uma '
                        'análise detalhada da distribuição dos defeitos por tipo de produto e marca.')
            st.text(msg_main)
            st.subheader("Defects Analysis")
            st.text('Análise global dos defeitos encontrados no log do pipeline.')

            col1, col2 = st.columns(2)
            with col1:
                if log.get_classification_names_count():
                    data_plot = []
                    for name in log.get_classification_names_count():
                        total_defect = log.get_classification_names_count()[name]
                        data_plot.append(go.Bar(name=name.upper(), x=['Defects'], y=[total_defect]))
                    fig = go.Figure(data=data_plot)
                    fig.update_layout(barmode='group', title='Defect Types Count')
                    st.plotly_chart(fig, use_container_width=True)

            with col2:
                if log.logs['defect_stats']['area_defeitos']:
                    df_area = pd.DataFrame({'Area': log.logs['defect_stats']['area_defeitos']})
                    fig = px.histogram(df_area, x='Area', nbins=50, title='Distribution of Defect Areas')
                    st.plotly_chart(fig, use_container_width=True)

            if metadata_analysis.empty:
                st.info("No product metadata available — pipeline log contains no processed interaction data.")
            else:
                fig = px.box(metadata_analysis, x='product_type', y='qtd_amassos', color='product_type',
                                title='Qtd Amassos by Product Type')
                st.plotly_chart(fig, use_container_width=True)

                fig = px.box(metadata_analysis, x='product_type', y='qtd_riscos', color='product_type',
                                title='Qtd Riscos by Product Type')
                st.plotly_chart(fig, use_container_width=True)

                fig = px.box(metadata_analysis, x='product_type', y='area_defeitos', color='product_type',
                                title='Defect Area by Product Type')
                st.plotly_chart(fig, use_container_width=True)

                st.subheader("Product Type and Brand Analysis")
                st.text('O objetivo desta análise é comparar as estatísticas de defeitos considerando o tipo de produto e as suas respectivas marcas.')

                fig = px.box(metadata_analysis, x='product_type', y='qtd_amassos', color='brand',
                                title='Qtd Amassos by Product Type and Brand')
                st.plotly_chart(fig, use_container_width=True)

                fig = px.box(metadata_analysis, x='product_type', y='qtd_riscos', color='brand',
                                title='Qtd Riscos by Product Type and Brand')
                st.plotly_chart(fig, use_container_width=True)

                fig = px.box(metadata_analysis, x='product_type', y='area_defeitos', color='brand',
                                title='Defect Area by Product Type and Brand')
                st.plotly_chart(fig, use_container_width=True)

                st.subheader("Product Type Analysis")
                user_product = st.selectbox("Select Product Type", options=metadata_analysis['product_type'].unique())
                filtered_data = metadata_analysis[metadata_analysis['product_type'] == user_product]
                col1, col2, col3 = st.columns(3)
                with col1:
                    fig = px.box(filtered_data, x='brand', y='qtd_amassos', color='brand',
                                    title=f'Qtd Amassos for {user_product} by Brand')
                    st.plotly_chart(fig, use_container_width=True)
                with col2:
                    fig = px.box(filtered_data, x='brand', y='qtd_riscos', color='brand',
                                    title=f'Qtd Riscos for {user_product} by Brand')
                    st.plotly_chart(fig, use_container_width=True)
                with col3:
                    fig = px.box(filtered_data, x='brand', y='area_defeitos', color='brand',
                                    title=f'Defect Area for {user_product} by Brand')
                    st.plotly_chart(fig, use_container_width=True)

            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Total Riscos", int(log.get_total_defects('riscos')))
            with col2:
                st.metric("Total Amassados", int(log.get_total_defects('amassados')))
            with col3:
                avg_area = log.get_total_defects('area_defeitos') / len(log.logs['defect_stats']['area_defeitos']) if log.logs['defect_stats']['area_defeitos'] else 0
                st.metric("Avg Defect Area", f"{avg_area:.4f}")
            with col4:
                max_area = max(log.logs['defect_stats']['area_defeitos']) if log.logs['defect_stats']['area_defeitos'] else 0
                st.metric("Max Defect Area", f"{max_area:.4f}")

        with tab3:
            st.subheader("Quality Classification")

            if log.logs['quality_classifications']:
                fig = px.pie(
                    values=list(log.logs['quality_classifications'].values()),
                    names=list(log.logs['quality_classifications'].keys()),
                    title='Product Quality Distribution',
                    color_discrete_map={'BOM': '#51CF66', 'RUIM': '#FF6B6B', 'MEDIO': '#FFD43B'}
                )
                st.plotly_chart(fig, use_container_width=True)

                st.dataframe(
                    pd.DataFrame({
                        'Classification': list(log.logs['quality_classifications'].keys()),
                        'Count': list(log.logs['quality_classifications'].values())
                    }).sort_values('Count', ascending=False),
                    use_container_width=True,
                    hide_index=True
                )

            if metadata_analysis.empty:
                st.info("No product metadata available for quality breakdown by type and brand.")
            else:
                st.subheader("Quality Classification by Product Type and Brand")
                unique_combinations = metadata_analysis.groupby(['product_type', 'brand']).size().reset_index(name='count')
                cols_per_row = 5
                for idx, (_, row) in enumerate(unique_combinations.iterrows()):
                    if idx % cols_per_row == 0:
                        cols = st.columns(cols_per_row)
                    product_type = row['product_type']
                    brand = row['brand']
                    filtered_data = metadata_analysis[
                        (metadata_analysis['product_type'] == product_type) &
                        (metadata_analysis['brand'] == brand)
                    ]
                    qual_counts = filtered_data['selo_classificação_qualidade'].value_counts()
                    if not qual_counts.empty:
                        fig = px.pie(
                            values=qual_counts.values,
                            names=qual_counts.index,
                            title=f'{product_type} - {brand}',
                            color_discrete_map={'BOM': '#51CF66', 'RUIM': '#FF6B6B', 'MEDIO': '#FFD43B'}
                        )
                        with cols[idx % cols_per_row]:
                            st.plotly_chart(fig, use_container_width=True)

        with tab4:
            st.subheader("Raw Log Entries")
            col1, col2 = st.columns(2)
            with col1:
                log_level_filter = st.multiselect(
                    "Filter by Log Level",
                    options=sorted(set(log.logs['log_levels'])),
                    default=sorted(set(log.logs['log_levels']))
                )
            with col2:
                num_entries = st.slider(
                    "Number of entries to display",
                    min_value=2,
                    max_value=len(log.logs['timestamps']),
                    value=min(100, len(log.logs['timestamps']))
                )
            df_logs = pd.DataFrame({
                'Timestamp': log.get_all_ts(),
                'Level': log.logs['log_levels'],
                'Message': log.logs['messages']
            })
            df_logs = df_logs[df_logs['Level'].isin(log_level_filter)]
            df_logs = df_logs.tail(num_entries)
            st.dataframe(df_logs, use_container_width=True, hide_index=True)

        with tab5:
            st.subheader("Visualize Interactions")
            st.markdown("### Legenda para as cores dos defeitos:")
            st.markdown("- <span style='color:red'>**Amassado**</span>", unsafe_allow_html=True)
            st.markdown("- <span style='color:green'>**Risco**</span>", unsafe_allow_html=True)
            st.markdown("- <span style='color:blue'>**Múltiplos defeitos**</span>", unsafe_allow_html=True)

            if not all_interactions:
                st.info("No interactions available to visualize.")
            else:
                interaction2prediction = {interaction: all_predictions[idx] for idx, interaction in enumerate(all_interactions)}
                product_type2interaction = {}
                for pt in df_meta['product_type'].unique():
                    interactions_pt = df_meta[df_meta['product_type'] == pt]['interaction_id'].tolist()
                    product_type2interaction[pt] = interactions_pt

                all_types = ['All'] + list(product_type2interaction.keys())
                selected_product_type_index = st.selectbox(
                    "Select Product Type to Filter Interactions",
                    options=list(range(len(all_types))),
                    format_func=lambda idx: str(all_types[idx]),
                    key="product_type_filter"
                )
                selected_product_type = all_types[selected_product_type_index]

                if selected_product_type == 'All':
                    filtered_interactions = all_interactions
                else:
                    filtered_interactions = product_type2interaction.get(selected_product_type, [])

                st.write(f"Selected Product Type: {selected_product_type} with {len(filtered_interactions)} options")

                interaction_index = st.selectbox(
                    "Select an interaction to visualize",
                    options=list(range(len(filtered_interactions))),
                    format_func=lambda idx: str(filtered_interactions[idx]),
                    key="interaction_index",
                )
                interaction_selected = filtered_interactions[interaction_index]
                st.write(f"Selected interaction: {interaction_selected}")
                st.write(f"Selected index: {interaction_index}")

                if interaction_selected is not None:
                    log_data_interaction = interaction2prediction.get(interaction_selected)
                    st.json(log_data_interaction)
                    qr = QualityResult(log_data_interaction)
                    interaction_summary_df = qr.get_summary()
                    st.dataframe(interaction_summary_df, use_container_width=True, hide_index=True)
                    images = qr.get_image_with_defects(new_size=512)
                    for img_name, img in images:
                        st.write(f"**{img_name}**")
                        st.image(img, use_container_width=True)

    with main_tab2:
        _render_sku_tab()

    with main_tab3:
        _render_quality_tab()


if __name__ == "__main__":
    main()

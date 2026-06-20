import pandas as pd
import os

from config import DATA_BASE_PATH, DATE_FOLDER_PREFIX

QUALITY_COLOR_MAP = {'BOM': '#51CF66', 'RUIM': '#FF6B6B', 'MEDIO': '#FFD43B'}


def get_available_quality_dates(base_path: str = DATA_BASE_PATH) -> list:
    folders = [
        f for f in os.listdir(base_path)
        if os.path.isdir(os.path.join(base_path, f)) and f.startswith(DATE_FOLDER_PREFIX)
    ]
    return sorted(
        [f for f in folders
         if os.path.exists(os.path.join(base_path, f, f"{f}_quality_result.csv"))],
        reverse=True,
    )


def load_quality_csv_for_date(date: str, base_path: str = DATA_BASE_PATH) -> pd.DataFrame:
    csv_path = os.path.join(base_path, date, f"{date}_quality_result.csv")
    if not os.path.exists(csv_path):
        return pd.DataFrame()
    df = pd.read_csv(csv_path)
    df['date'] = date
    df['defect_area_pct'] = (df['sum_area_total_defeitos'] * 100).round(2)
    return df


def get_quality_summary_metrics(df: pd.DataFrame) -> dict:
    total = len(df)
    counts = df['selo_classificacao_qualidade'].value_counts().to_dict()
    bom = counts.get('BOM', 0)
    medio = counts.get('MEDIO', 0)
    ruim = counts.get('RUIM', 0)
    avg_area = df['sum_area_total_defeitos'].mean() if total else 0
    return {
        'total': total,
        'bom': bom,
        'medio': medio,
        'ruim': ruim,
        'bom_pct': bom / total * 100 if total else 0,
        'medio_pct': medio / total * 100 if total else 0,
        'ruim_pct': ruim / total * 100 if total else 0,
        'avg_area': avg_area,
        'avg_area_pct': avg_area * 100,
        'avg_defects': df['sum_quantidade_defeitos'].mean() if total else 0,
    }


def get_quality_distribution(df: pd.DataFrame) -> pd.DataFrame:
    counts = df['selo_classificacao_qualidade'].value_counts().reset_index()
    counts.columns = ['quality', 'count']
    return counts


def get_defect_stats_by_quality(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby('selo_classificacao_qualidade')
        .agg(
            avg_area_pct=('defect_area_pct', 'mean'),
            avg_defects=('sum_quantidade_defeitos', 'mean'),
            avg_amassados=('QTD_Amassados', 'mean'),
            avg_riscos=('QTD_Riscos', 'mean'),
            count=('id_interacao', 'count'),
        )
        .reset_index()
        .rename(columns={'selo_classificacao_qualidade': 'quality'})
    )


def get_quality_trend(base_path: str = DATA_BASE_PATH) -> pd.DataFrame:
    """Aggregate quality metrics across all available dates for trend charts."""
    dates = get_available_quality_dates(base_path)
    rows = []
    for date in dates:
        df = load_quality_csv_for_date(date, base_path)
        if df.empty:
            continue
        m = get_quality_summary_metrics(df)
        rows.append({
            'date': date,
            'BOM (%)': round(m['bom_pct'], 1),
            'MEDIO (%)': round(m['medio_pct'], 1),
            'RUIM (%)': round(m['ruim_pct'], 1),
            'Avg Defect Area (%)': round(m['avg_area_pct'], 2),
            'Avg Defects': round(m['avg_defects'], 1),
            'Total': m['total'],
        })
    return pd.DataFrame(rows)

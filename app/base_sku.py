import pandas as pd
import glob
import os

from config import DATA_BASE_PATH, DATE_FOLDER_PREFIX, GROUND_TRUTH_CSV


def get_available_dates(base_path: str = DATA_BASE_PATH) -> list:
    folders = [f for f in os.listdir(base_path)
               if os.path.isdir(os.path.join(base_path, f))
               and f.startswith(DATE_FOLDER_PREFIX)]
    return sorted(
        [f for f in folders
         if os.path.exists(os.path.join(base_path, f, f"{f}_sku_result.csv"))],
        reverse=True,
    )

def load_csv_for_date(date: str, base_path: str = DATA_BASE_PATH) -> pd.DataFrame:
    csv_path = os.path.join(base_path, date, f"{date}_sku_result.csv")
    if not os.path.exists(csv_path):
        return pd.DataFrame()
    df = pd.read_csv(csv_path)
    df['date'] = date
    return df

def get_image_path_from_row(row: pd.Series) -> str:
    return row.get('file', '')  # already full path in CSV

def load_csvs(path: str) -> pd.DataFrame:
    files = glob.glob(os.path.join(path, "**/*.csv"), recursive=True)
    if not files:
        return pd.DataFrame()
    dfs = []
    for f in files:
        try:
            df = pd.read_csv(f)
            date_str = os.path.basename(os.path.dirname(f))
            df['date'] = date_str
            df['source_file'] = os.path.basename(f)
            dfs.append(df)
        except Exception as e:
            print(f"Could not read {f}: {e}")
    return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()


def get_daily_interactions(df: pd.DataFrame) -> pd.DataFrame:
    daily = df.groupby('date')['id_interacao'].nunique().reset_index()
    daily.columns = ['Date', 'Interactions']
    return daily

def get_num_matched_skus(df_predicted) -> int:
    df_reference = pd.read_csv(GROUND_TRUTH_CSV)
    list_sku_truth = df_predicted['sku_truth'].values.tolist()
    list_class_predicted = df_predicted['super_class'].values.tolist()
    print(list_class_predicted)
    print(list_sku_truth)
    list_real_class = []
    for sku in list_sku_truth:
        found = False  # flag
        
        for _, value in df_reference.iterrows():
            if sku in value['SKU']:
                list_real_class.append(value['sintetic_label'])
                found = True
                break  # importante parar após encontrar
        
        if not found:
            list_real_class.append(-1)  
            
    print(list_real_class)
    matched = sum(1 for pred, real in zip(list_class_predicted, list_real_class) if int(pred) == real)
    unmatched = sum(1 for pred, real in zip(list_class_predicted, list_real_class) if int(pred) != real and real != -1)
    not_found = sum(1 for real in list_real_class if real == -1)
    print(f'Number of matched SKUs: {matched}')
    return matched, unmatched, not_found

def get_superclass_distribution(df: pd.DataFrame) -> pd.DataFrame:
    known = df[df['super_class'].astype(str).str.lower() != 'unknown'].copy()
    matched, unmatched, not_found = get_num_matched_skus(known) 
    dict_counts = {
        'unknown': (df['super_class'].astype(str).str.lower() == 'unknown').sum(),
        'matched': matched,
        'unmatched': unmatched,
        'not_found': not_found
    }  

    counts = pd.DataFrame(list(dict_counts.items()), columns=['status', 'count'])
    
    return counts


def get_superclass_counts(df: pd.DataFrame) -> pd.DataFrame:
    known = df[df['super_class'].astype(str).str.lower() != 'unknown']
    counts = known['super_class'].value_counts().reset_index()
    counts.columns = ['super_class', 'count']
    return counts


def get_summary_metrics(df: pd.DataFrame) -> dict:
    

    total = len(df)
    unknown_sku = (df['skus'] == 'unknown').sum()
    known = df[df['super_class'] != 'unknown']
    
    correct_sku, unmatched_sku, not_found_sku = get_num_matched_skus(known) 

    correct_brand = (df['brand'] == df['brand_truth']).sum() if 'brand_truth' in df.columns else 0

    return {
        'total': total,
        'unknown_sku': unknown_sku,
        'unknown_sku_pct': unknown_sku / total * 100 if total > 0 else 0,
        'correct_sku': correct_sku,
        'unmatched_sku': unmatched_sku,
        'not_found_sku': not_found_sku,
        'total_known': len(known),
        'correct_brand': correct_brand,
    }


def get_product_type_distribution(df: pd.DataFrame) -> pd.DataFrame:
    counts = df['product_type'].value_counts().reset_index()
    counts.columns = ['product_type', 'count']
    return counts


def get_brand_distribution(df: pd.DataFrame) -> pd.DataFrame:
    counts = df['brand'].value_counts().reset_index()
    counts.columns = ['brand', 'count']
    return counts


def get_brand_comparison(df: pd.DataFrame) -> pd.DataFrame:
    if 'brand_truth' not in df.columns:
        return pd.DataFrame()
    return df.groupby(['brand_truth', 'brand']).size().reset_index(name='count')


def get_product_type_comparison(df: pd.DataFrame) -> pd.DataFrame:
    if 'product_type_truth' not in df.columns:
        return pd.DataFrame()
    return df.groupby(['product_type_truth', 'product_type']).size().reset_index(name='count')


def filter_dataframe(df: pd.DataFrame, date: str = 'All', product_type: str = 'All',
                     brand: str = 'All', errors_only: bool = False) -> pd.DataFrame:
    df_filtered = df.copy()
    if date != 'All':
        df_filtered = df_filtered[df_filtered['date'] == date]
    if product_type != 'All':
        df_filtered = df_filtered[df_filtered['product_type'] == product_type]
    if brand != 'All':
        df_filtered = df_filtered[df_filtered['brand'] == brand]
    if errors_only and 'brand_truth' in df_filtered.columns:
        df_filtered = df_filtered[df_filtered['brand'] != df_filtered['brand_truth']]
    return df_filtered


def get_row_inference(row: pd.Series) -> dict:
    return {
        'skus': row.get('skus', 'N/A'),
        'super_class': row.get('super_class', 'N/A'),
        'agregated_features': row.get('agregated_features', 'N/A'),
        'confidence': row.get('confidence', 0),
        'color': row.get('color', 'N/A'),
        'color_confidence': row.get('color_confidence', 0),
        'brand': row.get('brand', 'N/A'),
        'brand_confidence': row.get('brand_confidence', 0),
        'product_type': row.get('product_type', 'N/A'),
        'product_type_confidence': row.get('product_type_confidence', 0),
    }

def get_row_truth(row: pd.Series) -> dict:
    return {
        'sku_truth': row.get('sku_truth', 'N/A'),
        'color_truth': row.get('color_truth', 'N/A'),
        'brand_truth': row.get('brand_truth', 'N/A'),
        'product_type_truth': row.get('product_type_truth', 'N/A'),
        'color_match': row.get('color') == row.get('color_truth'),
        'brand_match': row.get('brand') == row.get('brand_truth'),
        'product_type_match': row.get('product_type') == row.get('product_type_truth'),
    }


def get_image_path(base_path: str, date: str, interaction_id: str, file_name: str) -> str:
    return os.path.join(base_path, date, str(interaction_id), file_name)


def get_filter_options(df: pd.DataFrame) -> dict:
    return {
        'dates': ['All'] + sorted(df['date'].unique().tolist()),
        'product_types': ['All'] + sorted(df['product_type'].dropna().unique().tolist()),
        'brands': ['All'] + sorted(df['brand'].dropna().unique().tolist()),
    }

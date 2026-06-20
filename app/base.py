import os
import pandas as pd
from collections import defaultdict
from tqdm.auto import tqdm

import json
import re

import streamlit as st
import pandas as pd
import json
import re
from datetime import datetime
from collections import defaultdict
import plotly.graph_objects as go
import plotly.express as px
from tqdm.auto import tqdm
from PIL import Image, ImageDraw
import numpy as np

from config import INTERACTION_PROCESSED_DATA_DIR, PIPELINE_LOG_FILE

class QualityResult:
    def __init__(self, json_data):
        self.sum_area_total_defeitos = json_data.get('sum_area_total_defeitos', 0)
        self.sum_quantidade_defeitos = json_data.get('sum_quantidade_defeitos', 0)
        self.QTD_Amassados = json_data.get('QTD_Amassados', 0)
        self.QTD_Riscos = json_data.get('QTD_Riscos', 0)
        self.selo_classificação_qualidade = json_data.get('selo_classificação_qualidade', 'Desconecido')
        """
        for v in json_data.get('details_per_image', []):
            print("\n\n")
            print(v)
            print(type(v))
            print(v.keys())
            print('\n\n')
        """
        self.details_per_image = {
            img_data['image_name']: ImageResult(img_data) 
            for img_data in json_data.get('details_per_image', [])
            }

    def get_image_with_defects(self, color="red", width=2, new_size=None):
        images_with_defects = []
        for img_name, img_result in self.details_per_image.items():
            if img_result.quantidade_defeitos > 0:
                print(f'Processing {img_name} with {img_result.quantidade_defeitos} defects.')
                img_path = img_name
                if os.path.exists(img_path):
                    img_with_boxes = img_result.draw_defect_boxes(
                        img_path, new_size=new_size
                        )
                    images_with_defects.append((img_name, img_with_boxes))
                else:
                    print(f"Image file not found: {img_path}")
            else:
                print(f"No defects found in image: {img_name}")
        return images_with_defects
    
    def get_summary(self):
        img_summaries = []
        for img_name, img_result in self.details_per_image.items():
            summary = img_result.get_image_summary()
            img_summaries.append(summary)
        return pd.DataFrame(img_summaries)


class ImageResult:
    def __init__(self, json_data):
        self.image_name = json_data.get('image_name', 'Unknown')
        self.tamanho_imagem = json_data.get('tamanho_imagem', [0, 0])
        self.area_total = json_data.get('area_total_imagem', 0)
        self.area_total_defeitos = json_data.get('area_total_defeitos', 0)
        self.quantidade_defeitos = json_data.get('quantidade_defeitos', 0)
        self.previsoes = [
            PredictionResult(pred) 
            for pred in json_data.get('previsões', [])
            ]

    def draw_defect_boxes(self, img_path, color="red", width=2, new_size=None):
        # This function uses PIL to draw boxes on the image 
        # based on the localization data
        img = Image.open(img_path).convert('RGB')
        
        print(f'Processing {len(self.previsoes)} for {img_path}')

        if new_size is not None:
            original_size = img.size
            img = img.resize((new_size, new_size))

        draw = ImageDraw.Draw(img)
        
        for pred in self.previsoes:
            box = pred.localization
            is_multiple_defects = pred.is_multiple_defects()
            
            if is_multiple_defects:
                color = "blue"  # Use a different color for multiple defects
            else:
                defect_name = pred.get_cls_names()
                if defect_name == 'Amassado':
                    color = "red"
                elif defect_name == 'Risco':
                    color = "green"
                else:
                    color = "yellow"  # Default color for unknown defects

            if len(box) != 4:
                print(f"Invalid box format: {box} in image {img_path}")
                continue

            x_min = box[0] 
            y_min = box[1]
            x_max = box[2] 
            y_max = box[3]

            if new_size is not None:
                # normalize original bbox (0-1) and convert it to the new size
                # assumes new size is a squared image
                x_min = int((x_min / original_size[0]) * new_size)
                y_min = int((y_min / original_size[1]) * new_size)
                x_max = int((x_max / original_size[0]) * new_size)
                y_max = int((y_max / original_size[1]) * new_size)
            print([x_min, y_min, x_max, y_max])
            draw.rectangle(
                [x_min, y_min, x_max, y_max], 
                outline=color, 
                width=width
                )
        return img

    def get_image_summary(self):
        qtd_amassado = 0
        qtd_risco = 0
        for pred in self.previsoes:
            defect_name = pred.get_cls_names()
            if defect_name == 'Amassado':
                qtd_amassado += 1
            elif defect_name == 'Risco':
                qtd_risco += 1

        summary = {
            'image_name': self.image_name,
            'tamanho_Imagem': self.tamanho_imagem,
            'proporcao_defeitos': self.area_total_defeitos,
            'quantidade_defeitos': self.quantidade_defeitos,
            'qtd_amassado': qtd_amassado,
            'qtd_risco': qtd_risco,
            'múltiplos_defeitos': np.sum([pred.is_multiple_defects() for pred in self.previsoes]),
        }
        return summary
    
class PredictionResult:
    def __init__(self, json_data):
        self.classificacao = json_data.get('classificação', [])
        self.classificacao_names = json_data.get('classificação_names', [])
        self.localization = json_data.get('localização', [])
        self.defect_area = json_data.get('area_defeito', 0)
        self.area_defect_percent = json_data.get('area_defeito_percent', 0)
        self.crop_size = json_data.get('crop_size', 0)
        self.crop_confidence = json_data.get('crop_confidence', 0)

    def is_multiple_defects(self):
        sum_cls = 0
        
        for cls in self.classificacao:
            sum_cls += int(cls)

        return sum_cls > 1
    
    def get_cls_names(self):
        if self.is_multiple_defects():
            list_cls_names = []
            for idx in self.classificacao_names:
                list_cls_names.append(idx)
            list_cls_names = sorted(list(set(list_cls_names)))
            name = ' '.join(list_cls_names)
            return name
        else:
            list_cls_names = []
            for idx in self.classificacao_names:
                list_cls_names.append(idx)
            return list_cls_names[0] if list_cls_names else 'Unknown'

        
        


def get_all_predictions(pipeline_log_file):
    logs = []
    interactions = []
    with open(pipeline_log_file, 'r') as f:
        for line in tqdm(f):
            if not line.strip():
                continue
            # Parse timestamp and log level
            match = re.match(r'(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d+) - (\w+) - (.+)', line)
            if match:
                timestamp_str, log_level, message = match.groups()
                timestamp = datetime.strptime(timestamp_str, '%Y-%m-%d %H:%M:%S,%f')
                
                # Parse processed directory data
                if 'Output for directory' in message:
                    try:
                        dir_match = re.search(r"Output for directory ([^:]+):", message)
                        data_match = re.search(r"Output for directory [^:]+: ({.+})", message)
                        
                        if dir_match and data_match:
                            dir_name = dir_match.group(1)
                            data_str = data_match.group(1)
                            id_interaction = dir_name.strip().split('/')[-1]
                            try:
                                data = eval(data_str)
                                interactions.append(id_interaction)
                                logs.append(data)
                            except Exception as e:
                                print(f"Error processing prediction data: {e}")
                    except:
                        pass
                
    return interactions, logs


class PipelineLog:

    def __init__(self, log_file_path, processed_csvs_dir=INTERACTION_PROCESSED_DATA_DIR):
        self.log_file_path = log_file_path
        self.pc = ProcessedCsvs(dir_path=processed_csvs_dir)
        self.pc.load_processed_csvs()
        self.pc.combine_csvs()
        self.logs = {
            'timestamps': [],
            'log_levels': [],
            'messages': [],
            'processed_dirs': [],
            'deleted_dirs': [],
            'defect_stats': defaultdict(list),
            'quality_classifications': defaultdict(int)
        }
        self.classification_names_count = {}
        self.load()
        self._interaction_mapping()
    
    def load(self):
        with open(self.log_file_path, 'r') as f:
            for line in tqdm(f):
                if not line.strip():
                    continue
                # Parse timestamp and log level
                match = re.match(r'(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d+) - (\w+) - (.+)', line)
                if match:
                    timestamp_str, log_level, message = match.groups()
                    timestamp = datetime.strptime(timestamp_str, '%Y-%m-%d %H:%M:%S,%f')
                    
                    self.logs['timestamps'].append(timestamp)
                    self.logs['log_levels'].append(log_level)
                    self.logs['messages'].append(message)
                    
                    # Parse processed directory data
                    if 'Output for directory' in message:
                        try:
                            dir_match = re.search(r"Output for directory ([^:]+):", message)
                            data_match = re.search(r"Output for directory [^:]+: ({.+})", message)
                            
                            if dir_match and data_match:
                                dir_name = dir_match.group(1)
                                data_str = data_match.group(1)
                                id_interaction = dir_name.strip().split('/')[-1]
                                
                                try:
                                    data = eval(data_str)
                                    self.logs['processed_dirs'].append({
                                        'directory': dir_name,
                                        'timestamp': timestamp,
                                        'data': data
                                    })
                                    
                                    # Extract defect statistics
                                    self.logs['defect_stats']['id_interactions'].append(id_interaction)
                        
                                    if 'sum_area_total_defeitos' in data:
                                        self.logs['defect_stats']['area_defeitos'].append(data['sum_area_total_defeitos'])
                                    
                                    if 'sum_quantidade_defeitos' in data:
                                        self.logs['defect_stats']['quantidade_defeitos'].append(data['sum_quantidade_defeitos'])
                                    
                                    if 'QTD_Amassados' in data:
                                        self.logs['defect_stats']['amassados'].append(data['QTD_Amassados'])
                                    
                                    if 'QTD_Riscos' in data:
                                        self.logs['defect_stats']['riscos'].append(data['QTD_Riscos'])
                                    
                                    if 'selo_classificação_qualidade' in data:
                                        quality = data['selo_classificação_qualidade']
                                        self.logs['quality_classifications'][quality] += 1
                                        self.logs['defect_stats']['selo_classificação_qualidade'].append(quality)
                                    
                                    #print(data)
                                    for details_img in data['details_per_image']:
                                        for pred in details_img['previsões']:
                                            for cls_name in pred['classificação_names']:
                                                cur = self.classification_names_count.get(cls_name, 0)
                                                self.classification_names_count[cls_name] = cur + 1
                                except Exception as e:
                                    print(f"Error processing prediction data: {e}")
                        except:
                            pass
                    
                    # Parse deleted directories
                    if 'Deleted directory' in message:
                        deleted_match = re.search(r'Deleted directory: (.+)', message)
                        if deleted_match:
                            deleted_path = deleted_match.group(1)
                            self.logs['deleted_dirs'].append({
                                'directory': deleted_path,
                                'timestamp': timestamp
                            })

    def _interaction_mapping(self):
        self.interaction2product_type = {}
        self.interaction2brand = {}
        for id_interaction in self.logs['defect_stats']['id_interactions']:
            metadata = self.pc.get_interaction_metadata(id_interaction)
            self.interaction2product_type[id_interaction] = metadata.get('TIPO_PRODUTO', None)
            self.interaction2brand[id_interaction] = metadata.get('MARCA', None)
    
    def collect_product_type_stats(self):
        summary = {
            'product_type': [],
            'brand': [],
            'qtd_amassos': [],
            'qtd_riscos': [],
            'area_defeitos': [],
            'selo_classificação_qualidade': [],
            'interaction_id': []
        }
        
        for idx, id_interaction in enumerate(self.logs['defect_stats']['id_interactions']):
            product_type = self.interaction2product_type.get(id_interaction, None)
            brand = self.interaction2brand.get(id_interaction, None)
            if product_type and brand:
                try:
                    qtd_amassos = self.logs['defect_stats']['amassados'][idx]
                    qtd_riscos = self.logs['defect_stats']['riscos'][idx]
                    area_defeitos = self.logs['defect_stats']['area_defeitos'][idx]
                    selo_classificação_qualidade = self.logs['defect_stats']['selo_classificação_qualidade'][idx]
                    summary['product_type'].append(product_type)
                    summary['brand'].append(brand)
                    summary['qtd_amassos'].append(qtd_amassos)
                    summary['qtd_riscos'].append(qtd_riscos)
                    summary['area_defeitos'].append(area_defeitos)
                    summary['selo_classificação_qualidade'].append(selo_classificação_qualidade)
                    summary['interaction_id'].append(id_interaction)
                except Exception as e:
                    print(f"Error collecting stats for interaction {id_interaction}: {e}")
                
        return pd.DataFrame.from_dict(summary)

    def get_defect_stats(self):
        return self.logs['defect_stats']
    
    def get_quality_classifications(self):
        return self.logs['quality_classifications']

    def get_classification_names_count(self):
        return self.classification_names_count

    def get_all_ts(self):
        return self.logs['timestamps']

    def has_data(self):
        return bool(self.logs['timestamps'])

    def get_total_defects(self, defect_name):
        return sum(self.logs['defect_stats'][defect_name]) if self.logs['defect_stats'][defect_name] else 0
    
    def count_defects_by_product_type(self):
        pass

        
class ProcessedCsvs:
    def __init__(self, dir_path):
        self.dir_path = dir_path
        self.processed_csvs = []
        self.df = None
    
    def load_processed_csvs(self):
        """
        Load the list of processed CSV files from the directory.
        """
        if os.path.exists(self.dir_path):
            for file in os.listdir(self.dir_path):
                if file.endswith(".csv"):
                    df = pd.read_csv(os.path.join(self.dir_path, file))
                    self.processed_csvs.append(df)
    
    def combine_csvs(self):
        """
        Combine all processed CSV files into a single DataFrame.
        """
        if len(self.processed_csvs) > 0:
            self.df = pd.concat(self.processed_csvs, ignore_index=True, axis=0)
            self.df.drop_duplicates(inplace=True)
            self.df['ID_INTERACAO'] = self.df['ID_INTERACAO'].astype(str)

    def get_interaction_metadata(self, id_interaction):
        """
        Get the metadata for a specific interaction ID from the combined DataFrame.
        """
        cols = [
            'SKU', 'DEPARTAMENTO', 'TIPO_PRODUTO', 'MARCA', 'COR', 'VOLTAGEM', 'ALTURA', 
            'LARGURA', 'PROFUNDIDADE', 'POTENCIA', 'PESO', 'des', 'valor_original', 
            'selo_classificacao', 'ID_INTERACAO'
        ]
        metadata = {col: None for col in cols}
        if self.df is not None:
            df_sel = self.df[self.df['ID_INTERACAO'] == id_interaction]
            if not df_sel.empty:
                data = df_sel.iloc[0].to_dict()
                for col in cols:
                    metadata[col] = data.get(col, None)
        return metadata


if __name__ == "__main__":
    pc = ProcessedCsvs(dir_path=INTERACTION_PROCESSED_DATA_DIR)
    pc.load_processed_csvs()
    pc.combine_csvs()

    interactions, logs = get_all_predictions(pipeline_log_file=PIPELINE_LOG_FILE)
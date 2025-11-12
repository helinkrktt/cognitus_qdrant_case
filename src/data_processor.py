# src/data_processor.py

from datasets import load_dataset
import pandas as pd
from typing import Generator, Any
from constants import PARQUET_FILE_PATH, BATCH_SIZE
import pyarrow.parquet as pq

def prepare_data(dataset_name: str = "dair-ai/emotion") -> str:
    """
    HuggingFace'den veri setini yükler, Pandas DataFrame'e çevirir ve Parquet dosyasına kaydeder.
    """
    # 1. Veri setini yükle (Örn: Duygu analizi verisi) [cite: 29]
    try:
        dataset = load_dataset(dataset_name)
    except Exception as e:
        print(f"Veri yüklenirken hata oluştu: {e}")
        return ""
    
    # Genellikle 'train' (eğitim) setini kullanmak yeterlidir.
    df = dataset['train'].to_pandas()
    
    # 2. İstenirse ön işleme yap [cite: 43] (Şimdilik basit tutalım)
    # Örn: df['text'] = df['text'].str.lower()
    
    # 3. Parquet dosyasına kaydet [cite: 42]
    # 'data' klasörünün var olduğundan emin olmalısın
    import os
    os.makedirs(os.path.dirname(PARQUET_FILE_PATH), exist_ok=True)
    df.to_parquet(PARQUET_FILE_PATH)
    
    return PARQUET_FILE_PATH

def parquet_data_generator(parquet_path: str, batch_size: int) -> Generator[pd.DataFrame, Any, None]:
    """
    Parquet dosyasını yığınlar (batch) halinde okuyan bir jeneratör.
    Bu, RAM sorunlarını önlemek için önemlidir. [cite: 53, 54]
    """
    try:
        # pyarrow.parquet kütüphanesi ile dosyayı aç [cite: 54]
        parquet_file = pq.ParquetFile(parquet_path)
        
        # iter_batches ile yığınları oku [cite: 54]
        for batch in parquet_file.iter_batches(batch_size=batch_size):
            # Yığını Pandas DataFrame'e dönüştür [cite: 54]
            yield batch.to_pandas()
            
    except FileNotFoundError:
        print(f"Hata: Parquet dosyası bulunamadı: {parquet_path}")
    except Exception as e:
        print(f"Parquet jeneratöründe hata: {e}")
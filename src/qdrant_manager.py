# src/qdrant_manager.py

import os
from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer
import pandas as pd
from typing import List, Optional, Generator, Any
from loguru import logger

# constants.py'nin projenin kök dizininde olduğunu varsayarak import et
from constants import COLLECTION_NAME, EMBEDDING_MODEL_NAME, VECTOR_DIMENSION

class QdrantManager:
    """Qdrant veritabanı ile etkileşimden sorumlu sınıf."""
    def __init__(self):
        # Ortam değişkenlerinden host ve port al
        host = os.getenv("QDRANT_HOST")
        port = os.getenv("QDRANT_PORT")
        
        if not host or not port:
            logger.error("QDRANT_HOST veya QDRANT_PORT ortam değişkenleri (.env) bulunamadı.")
            raise EnvironmentError("Qdrant bağlantı bilgileri eksik.")
        
        # 1. Qdrant İstemcisini Oluştur
        self.client = QdrantClient(
            host=host, 
            port=int(port) 
        )
        # 2. Vektör Çıkarımı için Modeli Yükle
        self.model = SentenceTransformer(EMBEDDING_MODEL_NAME)
        logger.info(f"Qdrant Yöneticisi hazır. Model: {EMBEDDING_MODEL_NAME} ({VECTOR_DIMENSION} boyutunda).")

    def create_collection(self):
        """Koleksiyonu oluşturur ve gerekli vektör konfigürasyonunu ayarlar."""
        try:
            self.client.recreate_collection(
                collection_name=COLLECTION_NAME,
                vectors_config={
                    EMBEDDING_MODEL_NAME: models.VectorParams(
                        size=VECTOR_DIMENSION, 
                        distance=models.Distance.COSINE
                    )
                }
                # [cite_start]Quantization (kuantizasyon) konusunu düşün, ama implemente etme[cite: 50].
            )
            logger.info(f"'{COLLECTION_NAME}' koleksiyonu başarıyla oluşturuldu/yenilendi.")
        except Exception as e:
            logger.error(f"Koleksiyon oluşturulurken hata: Qdrant servisi çalışıyor mu? Hata: {e}")
            raise

    def upload_vectors(self, data_generator: Generator[pd.DataFrame, Any, None], batch_size: int):
        """
        [cite_start]Veri jeneratöründen okunan parçaları vektörleştirir ve toplu olarak Qdrant'a yükler (upsert)[cite: 98].
        """
        current_id = 0
        for batch_df in data_generator:
            
            sentences = batch_df['text'].tolist()
            
            # 1. Metinleri vektörlere dönüştür
            vectors_list = self.model.encode(
                sentences=sentences, 
                batch_size=batch_size,
                normalize_embeddings=True 
            ).tolist()

            # [cite_start]2. Vektörleri Qdrant'ın istediği formatta hazırla [cite: 71-80]
            vectors_data = {
                EMBEDDING_MODEL_NAME: vectors_list # Vektörler model adıyla etiketlenmeli
            }

            # [cite_start]3. ID'leri Aralık (Range) olarak belirle [cite: 60]
            ids = list(range(current_id, current_id + len(batch_df)))
            
            # [cite_start]4. Payload (Metadata) Hazırlığı (etiketleri ekle) [cite: 63]
            payloads = batch_df[['label']].to_dict('records') 
            
            # [cite_start]5. Upsert İşlemi [cite: 57]
            self.client.upsert(
                collection_name=COLLECTION_NAME,
                points=models.Batch(
                    ids=ids,
                    vectors=vectors_data,
                    payloads=payloads
                )
            # .wait(timeout=5) kısmını SİLİN veya YORUM SATIRI yapın
            ) # Artık doğrudan sonuç dönecektir.

            current_id += len(batch_df)
            logger.info(f"Toplam {current_id} nokta yüklendi.")

    def search_vectors(self, query_text: str, filter_label: Optional[str] = None, limit: int = 5, score_threshold: float = 0.5):
        """[cite_start]Sorguya en yakın noktaları arar ve filtreleme uygular[cite: 88]."""
        
        # 1. Sorguyu vektöre dönüştür
        query_vector_list = self.model.encode(query_text).tolist()
        
        # [cite_start]2. Sorgu vektörünü NamedVector olarak hazırla [cite: 89]
        named_query_vector = models.NamedVector(
            name=EMBEDDING_MODEL_NAME, 
            vector=query_vector_list
        )

        # 3. Filtreleme (Query Filter) ayarı
        query_filter = None
        if filter_label:
            query_filter = models.Filter(
                must=[
                    models.FieldCondition(
                        key="label",
                        match=models.MatchValue(value=filter_label)
                    )
                ]
            )

        # 4. Arama (Search) işlemi
        results = self.client.search(
            collection_name=COLLECTION_NAME,
            query_vector=named_query_vector,
            query_filter=query_filter, 
            limit=limit,                 
            score_threshold=score_threshold
        )
        return results

    def recommend_vectors(self, positive_query: str, negative_query: str, limit: int = 3):
        """[cite_start]Pozitif ve negatif örneklere göre öneri yapar[cite: 92]."""
        
        # 1. Pozitif ve Negatif Vektörleri Hazırla
        positive_vector = self.model.encode(positive_query).tolist()
        negative_vector = self.model.encode(negative_query).tolist()
        
        # 2. Öneri işlemi
        results = self.client.recommend(
            collection_name=COLLECTION_NAME,
            positive=[positive_vector],
            negative=[negative_vector],
            using=EMBEDDING_MODEL_NAME,
            limit=limit
        )
        return results
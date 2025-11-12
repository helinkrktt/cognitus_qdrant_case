# constants.py

COLLECTION_NAME: str = "sentiment_analysis_collection"
EMBEDDING_MODEL_NAME: str = "all-MiniLM-L6-v2" # Vektörleri çıkarmak için kullanılacak model
VECTOR_DIMENSION: int = 384 # all-MiniLM-L6-v2 modelinin çıktı vektör boyutu
BATCH_SIZE: int = 128 # Parquet okuma ve Qdrant'a yükleme için kullanılacak yığın boyutu
PARQUET_FILE_PATH: str = "data/sentiment_data.parquet"
QDRANT_HOST_ENV: str = "QDRANT_HOST"
QDRANT_PORT_ENV: str = "QDRANT_PORT"
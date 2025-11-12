# Qdrant Vektör Veritabanı Vaka Çalışması Raporu

**Proje Amacı:** Vektör Veritabanı (Qdrant) kullanarak optimize edilmiş anlamsal arama altyapısı kurma ve yönetme.

## 1. Proje Özeti ve Çözülen Problem

Bu çalışma, Büyük Dil Modelleri (LLM'ler) ve anlamsal arama uygulamalarının temelini oluşturan Qdrant Vektör Veritabanı ile **duygu analizi veri setinin (16.000 metin)** entegrasyonunu amaçlamıştır.

**Çözülen Kritik Problem:** Büyük veri kümelerinin RAM'i çökertmeden (ram to crash) optimize bir şekilde vektörleştirilip veritabanına yüklenmesi.

## 2. Kullanılan Teknolojiler ve Modeller

| Alan | Kullanılan Araç | Açıklama ve Kullanım Amacı |
| :--- | :--- | :--- |
| **Vektör Veritabanı** | Qdrant (Docker Container) | Vektörlerin hızlı depolanması, indekslenmesi ve benzerlik araması. |
| **Embedding Modeli** | `all-MiniLM-L6-v2` | Metinleri 384 boyutlu vektörlere dönüştürmek. |
| **Veri Kaynağı** | HuggingFace (`dair-ai/emotion`) | Duygu analizi verisi sağlama. |
| **Veri Formatı** | Parquet | Diskte verimli okuma ve yazma için. |

## 3. Optimizasyon

Projede başarıyla uygulanan ve kritik öneme sahip olan optimizasyon teknikleri:

* **Optimize Yükleme:** **Jeneratör Kullanımı** ile veriyi tek seferde değil, **yığınlar (batch)** halinde okuyarak RAM'i korundu.
* **Qdrant Yükleme Metodu:** Toplu yükleme için **`client.upsert`** fonksiyonunu kullanıldı.
* **Meta Veri Yönetimi:** Her vektörle birlikte duygu etiketini **Payload** (meta veri) olarak eklendi.
* **Konfigürasyon:** Koleksiyonu, modele özel **384 boyutlu** ve **Kosinüs Mesafeli** olarak yapılandırıldı.

## 4. Test Sonuçları (Sorgu Kanıtı)

Yükleme tamamlandıktan sonra, Qdrant'ın anlamsal arama yeteneği iki ana sorgu tipi ile test edilmiştir:

1.  **Arama (`Search`):**
    * **Sorgu Metni:** `"This is the most amazing experience I have ever had, simply perfect."`
    * **Amaç:** Anlamsal olarak en yakın noktaları bulmak ve sonuçları 'joy' etiketi ile **filtrelemek**.
2.  **Öneri (`Recommend`):**
    * **Pozitif Örnek:** `"I am so happy with the outcome"`
    * **Negatif Örnek:** `"I am sad and disappointed"`
    * **Amaç:** Vektör alanında iki nokta arasındaki mesafeyi kullanarak yeni, alakalı noktaları tavsiye etme yeteneğini kanıtlamak.

## 5. Projeyi Çalıştırma Talimatları

Bu projeyi çalıştırmak için aşağıdaki adımlar izlenmelidir (WSL terminalinde):

1.  **Qdrant Servisini Başlatma:**
    ```bash
    docker run -d --name qdrant_case -p 6333:6333 -p 6334:6334 qdrant/qdrant
    ```
2.  **Sanal Ortamı Etkinleştirme:**
    ```bash
    source venv/bin/activate
    ```
3.  **Ana Kodu Çalıştırma:**
    ```bash
    python3 src/main.py
    ```
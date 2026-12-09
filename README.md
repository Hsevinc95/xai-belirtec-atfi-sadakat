# Bir Dil Modelinde Belirteç Atfı ve Sadakat

Ödevde [SST-2 üzerinde ince ayarlı DistilBERT](https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english) kullanılır. Model sürümü `MODEL_REVISION` dosyasında sabitlenmiştir. Ağırlıklar ilk çalıştırmada Hugging Face üzerinden alınır.

## Yeniden üretim

Python 3.12 ile, deponun kökünde:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python prepare_real.py real_sample.local.jsonl
.venv\Scripts\python experiment.py --real-data real_sample.local.jsonl --out yeniden
```

Yalnız 72 özgün örnek için son komuttan `--real-data real_sample.local.jsonl` seçeneğini kaldırın. Otomatik ağırlık indirme başarısız olursa `python download_model.py model` ile sabit sürümü indirip ağırlık bütünlüğünü doğrulayın. Ardından deney komutuna `--model-dir model` ekleyin. Linux/macOS ortamlarında Python yolu `.venv/bin/python` olur.

## Yapı

- `PROTOCOL.md` ve `data/controlled.jsonl` çıkarım öncesi sabitlenen kuralları ve 72 cümlenin cevap anahtarını içerir. Cümleler 36 çift oluşturur. İngilizce cümleler bu deney için yazılmıştır.
- `experiment.py` atıfları, iki tip ERASER müdahalesini ve 72 ayrı dikkat başlığı sıfırlamasını çalıştırır.
- `prepare_real.py` SST-2 doğrulama kümesinden 24 dengeli kaydı sabit tohumla seçer. Özgün doğrulama metinleri depoya eklenmez. Sonuçlar SST-2 indeksleriyle izlenebilir.
- `results/summary.json` ortalama, örnek standart sapması ve geçerli gözlem sayısını verir. Diğer CSV'ler vaka, sözcük veya başlık düzeyindeki ölçümleri içerir. Rastgele yöntem için 12 tekrar önce vaka içinde ortalanır. Negatif kapsamlılık veya yeterlilik kaybı gerçek işaretleriyle korunur.

## Kaynaklar

- Socher vd. (2013). [Stanford Sentiment Treebank](https://aclanthology.org/D13-1170/).
- Abnar ve Zuidema (2020). [Quantifying Attention Flow in Transformers](https://aclanthology.org/2020.acl-main.385/).
- Sundararajan, Taly ve Yan (2017). [Axiomatic Attribution for Deep Networks](https://proceedings.mlr.press/v70/sundararajan17a.html).
- DeYoung vd. (2020). [ERASER](https://aclanthology.org/2020.acl-main.408/).
- Jain ve Wallace (2019). [Attention is not Explanation](https://aclanthology.org/N19-1357/).

# Model Karşılaştırma ve Model Kartı

**Bulut Bilişim ve Yapay Zekâ dersi, Konu 15** | Hazırlayan: Akif Emre Gök

## Problem
Kırmızı şarabın 11 kimyasal ölçümüne bakarak kalitesinin "iyi" (uzman puanı 6 ve üzeri) olup
olmadığı tahmin ediliyor. Aynı veri üzerinde 4 model 5-katlı çapraz doğrulama ile karşılaştırılıyor,
en iyisi GridSearchCV ile ayarlanıp `joblib` ile kaydediliyor ve model kartı yazılıyor.

## Veri kaynağı
[UCI Wine Quality](https://archive.ics.uci.edu/dataset/186/wine+quality), kırmızı şarap dosyası
(erişim: 25.12.2026). Lisans: CC BY 4.0. Kişisel veri içermez; `data/` klasöründe hazır gelir.

> Cortez, P., Cerdeira, A., Almeida, F., Matos, T., & Reis, J. (2009). Wine Quality [Dataset].
> UCI Machine Learning Repository. https://doi.org/10.24432/C56S3T

## Çalıştırma
Python 3.14 ile denendi. İnternet, API anahtarı veya ücretli hizmet gerekmez; yaklaşık 10 saniye sürer.

```
pip install -r requirements.txt
python model_karsilastirma.py   # ana proje
python deneyler.py              # isteğe bağlı yan deneyler, yaklaşık 20 saniye
```

Kaydedilen modeli kullanmak için:

```python
import joblib, pandas as pd
model = joblib.load("outputs/en_iyi_model.joblib")
veri = pd.read_csv("data/winequality-red.csv", sep=";").drop(columns="quality")
print(model.predict(veri.head()))   # 1 = iyi, 0 = düşük
```

## Akış şeması
![Akış şeması](docs/akis_semasi.png)

## Sonuçlar
5-katlı çapraz doğrulama, eğitim verisi (ortalama ± standart sapma):

| Model | Accuracy | Precision | Recall | F1 (makro) | ROC-AUC |
|---|---|---|---|---|---|
| SVM (RBF) | 0.746 ± 0.037 | 0.746 ± 0.037 | 0.746 ± 0.037 | 0.746 ± 0.037 | 0.825 ± 0.039 |
| Lojistik Regresyon | 0.745 ± 0.039 | 0.745 ± 0.039 | 0.745 ± 0.039 | 0.745 ± 0.039 | 0.816 ± 0.028 |
| Random Forest | 0.742 ± 0.046 | 0.742 ± 0.046 | 0.742 ± 0.046 | 0.742 ± 0.046 | 0.825 ± 0.037 |
| KNN | 0.711 ± 0.052 | 0.711 ± 0.052 | 0.708 ± 0.052 | 0.709 ± 0.052 | 0.772 ± 0.051 |
| Taban (en sık sınıf) | 0.529 ± 0.001 | 0.264 ± 0.001 | 0.500 ± 0.000 | 0.346 ± 0.001 | 0.500 ± 0.000 |

![Karşılaştırma grafiği](outputs/model_karsilastirma.png)

En yüksek ortalamayı **SVM (RBF)** aldı. GridSearchCV sonrası (`C=1, gamma=0.1`) daha önce
görülmemiş test verisinde makro F1 **0.757**, ROC-AUC **0.823** oldu. İlk üç modelin farkı
(en fazla 0.004) standart sapmadan (yaklaşık 0.04) çok küçük olduğu için bu tablo tek başına kesin bir
kazanan göstermez.

### Yan deneyler
Her satırda ana koddaki tek bir ayar değiştirildi (5-katlı çapraz doğrulama, makro F1):

| Deney | Lojistik Regresyon | KNN | SVM (RBF) | Random Forest | Birinci |
|---|---|---|---|---|---|
| Projedeki hâl (tohum 42) | 0.745 | 0.709 | 0.746 | 0.742 | SVM (RBF) |
| Ölçekleme yok | 0.740 | 0.641 | 0.594 | 0.736 | Lojistik Regresyon |
| Tekrarlar silinmedi | 0.745 | 0.726 | 0.763 | 0.792 | Random Forest |
| Tohum 0 | 0.732 | 0.689 | 0.735 | 0.738 | Random Forest |
| Tohum 1 | 0.737 | 0.710 | 0.741 | 0.742 | Random Forest |
| Tohum 7 | 0.733 | 0.695 | 0.741 | 0.760 | Random Forest |
| Tohum 123 | 0.732 | 0.702 | 0.728 | 0.744 | Random Forest |

- **Ölçekleme** olmadan SVM ve KNN belirgin biçimde kötüleşiyor.
- **Tekrarlar silinmezse** Random Forest'ın skoru veri sızıntısı yüzünden yükseliyor.
- **Tohum:** Beş tohumun dördünde Random Forest birinci. Beş tohumun ortalaması Random Forest için 0.745,
  SVM için 0.738. Fark küçük, ama SVM'in birinciliği kullanılan tohuma (42) bağlı.

| Çıktı | İçerik |
|---|---|
| [MODEL_CARD.md](outputs/MODEL_CARD.md) | Model kartı |
| [karsilastirma_tablosu.csv](outputs/karsilastirma_tablosu.csv) | Tüm modellerin tüm metrikleri |
| [sonuclar.json](outputs/sonuclar.json) | En iyi ayar ve test sonuçları |
| [deney_sonuclari.csv](outputs/deney_sonuclari.csv) | Yan deneylerin sonuçları |
| `en_iyi_model.joblib` | Eğitilmiş model |
| `model_karsilastirma.png`, `karmasiklik_matrisi.png` | Grafikler |

## Sınırlılıklar
1. Veri yalnızca Portekiz "Vinho Verde" kırmızı şaraplarını kapsar; başka şaraplara genellenemeyebilir.
2. Kalite puanı insan tadımına dayanır, yani etiket özneldir. Şarapların çoğu 5 veya 6 puanda,
   tam sınırın iki yanında toplanır.
3. Tekrarlar silinince 1359 satır kalır. Veri küçük olduğu için birinci model rastgelelik tohumuna
   göre değişiyor: denenen beş tohumun dördünde SVM değil Random Forest birinci oldu.
4. Yalnızca seçilen model ayarlandı; diğerleri de ayarlansaydı sıralama değişebilirdi.

## Diğer dosyalar
[NOTLAR.md](NOTLAR.md): geliştirme notları | [rapor/](rapor/): PDF rapor

## Kaynaklar (erişim: 25.12.2026)
- scikit-learn: [cross-validation](https://scikit-learn.org/stable/modules/cross_validation.html),
  [GridSearchCV](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GridSearchCV.html),
  [Pipeline ve veri sızıntısı](https://scikit-learn.org/stable/common_pitfalls.html)

Bu projede kod ve metinler hazırlanırken yapay zekâ aracından (Claude Code) yararlanıldı.

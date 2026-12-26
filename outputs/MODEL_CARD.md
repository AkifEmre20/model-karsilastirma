# Model Kartı: Kırmızı Şarap Kalite Sınıflandırıcısı

## Modelin amacı
Kırmızı şarabın 11 kimyasal ölçümünden kalitesinin "iyi" (uzman puanı >= 6) olup
olmadığını tahmin eder. Ders projesi olarak, model karşılaştırmayı göstermek için hazırlanmıştır.

- **Model:** SVM (RBF) (StandardScaler + sınıflandırıcı), dosya: `en_iyi_model.joblib`
- **Hiperparametreler (GridSearchCV):** C=1, gamma=0.1

## Kullanılan veri
UCI Wine Quality, kırmızı şarap (CC BY 4.0, https://doi.org/10.24432/C56S3T). Kişisel veri içermez.
1599 satırdan 240 tekrar silindi, 1359 satır kaldı ("iyi" oranı: 0.529).
Verinin %20'si test için ayrıldı.

## Metrikler
5-katlı çapraz doğrulama (eğitim verisi, varsayılan ayarlar; ortalama ± standart sapma):

| Model | Accuracy | Precision | Recall | F1 (makro) | ROC-AUC |
|---|---|---|---|---|---|
| SVM (RBF) | 0.746 ± 0.037 | 0.746 ± 0.037 | 0.746 ± 0.037 | 0.746 ± 0.037 | 0.825 ± 0.039 |
| Lojistik Regresyon | 0.745 ± 0.039 | 0.745 ± 0.039 | 0.745 ± 0.039 | 0.745 ± 0.039 | 0.816 ± 0.028 |
| Random Forest | 0.742 ± 0.046 | 0.742 ± 0.046 | 0.742 ± 0.046 | 0.742 ± 0.046 | 0.825 ± 0.037 |
| KNN | 0.711 ± 0.052 | 0.711 ± 0.052 | 0.708 ± 0.052 | 0.709 ± 0.052 | 0.772 ± 0.051 |
| Taban (en sık sınıf) | 0.529 ± 0.001 | 0.264 ± 0.001 | 0.500 ± 0.000 | 0.346 ± 0.001 | 0.500 ± 0.000 |

Ayarlanmış modelin test verisindeki sonucu: accuracy 0.757, precision 0.757,
recall 0.758, makro F1 0.757, ROC-AUC 0.823.

## Bilinen sınırlılıklar
- Veri yalnızca Portekiz "Vinho Verde" kırmızı şaraplarını içerir; başka şaraplara genellenemeyebilir.
- Kalite puanı insan tadımına dayanır, yani etiketin kendisi özneldir.
- Kalite 5 ile 6 arasındaki sınır keskin değildir; hataların bir kısmı buradan beklenir.
- Veri küçüktür; modeller arası küçük farklar kesin üstünlük anlamına gelmez. Rastgelelik
  tohumu değişince birinci sıradaki model de değişebilir (bkz. `deney_sonuclari.csv`).

## Hangi durumda KULLANILMAMALI
- Gıda güvenliği, sağlık veya içilebilirlik kararı vermek için.
- Şarabı fiyatlandırmak, reddetmek ya da üreticiyi değerlendirmek için tek başına.
- Beyaz şarap, başka bölge/üzüm veya farklı birimle ölçülmüş veriler için.
- Eğitim verisindeki değer aralıklarının dışında kalan ölçümler için.

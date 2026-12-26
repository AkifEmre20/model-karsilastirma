"""Konu 15 - Model Karşılaştırma ve Model Kartı

Kırmızı şarabın kimyasal ölçümlerinden "iyi" (kalite >= 6) olup olmadığını
tahmin eden 4 modeli 5-katlı çapraz doğrulama ile karşılaştırır, en iyisini
GridSearchCV ile ayarlar, test eder, kaydeder ve model kartını yazar.

Çalıştırma:  python model_karsilastirma.py
"""

import json
import warnings
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # Pencere açmadan doğrudan PNG dosyasına çiz
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import UndefinedMetricWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# Taban model hiç "düşük" tahmini yapmadığı için precision 0 sayılır; bu beklenen bir uyarıdır
warnings.filterwarnings("ignore", category=UndefinedMetricWarning)

# ---------------------------------------------------------------- AYARLAR
KLASOR = Path(__file__).resolve().parent
VERI_YOLU = KLASOR / "data" / "winequality-red.csv"
CIKTI = KLASOR / "outputs"

KALITE_ESIGI = 6        # kalite >= 6 ise "iyi" (1), değilse "düşük" (0)
KAT_SAYISI = 5          # çapraz doğrulamadaki kat sayısı
TEST_ORANI = 0.20       # en sona saklanan test verisinin oranı
TOHUM = 42              # aynı sonucu tekrar alabilmek için rastgelelik tohumu
TEKRARLARI_SIL = True   # birebir aynı satırları sil (veri sızıntısını önler)

METRIKLER = ["accuracy", "precision_macro", "recall_macro", "f1_macro", "roc_auc"]
SECIM_METRIGI = "f1_macro"
TABAN = "Taban (en sık sınıf)"

# GridSearchCV'nin deneyeceği değerler. "model__C": Pipeline'daki "model" adımının C'si
IZGARALAR = {
    "Lojistik Regresyon": {"model__C": [0.01, 0.1, 1, 10]},
    "KNN": {"model__n_neighbors": [3, 5, 9, 15, 25],
            "model__weights": ["uniform", "distance"]},
    "SVM (RBF)": {"model__C": [0.1, 1, 10], "model__gamma": ["scale", 0.01, 0.1]},
    "Random Forest": {"model__max_depth": [None, 6, 12],
                      "model__min_samples_leaf": [1, 3, 5]},
}


def veriyi_yukle(tekrarlari_sil=TEKRARLARI_SIL):
    """CSV'yi okur, tekrarları siler; X (özellikler), y (etiket) ve özet döndürür."""
    veri = pd.read_csv(VERI_YOLU, sep=";")
    ham_satir = len(veri)
    if tekrarlari_sil:
        veri = veri.drop_duplicates()
    X = veri.drop(columns="quality")
    y = (veri["quality"] >= KALITE_ESIGI).astype(int)
    ozet = {
        "ham_satir": ham_satir,
        "kullanilan_satir": len(veri),
        "silinen_tekrar": ham_satir - len(veri),
        "ozellik_sayisi": X.shape[1],
        "iyi_orani": round(float(y.mean()), 3),
    }
    return X, y, ozet


def modelleri_olustur(tohum=TOHUM):
    """Karşılaştırılacak modelleri, ölçekleme adımıyla birlikte hazırlar."""
    modeller = {
        TABAN: DummyClassifier(strategy="most_frequent"),
        "Lojistik Regresyon": LogisticRegression(max_iter=1000),
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "SVM (RBF)": SVC(kernel="rbf"),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=tohum),
    }
    # Ölçekleyici Pipeline içinde olduğu için her katta yalnızca eğitim
    # parçasından öğrenir; doğrulama parçasının bilgisi eğitime sızmaz.
    return {
        ad: Pipeline([("olcek", StandardScaler()), ("model", model)])
        for ad, model in modeller.items()
    }


def modelleri_karsilastir(modeller, X, y, cv):
    """Her modeli aynı katlarda değerlendirir; ortalama ve standart sapma tablosu verir."""
    satirlar = []
    for ad, model in modeller.items():
        skorlar = cross_validate(model, X, y, cv=cv, scoring=METRIKLER)
        satir = {"model": ad}
        for metrik in METRIKLER:
            satir[f"{metrik}_ort"] = skorlar[f"test_{metrik}"].mean()
            satir[f"{metrik}_std"] = skorlar[f"test_{metrik}"].std()
        satirlar.append(satir)
        print(f"  {ad:<22} {SECIM_METRIGI} = {satir[SECIM_METRIGI + '_ort']:.3f}"
              f" (std {satir[SECIM_METRIGI + '_std']:.3f})")
    tablo = pd.DataFrame(satirlar)
    return tablo.sort_values(f"{SECIM_METRIGI}_ort", ascending=False, ignore_index=True)


def en_iyiyi_ayarla(ad, model, X, y, cv):
    """Seçilen modelin hiperparametrelerini GridSearchCV ile arar (bonus)."""
    arama = GridSearchCV(model, IZGARALAR[ad], scoring=SECIM_METRIGI, cv=cv)
    arama.fit(X, y)  # en iyi ayarı bulur ve tüm eğitim verisiyle yeniden eğitir
    return arama


def test_et(model, X_test, y_test):
    """Eğitimde hiç kullanılmamış test verisinde metrikleri hesaplar."""
    tahmin = model.predict(X_test)
    # SVM'de olasılık yerine karar skoru vardır; ROC-AUC için ikisi de uygundur
    if hasattr(model, "predict_proba"):
        skor = model.predict_proba(X_test)[:, 1]
    else:
        skor = model.decision_function(X_test)
    sonuc = {
        "accuracy": accuracy_score(y_test, tahmin),
        "precision_macro": precision_score(y_test, tahmin, average="macro", zero_division=0),
        "recall_macro": recall_score(y_test, tahmin, average="macro"),
        "f1_macro": f1_score(y_test, tahmin, average="macro"),
        "roc_auc": roc_auc_score(y_test, skor),
    }
    return {ad: round(float(deger), 3) for ad, deger in sonuc.items()}, tahmin


def grafikleri_ciz(tablo, y_test, tahmin):
    """Karşılaştırma grafiğini ve karmaşıklık matrisini PNG olarak kaydeder."""
    sirali = tablo.iloc[::-1]  # en iyi model en üstte görünsün
    ort, std = sirali[f"{SECIM_METRIGI}_ort"], sirali[f"{SECIM_METRIGI}_std"]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.barh(sirali["model"], ort, xerr=std, height=0.55, color="#257de0",
            error_kw={"ecolor": "#666666", "capsize": 3})
    for i, (o, s) in enumerate(zip(ort, std)):
        ax.text(o + s + 0.015, i, f"{o:.3f}", va="center", color="#191919")
    ax.set_xlim(0, 1)
    ax.set_xlabel("Makro F1 (çubuk: ortalama, çizgi: ± 1 standart sapma)")
    ax.set_title(f"{KAT_SAYISI}-katlı çapraz doğrulama sonuçları")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(CIKTI / "model_karsilastirma.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.6, 4))
    ConfusionMatrixDisplay.from_predictions(
        y_test, tahmin, display_labels=["düşük", "iyi"], cmap="Blues", ax=ax, colorbar=False)
    ax.set(xlabel="Tahmin", ylabel="Gerçek", title="Test verisi karmaşıklık matrisi")
    fig.tight_layout()
    fig.savefig(CIKTI / "karmasiklik_matrisi.png", dpi=150)
    plt.close(fig)


def tablo_md(tablo):
    """Karşılaştırma tablosunu Markdown metnine çevirir."""
    satirlar = ["| Model | Accuracy | Precision | Recall | F1 (makro) | ROC-AUC |",
                "|---|---|---|---|---|---|"]
    for _, s in tablo.iterrows():
        hucreler = [f"{s[m + '_ort']:.3f} ± {s[m + '_std']:.3f}" for m in METRIKLER]
        satirlar.append(f"| {s['model']} | " + " | ".join(hucreler) + " |")
    return "\n".join(satirlar)


def model_karti_yaz(ad, arama, ozet, tablo, test):
    """Model kartını, sayıları doğrudan sonuçlardan alarak yazar."""
    ayarlar = ", ".join(f"{k.replace('model__', '')}={v}" for k, v in arama.best_params_.items())
    metin = f"""# Model Kartı: Kırmızı Şarap Kalite Sınıflandırıcısı

## Modelin amacı
Kırmızı şarabın {ozet['ozellik_sayisi']} kimyasal ölçümünden kalitesinin "iyi" (uzman puanı >= {KALITE_ESIGI}) olup
olmadığını tahmin eder. Ders projesi olarak, model karşılaştırmayı göstermek için hazırlanmıştır.

- **Model:** {ad} (StandardScaler + sınıflandırıcı), dosya: `en_iyi_model.joblib`
- **Hiperparametreler (GridSearchCV):** {ayarlar}

## Kullanılan veri
UCI Wine Quality, kırmızı şarap (CC BY 4.0, https://doi.org/10.24432/C56S3T). Kişisel veri içermez.
{ozet['ham_satir']} satırdan {ozet['silinen_tekrar']} tekrar silindi, {ozet['kullanilan_satir']} satır kaldı ("iyi" oranı: {ozet['iyi_orani']}).
Verinin %{TEST_ORANI * 100:.0f}'si test için ayrıldı.

## Metrikler
{KAT_SAYISI}-katlı çapraz doğrulama (eğitim verisi, varsayılan ayarlar; ortalama ± standart sapma):

{tablo_md(tablo)}

Ayarlanmış modelin test verisindeki sonucu: accuracy {test['accuracy']}, precision {test['precision_macro']},
recall {test['recall_macro']}, makro F1 {test['f1_macro']}, ROC-AUC {test['roc_auc']}.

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
"""
    (CIKTI / "MODEL_CARD.md").write_text(metin, encoding="utf-8")


def main():
    CIKTI.mkdir(exist_ok=True)

    print("1) Veri yükleniyor")
    X, y, ozet = veriyi_yukle()
    print(f"  {ozet}")
    X_egitim, X_test, y_egitim, y_test = train_test_split(
        X, y, test_size=TEST_ORANI, stratify=y, random_state=TOHUM)

    print(f"2) Modeller {KAT_SAYISI}-katlı çapraz doğrulama ile karşılaştırılıyor")
    cv = StratifiedKFold(n_splits=KAT_SAYISI, shuffle=True, random_state=TOHUM)
    modeller = modelleri_olustur()
    tablo = modelleri_karsilastir(modeller, X_egitim, y_egitim, cv)
    tablo.round(4).to_csv(CIKTI / "karsilastirma_tablosu.csv", index=False, encoding="utf-8-sig")

    # Taban model yalnızca kıyas içindir, aday olarak seçilmez
    en_iyi_ad = tablo.loc[tablo["model"] != TABAN, "model"].iloc[0]
    print(f"3) En iyi model: {en_iyi_ad} -> GridSearchCV ile ayarlanıyor")
    arama = en_iyiyi_ayarla(en_iyi_ad, modeller[en_iyi_ad], X_egitim, y_egitim, cv)
    print(f"  En iyi ayar: {arama.best_params_}, {SECIM_METRIGI} = {arama.best_score_:.3f}")

    print("4) Test verisinde ölçülüyor")
    test, tahmin = test_et(arama.best_estimator_, X_test, y_test)
    print(f"  {test}")

    print("5) Çıktılar kaydediliyor")
    joblib.dump(arama.best_estimator_, CIKTI / "en_iyi_model.joblib")
    onceki = float(tablo.loc[tablo["model"] == en_iyi_ad, f"{SECIM_METRIGI}_ort"].iloc[0])
    sonuc = {
        "veri": ozet,
        "en_iyi_model": en_iyi_ad,
        "ayar_oncesi_cv_f1_macro": round(onceki, 4),
        "ayar_sonrasi_cv_f1_macro": round(float(arama.best_score_), 4),
        "en_iyi_parametreler": arama.best_params_,
        "test_metrikleri": test,
    }
    (CIKTI / "sonuclar.json").write_text(
        json.dumps(sonuc, ensure_ascii=False, indent=2), encoding="utf-8")
    grafikleri_ciz(tablo, y_test, tahmin)
    model_karti_yaz(en_iyi_ad, arama, ozet, tablo, test)
    print(f"  Tamamlandı -> {CIKTI.name}/ klasörü")


if __name__ == "__main__":
    main()

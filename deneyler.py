"""Yan deneyler: rapordaki yorumların dayandığı sayıları üretir.

Üç soruya bakar: Ölçekleme gerekli mi? Tekrarlı satırlar skoru şişiriyor mu?
Rastgelelik tohumu değişince birinci model değişiyor mu?

Çalıştırma:  python deneyler.py   ->   outputs/deney_sonuclari.csv
"""

import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from model_karsilastirma import (
    CIKTI,
    KAT_SAYISI,
    SECIM_METRIGI,
    TABAN,
    TEST_ORANI,
    TOHUM,
    modelleri_karsilastir,
    modelleri_olustur,
    veriyi_yukle,
)


def deney_yap(ad, tohum=TOHUM, olcekle=True, tekrarlari_sil=True):
    """Ana koddaki karşılaştırmayı tek bir ayarı değiştirerek tekrarlar."""
    print(ad)
    X, y, _ = veriyi_yukle(tekrarlari_sil)
    # Test parçası ana kodda olduğu gibi ayrılır ama burada kullanılmaz
    X_egitim, _, y_egitim, _ = train_test_split(
        X, y, test_size=TEST_ORANI, stratify=y, random_state=tohum)

    modeller = modelleri_olustur(tohum)
    del modeller[TABAN]
    if not olcekle:
        for model in modeller.values():
            model.set_params(olcek="passthrough")  # ölçekleme adımını atla

    cv = StratifiedKFold(n_splits=KAT_SAYISI, shuffle=True, random_state=tohum)
    tablo = modelleri_karsilastir(modeller, X_egitim, y_egitim, cv)
    f1 = tablo.set_index("model")[f"{SECIM_METRIGI}_ort"]
    return {"deney": ad, **{model: f1[model] for model in modeller}, "birinci": f1.idxmax()}


def main():
    CIKTI.mkdir(exist_ok=True)
    sonuclar = [
        deney_yap(f"Projedeki hâl (tohum {TOHUM})"),
        deney_yap("Ölçekleme yok", olcekle=False),
        deney_yap("Tekrarlar silinmedi", tekrarlari_sil=False),
    ]
    for tohum in [0, 1, 7, 123]:
        sonuclar.append(deney_yap(f"Tohum {tohum}", tohum=tohum))

    tablo = pd.DataFrame(sonuclar)
    tablo.round(6).to_csv(CIKTI / "deney_sonuclari.csv", index=False, encoding="utf-8-sig")
    print(f"Tamamlandı -> {CIKTI.name}/deney_sonuclari.csv")


if __name__ == "__main__":
    main()

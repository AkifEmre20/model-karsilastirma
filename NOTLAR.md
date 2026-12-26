# Notlar: Ne denedim, ne yanlış gitti, nasıl düzelttim

Geliştirmede yapay zekâ aracı (Claude Code) kullandım; aşağıdaki sayılar kodun gerçek çalıştırmalarından.

1. **Tekrarlı satırlar.** İlk denemede Random Forest 0.80 makro F1 ile açık ara öndeydi. Veride 240
   birebir aynı satır olduğunu gördüm. Aynı satır hem eğitime hem doğrulamaya düşünce model cevabı
   önceden görmüş oluyordu. Tekrarları silince skor 0.75'e indi ve modeller neredeyse eşitlendi. Daha
   düşük ama daha dürüst olan bu sonucu kullandım (`TEKRARLARI_SIL`).
2. **Ölçekleme.** Ölçekleme olmadan SVM 0.594, KNN 0.641 aldı; çünkü uzaklığı "total sulfur dioxide"
   gibi büyük sayılı sütunlar belirliyordu. StandardScaler ile 0.746 ve 0.709'a çıktılar. Ölçekleyiciyi
   Pipeline içine koydum, böylece doğrulama verisinin ortalaması eğitime sızmıyor.
3. **Yavaşlık.** Kod 25 saniye sürüyordu, 1 dakikalık canlı gösterim için uzundu. Önce Random Forest'a
   `n_jobs=4` verdim ama süre 24 saniyede kaldı. Ağaç sayısını 200'den 100'e indirince 10 saniyeye düştü.
4. **Kazanan değişti.** Ağaç sayısını düşürünce birinci Random Forest'tan (0.747) SVM'e (0.746) geçti;
   Random Forest 0.742 oldu. Fark standart sapmanın (0.04) çok altında. Buradan "en iyi model" sözünün bu
   veride kesin olmadığını öğrendim ve bunu model kartına yazdım.
5. **Precision uyarısı.** Taban model hiç "düşük" tahmini yapmadığı için scikit-learn sıfıra bölme
   uyarısı veriyordu. Beklenen bir durum olduğu için yalnızca bu uyarıyı gizledim.
6. **GridSearchCV.** Ayarlama SVM'i neredeyse hiç iyileştirmedi, çünkü varsayılan ayar zaten iyiydi.
   Bunu gizlemedim, sonuçlarda olduğu gibi bıraktım.
7. **Yan deneyler.** Rapordaki sayıların kanıtı dosyada dursun diye `deneyler.py` dosyasını ekledim. Beş farklı
   tohum deneyince beklemediğim bir şey çıktı: dördünde SVM değil Random Forest birinci oldu. Kazananı
   değiştirmek için tohumu sonradan seçmek doğru olmazdı; tohumu 42'de bıraktım ve bu durumu sınırlılık
   olarak yazdım. Daha sağlam bir seçim için çapraz doğrulama birkaç tohumla tekrarlanabilir.

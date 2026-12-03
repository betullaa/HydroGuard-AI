# HYDROGUARD — PROJE SUNUMU KONUŞMA METNİ
**Tahmini Süre:** 10 – 12 Dakika  
**Sunum Akışı:** Slayt / Web Arayüzü Canlı Gösterimi ile Uyumlu Doğal Konuşma Metni

---

## 1. Giriş ve Projenin Amacı (Yaklaşık 1,5 Dakika)

"Sayın Hocam, merhaba. Bugün Makine Öğrenmesi dersi dönem projem olan **HydroGuard — Naive Bayes Tabanlı Hidrolik Pompa Sızıntı Tahmin Sistemi** çalışmamı sunacağım.

Endüstriyel hidrolik sistemlerde pompanın iç parçalarındaki aşınma sonucunda, yüksek basınç hattındaki yağın bir kısmı pompa gövdesi içinden düşük basınç tarafına geri kaçar. Buna **iç pompa sızıntısı** diyoruz. Dış sızıntıların aksine dışarıya yağ damlamadığı için bu arızayı gözle görmek mümkün değildir; ancak sızıntı büyüdükçe basınç ve debi düşer, motorun güç tüketimi değişir ve sistem beklenmedik bir anda durabilir.

Bu projedeki amacımız, arızanın gelecekte ne zaman gerçekleşeceğini tahmin etmek değil; 60 saniyelik bir çalışma döngüsü boyunca sensörlerden alınan ölçümleri kullanarak, o döngüde **sızıntı olup olmadığını (`0: Sızıntı Yok`, `1: Sızıntı Var`) Gaussian Naive Bayes algoritmasıyla sınıflandırmak** ve sonuçları etkileşimli bir Streamlit web arayüzünde incelemektir."

---

## 2. Veri Seti ve Seçilen Altı Sensör (Yaklaşık 1,5 Dakika)

"Çalışmamızda UCI Machine Learning Repository'de yayımlanan ve Almanya'daki ZeMA araştırma merkezi tarafından gerçek bir hidrolik test düzeneğinden toplanan **Condition Monitoring of Hydraulic Systems** veri setini kullandık.

Veri setimizde her biri **60 saniye** süren **2.205 adet çalışma döngüsü** bulunuyor. Ham veri dosyalarında hiçbir eksik veya geçersiz değer yok. `profile.txt` dosyasının üçüncü sütununda pompanın iç sızıntı durumu üç seviyede etiketlenmiş:
- `0`: Sızıntı yok (**1.221 kayıt**),
- `1`: Zayıf sızıntı (**492 kayıt**),
- `2`: Ciddi sızıntı (**492 kayıt**).

Biz sızıntının varlığını tespit etmeye odaklandığımız için `1` ve `2` sınıflarını birleştirerek problemi **ikili sınıflandırmaya** dönüştürdük: **1.221 adet Sızıntı Yok (`0`)** ve **984 adet Sızıntı Var (`1`)**.

Model girdisi olarak sistemin fiziksel davranışını temsil eden **altı sensör** seçtik:
1. **`PS1` (bar):** 100 Hz ile ölçülen ana pompa çıkış basıncı,
2. **`PS2` (bar):** 100 Hz ile ölçülen ikinci nokta basıncı,
3. **`FS1` (L/dk):** 10 Hz ile ölçülen hacimsel akış debisi,
4. **`EPS1` (W):** 100 Hz ile ölçülen pompa motor gücü,
5. **`TS1` (°C):** 1 Hz ile ölçülen hidrolik yağ sıcaklığı,
6. **`VS1` (mm/sn):** 1 Hz ile ölçülen mekanik titreşim hızı.

Bu sensörlerin örnekleme frekansları farklı olduğu için, `veri_hazirla.py` betiğimizde her sensörün 60 saniyelik döngü ortalamasını hesapladık. Böylece her çalışma döngüsünü fiziksel anlamı net olan 6 sayısal öznitelikle temsil ettik."

---

## 3. Veri Sızıntısını Önleme ve Gruplu Küme Ayrımı (Yaklaşık 2 Dakika)

"Veriyi incelediğimizde çok kritik bir yapı fark ettik: Deney düzeneğinde aynı soğutucu, valf ve akümülatör çalışma koşulları art arda onlarca döngü boyunca sabit tutulmuş. Eğer 2.205 kaydı standart rastgele `train_test_split` ile ayırsaydık, test kümesindeki bir döngünün hemen yanındaki neredeyse birebir kopyası eğitim kümesinde kalacaktı. Bu durum **veri sızıntısına (data leakage)** ve gerçekçi olmayan yüksek başarı oranlarına yol açacaktı.

Bunu önlemek için soğutucu, valf ve akümülatör ayarlarının birleşiminden **48 adet çalışma koşulu grubu (`grup_kimligi`)** tanımladık. Hedef etiketi yani pompa sızıntısını grup tanımına kesinlikle dahil etmedik. Ardından iki aşamalı **`StratifiedGroupKFold`** kullanarak aynı çalışma koşulu grubundaki döngülerin farklı kümelere dağılmasını tamamen engelledik.

Bunun sonucunda verimiz üç ayrık kümeye bölündü:
- **Eğitim Kümesi:** 29 grupta **1.148 kayıt** (`%52,06`),
- **Doğrulama Kümesi:** 9 grupta **518 kayıt** (`%23,49`),
- **Test Kümesi:** 10 grupta **539 kayıt** (`%24,44`).

Deneydeki üç büyük çalışma koşulu grubu yaklaşık 300'er döngü içerdiği ve gruplar bölünmediği için oranlar tam `%60 / %20 / %20` yerine `%52 / %23,5 / %24,5` olarak oluştu; ancak üç küme arasında **döngü ve grup kesişimi sıfır** olarak garanti altına alındı."

---

## 4. Gaussian Naive Bayes ve Model Eğitimi (Yaklaşık 2 Dakika)

"Sınıflandırma algoritması olarak yalnızca **Gaussian Naive Bayes (`GaussianNB`)** kullandık. Algoritma Bayes teoremine dayanır ve sınıf bilindiğinde altı sensör özniteliğinin birbirinden koşullu bağımsız olduğunu, her sınıf içinde de Normal yani Gaussian dağılım gösterdiğini varsayar.

`model_egit.py` betiğimizde modeli yalnızca **1.148 eğitim kaydıyla** eğittik. `fit()` aşamasında model her iki sınıf için önsel olasılıkları (`%48,43` ve `%51,57`) ve altı sensörün sınıf bazlı ortalama (`theta_`) ile varyans (`var_`) değerlerini öğrendi. Örneğin eğitim verisinde sızıntı olduğunda ortalama `PS1` basıncı `158,68 bar`'dan `162,11 bar`'a, motor gücü `2450 W`'tan `2530 W`'a çıkarken; hacimsel debi `6,58 L/dk`'dan `5,72 L/dk`'ya düşmektedir. Eğitilen modeli `joblib` ile kaydettik ve web uygulamasında yeniden eğitim yapmadan doğrudan bu kayıtlı modeli yükledik."

---

## 5. Karar Eşiği Analizi ve Nihai Test Sonuçları (Yaklaşık 2 Dakika)

"Test kümesine hiç dokunmadan önce, **518 kayıtlık doğrulama kümesi** üzerinde karar eşiği analizi yaptık. Varsayılan `0,50` eşiğinde model hiç yanlış alarm vermiyordu (`Precision = %100`), ancak 186 gerçek sızıntının yalnızca 37'sini yakalayabiliyordu (`Recall = %19,89`). Buna karşılık eşiği `0,01`'e indirdiğimizde F1-Skoru `%54,55` ile en yüksek değerine çıksa da 332 sağlam döngünün 302'sinde yanlış alarm oluşuyordu. Bu nedenle yanlış alarmları makul sınırda tutarken Recall değerini `%44,09`'a ve F1-Skorunu `%49,55`'e çıkaran **`0,30` karar eşiğini** test sonuçlarını görmeden birincil eşik olarak seçtik.

Ardından kilitlediğimiz **`0,30` eşiğiyle 539 kayıtlık bağımsız test kümesinde** nihai değerlendirmemizi yaptık:
- **Doğruluk (Accuracy):** `%74,95`
- **Kesinlik (Precision):** `%85,86`
- **Duyarlılık (Recall):** `%41,26`
- **F1-Skoru:** `%55,74`

Karmaşıklık matrisine baktığımızda, modelimiz 333 sızıntısız döngünün **319'unu doğru tanımış (`TN = 319`)** ve yalnızca **14 yanlış alarm (`FP = 14`)** üretmiştir. Buna karşılık 206 gerçek sızıntının **85'ini yakalamış (`TP = 85`)**, **121'ini ise kaçırmıştır (`FN = 121`)**."

---

## 6. Streamlit Web Uygulaması (Aktif Bölümler: A, B, C ve D) (Yaklaşık 2 Dakika)

"Geliştirdiğimiz **HydroGuard** Streamlit web arayüzü (`app.py`), sunum anlaşılırlığını ön planda tutacak şekilde sırasıyla dört aktif etkileşimli sekmeden (`A, B, C ve D`) oluşuyor:
- **Bölüm A'da** altı sensör değerini girerek canlı sızıntı tahmini ve sınıf olasılıklarını alıyoruz. Kenar çubuğundaki ortak karar eşiği kaydırıcısı hem Bölüm A'daki sınıf kararını hem de Bölüm C'yi kontrol ediyor.
- **Bölüm B'de** az önce paylaştığım 539 kayıtlık sabit nihai test sonuçlarını ve Confusion Matrix'i gösteriyoruz. Kaydırıcı değiştirilse bile Bölüm B'deki nihai test sonuçları sabit kalıyor; böylece test kümesi üzerinde eşik denemesi yapılmasını engelliyoruz.
- **Bölüm C'de** 518 doğrulama kaydı üzerinde karar eşiği kaydırıcısını hareket ettirerek Accuracy, Precision, Recall, F1 eğrilerinin ve Confusion Matrix'in nasıl değiştiğini etkileşimli olarak inceliyoruz.
- **Bölüm D'de (Örnek Kayıt Analizi)** ise 539 test kaydından istediğimiz bir döngüyü — örneğin `466 (TN)`, `476 (TP)`, `469 (FP)` veya `527 (FN)` numaralı döngüleri — seçerek gerçek etiket ile modelin sabit `0,30` eşiğindeki tahminini ve sınıf skorlarını karşılaştırıyoruz."

---

## 7. Geçmiş Deneysel Analizler: Öznitelik Mühendisliği ve Eğitim Verisi Miktarı (`deneyler/` Klasörü) (Yaklaşık 2 Dakika)

"Temel modelimizi ve nihai test sonuçlarımızı kilitledikten sonra, bağımsız 539 test kaydına hiç dokunmadan yalnızca **1.148 eğitim** ve **518 doğrulama kaydı** üzerinde iki deneysel araştırma daha gerçekleştirdik. Canlı web arayüzünü sade tutmak için bu deneyleri arayüz sekmelerinden ayırıp `deneyler/` klasöründeki Python betikleri ve akademik rapor kayıtları olarak koruduk:

- **Deneysel Öznitelik Mühendisliği Analizi (`deneyler/oznitelik_secimi.py`, `oznitelik_cikarimi.py`, `deneysel_karsilastirma.py`):**
  - İlk olarak eğitim kümesinde **ANOVA F-Skoru (`SelectKBest`)** hesapladık. Burada çok çarpıcı bir bulgu elde ettik: Ortalama titreşim özniteliği olan `VS1_ortalama`'nın F-Skoru `0,11` ile neredeyse sıfırken, ham sensör dosyalarından `ddof=1` ile yeni çıkardığımız döngü içi titreşim standart sapması **`VS1_std`'nin F-Skoru `185,67`** ile en ayırt edici 3. öznitelik oldu.
  - Ancak 6 ortalama ve 6 standart sapmadan oluşan **12 özniteliğin tamamını** `GaussianNB` modeline verdiğimizde doğrulama F1-Skoru `%49,55`'ten `%33,18`'e düştü. Çünkü `PS1_std` ile `EPS1_std` (`r = 0,9990`) ve `PS1` ile `PS2` (`r = 0,9948`) arasındaki yüksek sınıf içi korelasyonlar Naive Bayes'in bağımsızlık varsayımını zorlayarak olasılıkları uçlara itti.
  - Buna karşılık yedekli **`PS2_ortalama` ve `PS2_std` özniteliklerini eleyip 10 öznitelik (`5 Ortalama + 5 Standart Sapma`)** kullandığımızda, doğrulama kümesinde yanlış alarmlar tamamen sıfırlandı (`FP = 0`, `Precision = %100,00`), Doğruluk `%67,76`'dan **`%77,41`'e** ve F1-Skoru **`%54,12`'ye** yükseldi.

- **Eğitim Verisi Miktarı Analizi (`deneyler/egitim_miktari_analizi.py`):**
  - Mevcut 1.148 eğitim kaydındaki 29 çalışma koşulu grubunu hiç bölmeden, `%40`, `%60`, `%80` ve `%100` oranlarında iç içe büyüyen alt kümelerle 10'ar tekrarlı toplam **31 deney** yaptık.
  - Eğitim verisi `%40`'tan `%80` ve `%100`'e büyüdükçe ortalama yakalanan sızıntı sayısı `54,6`'dan `82`'ye (`Recall: %29,35 → %44,09`) yükseldi ve en yüksek ortalama F1-Skoru **`%100` tam eğitim kümesinde (`%49,55`)** elde edildi.
  - Ayrıca `%40` oranındaki tek bir tekrarda (`Tohum 4209`) `S20` ve `S3-V100` grupları dışarıda kaldığı için Sınıf `0` debi standart sapmasının `0,43`'ten `0,057 L/dk`'ya çökmesiyle şans eseri `%89,29` F1 oluştuğunu, ancak aynı alt kümeye `%60` ve `%80`'de diğer gruplar eklendiğinde F1'in `%33,18`'e döndüğünü tespit ettik. Bu bulgu, gruplu veride küçük alt kümelerin şans eseri yüksek doğrulama skoru üretebileceğini ve tüm çalışma koşullarını içeren `%100` eğitim kümesinin neden gerekli olduğunu kanıtladı."

---

## 8. Kapanış ve Sınırlamalar (Yaklaşık 1 Dakika)

"Özetle; HydroGuard projemizde veri sızıntısını önleyen 48 koşul grubu ayrımıyla `GaussianNB` modelimizi eğittik, doğrulama kümesinde `0,30` karar eşiğini belirledik, bağımsız test kümesinde `%74,95` Doğruluk ve `%85,86` Kesinlik elde ettik; öznitelik mühendisliği ve eğitim verisi miktarı deneylerimizle modelin davranışını doğruladık ve temel tahmin/değerlendirme sistemimizi dört sekmeli (`A, B, C ve D`) sade Streamlit arayüzümüzde sunduk.

Dinlediğiniz için teşekkür ederim. Şimdi sorularınızı yanıtlamaktan ve web arayüzü üzerinde canlı gösterim yapmaktan memnuniyet duyarım."

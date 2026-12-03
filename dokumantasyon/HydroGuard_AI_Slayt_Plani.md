# HYDROGUARD — SUNUM SLAYT PLANI (16 SLAYT)

Bu belge, yaklaşık 10–12 dakikalık ders sunumu için hazırlanmış yapılandırılmış sunum planıdır. Her slayt için başlık, slaytta yer alacak kısa maddeler, kullanılacak proje grafiği/ekran görüntüsü ve sözlü anlatım notu belirtilmiştir.

---

## Slayt 1 — Kapak Slaydı
- **Başlık:** HydroGuard — Naive Bayes Tabanlı Hidrolik Pompa Sızıntı Tahmin Sistemi
- **Slayttaki Kısa Maddeler:**
  - Bilgisayar Mühendisliği Bölümü — Makine Öğrenmesi Dersi Dönem Projesi
  - Algoritma: Gaussian Naive Bayes (`GaussianNB`)
  - Veri Seti: UCI Condition Monitoring of Hydraulic Systems (`n = 2.205`)
  - Arayüz: Streamlit ve Plotly Tabanlı Etkileşimli Karar Destek Paneli (`A, B, C ve D` sekmeleri)
- **Görsel / Ekran Görüntüsü:** `app.py` üst başlık kartı (`HydroGuard` lacivert-turkuaz başlık alanı ve rozetler).
- **Sözlü Anlatım:** Projenin adını, kapsamını ve hidrolik sistemlerdeki sensör ölçümlerinden iç pompa sızıntısını sınıflandırma hedefini tanıtın.

---

## Slayt 2 — Problem Tanımı: Hidrolik Pompalarda İç Sızıntı
- **Başlık:** Problem Tanımı ve Motivasyon
- **Slayttaki Kısa Maddeler:**
  - **İç Sızıntı (Internal Leakage):** Aşınma nedeniyle yüksek basınç hattından düşük basınç tarafına pompa içi akışkan kaçağı
  - Dışarıya yağ sızmadığı için gözle tespit edilemez
  - Sonuçları: Basınç ve debi kaybı, aşırı ısınma, artan motor gücü tüketimi, plansız duruşlar
  - **Hedefimiz:** 60 saniyelik çalışma döngüsü sensör ortalamalarından sızıntı durumunu (`0: Yok`, `1: Var`) sınıflandırmak
- **Görsel / Ekran Görüntüsü:** Hidrolik devre blok şeması ve `README.md` Bölüm 5'teki 6 sensör tanıtım tablosu.
- **Sözlü Anlatım:** İç sızıntının neden erken fark edilmesinin zor olduğunu ve makine öğrenmesiyle çoklu sensör örüntülerinden nasıl tespit edilebileceğini açıklayın.

---

## Slayt 3 — UCI Veri Seti ve Hedef Değişken
- **Başlık:** UCI Condition Monitoring of Hydraulic Systems Veri Seti (#447)
- **Slayttaki Kısa Maddeler:**
  - Kaynak: ZeMA gGmbH (Helwig vd., 2015) — Resmî UCI Veri Deposu
  - Toplam **2.205 çalışma döngüsü**, her döngü **60 saniye**
  - Eksik (`NaN`) veya geçersiz ölçüm: **0**
  - Orijinal Sınıflar (`profile.txt` 3. sütun): `0: Yok (1.221)`, `1: Zayıf (492)`, `2: Ciddi (492)`
  - İkili Hedef (`sizinti`): **`0: Sızıntı Yok` (1.221 kayıt, %55,37)** vs **`1: Sızıntı Var` (984 kayıt, %44,63)**
- **Görsel / Ekran Görüntüsü:** `veri_incele.py` ve `README.md` Bölüm 4 veri kümesi sınıf dağılımı özeti.
- **Sözlü Anlatım:** Orijinal 3 seviyeli sızıntı etiketini neden `0` (sağlam) ve `1` (zayıf + ciddi sızıntı) olarak ikili sınıflandırmaya dönüştürdüğünüzü anlatın.

---

## Slayt 4 — Seçilen Altı Sensör ve Öznitelik Çıkarımı
- **Başlık:** Altı Sensör Özniteliği ve 60 Saniyelik Döngü Ortalamaları
- **Slayttaki Kısa Maddeler:**
  - `PS1_ortalama` (Basınç 1 — `bar`, 100 Hz, 6.000 örnek/döngü)
  - `PS2_ortalama` (Basınç 2 — `bar`, 100 Hz, 6.000 örnek/döngü)
  - `FS1_ortalama` (Hacimsel Akış — `L/dk`, 10 Hz, 600 örnek/döngü)
  - `EPS1_ortalama` (Motor Gücü — `W`, 100 Hz, 6.000 örnek/döngü)
  - `TS1_ortalama` (Sıcaklık — `°C`, 1 Hz, 60 örnek/döngü)
  - `VS1_ortalama` (Titreşim — `mm/sn`, 1 Hz, 60 örnek/döngü)
- **Görsel / Ekran Görüntüsü:** `README.md` Bölüm 5'teki 6 sensör tanıtım tablosu ve `veri_hazirla.py` çıktı özeti.
- **Sözlü Anlatım:** Farklı örnekleme frekanslarındaki (`100 Hz`, `10 Hz`, `1 Hz`) 18.720 ham ölçümü neden her döngü için 6 fiziksel ortalama özniteliğe indirgediğinizi açıklayın.

---

## Slayt 5 — Veri Sızıntısı (Data Leakage) Riski ve 48 Koşul Grubu
- **Başlık:** Veri Sızıntısını Önleme: 48 Çalışma Koşulu Grubu
- **Slayttaki Kısa Maddeler:**
  - Deneyde aynı soğutucu, valf ve akümülatör ayarları ardışık döngüler boyunca sabit tutulmuştur
  - Rastgele (`train_test_split`) ayrım yapılırsa birbirinin ikizi olan ardışık döngüler eğitim ve teste dağılır (**Veri Sızıntısı**)
  - Çözüm: `(sogutucu, valf, akumulator)` birleşiminden **48 çalışma koşulu grubu (`grup_kimligi`)**
  - Hedef etiket (`sizinti`) ve kararlılık bayrağı grup anahtarına **dahil edilmemiştir**
- **Görsel / Ekran Görüntüsü:** `veri_ayrimi_analiz.py` grup yapısı tablosu.
- **Sözlü Anlatım:** Aynı çalışma koşulunun hem eğitimde hem testte yer almasının neden başarıyı yapay olarak şişireceğini ve grup bazlı ayrımın neden akademik açıdan zorunlu olduğunu vurgulayın.

---

## Slayt 6 — Eğitim, Doğrulama ve Test Kümesi Ayrımı
- **Başlık:** İki Aşamalı `StratifiedGroupKFold` Veri Ayrımı
- **Slayttaki Kısa Maddeler:**
  - **Eğitim Kümesi:** `1.148 kayıt (%52,06)` — `29 grup` (`556 Yok / 592 Var`) → Model eğitimi ve eğitim istatistikleri
  - **Doğrulama Kümesi:** `518 kayıt (%23,49)` — `9 grup` (`332 Yok / 186 Var`) → Karar eşiği seçimi (Bölüm C)
  - **Test Kümesi:** `539 kayıt (%24,44)` — `10 grup` (`333 Yok / 206 Var`) → Nihai değerlendirme (Bölüm B ve D)
  - Kümeler arası döngü kesişimi: **0** • Çalışma koşulu grubu kesişimi: **0**
- **Görsel / Ekran Görüntüsü:** `README.md` Bölüm 8 küme ayrımı tablosu ve `model_egit.py` küme doğrulama çıktısı.
- **Sözlü Anlatım:** Üç büyük koşul grubunun (~300'er döngü) bölünmemesi kuralı nedeniyle oranların tam `%60/%20/%20` yerine `%52/%23,5/%24,5` çıktığını açıklayın.

---

## Slayt 7 — Gaussian Naive Bayes Algoritması ve Eğitim Parametreleri
- **Başlık:** Gaussian Naive Bayes (`GaussianNB`) Çalışma Mantığı
- **Slayttaki Kısa Maddeler:**
  - Bayes Teoremi: $P(y \mid X) \propto P(y) \prod_{i=1}^{6} P(x_i \mid y)$
  - Sürekli öznitelikler için sınıf içi Gaussian (Normal) yoğunluk varsayımı
  - `fit()` aşamasında yalnızca 1.148 eğitim kaydından öğrenilen parametreler:
    - Önsel olasılıklar: $P(0) = 0,4843$, $P(1) = 0,5157$
    - Her sınıf ve sensör için ortalama ($\mu_{i,y}$) ve standart sapma ($\sigma_{i,y}$)
  - Sızıntı durumunda `PS1`, `PS2` ve `EPS1` ortalamaları yükselirken `FS1` debisi düşmektedir
- **Görsel / Ekran Görüntüsü:** `model_egit.py` tarafından yazdırılan öğrenilen sınıf ortalama ve standart sapma tablosu.
- **Sözlü Anlatım:** Modelin eğitim sırasında neleri öğrendiğini ve `predict_proba()` fonksiyonunun 6 sensör değerinden nasıl olasılık skoru ürettiğini anlatın.

---

## Slayt 8 — Sensör Dağılımları ve Korelasyon Analizi (Eğitim Kümesi Bulguları)
- **Başlık:** Eğitim Kümesi Sensör Dağılımları ve Korelasyon Yapısı (`n = 1.148`)
- **Slayttaki Kısa Maddeler:**
  - Tek bir sensörün dağılımında `Sızıntı Yok` ve `Sızıntı Var` sınıfları kısmen örtüşmektedir
  - Sınıf bazlı medyan ve çeyrekler arası farklar birden fazla sensörün birlikte değerlendirilmesini gerektirir
  - **`PS1_ortalama` – `PS2_ortalama` Pearson korelasyonu: `r = 0,9948`**
  - Yüksek korelasyon `GaussianNB`'nin koşullu bağımsızlık varsayımını zorlar ve olasılıkları uçlara iter
- **Görsel / Ekran Görüntüsü:** Akademik Proje Raporu Bölüm 4/11'deki eğitim kümesi korelasyon tablosu ve `deneyler/oznitelik_secimi.py` korelasyon çıktısı (canlı arayüz sekmesi değil, rapor tablosu olarak sunulur).
- **Sözlü Anlatım:** Korelasyonun nedensellik olmadığını, ancak `PS1` ve `PS2` birlikte kullanıldığında Naive Bayes'in basınç bilgisini çift ağırlıklandırdığını açıklayın.

---

## Slayt 9 — Doğrulama Kümesinde Karar Eşiği Analizi (Bölüm C)
- **Başlık:** Karar Eşiği Analizi ve `0,30` Eşiğinin Seçimi (`n = 518`)
- **Slayttaki Kısa Maddeler:**
  - **Varsayılan `0,50` Eşiği:** `Precision = %100,00` (`FP = 0`), ancak `Recall = %19,89` (`37 / 186` sızıntı yakalandı)
  - **`0,40` Eşiği:** `Precision = %100,00` (`FP = 0`), `Recall = %29,03` (`54 / 186` sızıntı yakalandı)
  - **`0,30` Eşiği (Seçilen):** `Precision = %56,55`, **`Recall = %44,09` (`82 / 186`)**, **`F1-Score = %49,55`**
  - **`0,01` Eşiği:** `F1 = %54,55` olsa da 332 sağlam kaydın **302'sinde yanlış alarm (`FP = 302`)** üretir
- **Görsel / Ekran Görüntüsü:** Bölüm C — *"Karar Eşiği – Performans Ölçütleri İlişkisi"* ve *"Confusion Matrix Sayıları"* çizgi grafikleri.
- **Sözlü Anlatım:** Neden yüksek F1 değerine rağmen `0,01` eşiğinin endüstride kullanılamayacağını ve test sonuçlarını görmeden önce neden `0,30` eşiğini seçtiğinizi anlatın.

---

## Slayt 10 — Nihai Test Performansı ve Confusion Matrix (Bölüm B)
- **Başlık:** Bağımsız Test Kümesi Nihai Sonuçları (`n = 539`, Sabit Eşik = `0,30`)
- **Slayttaki Kısa Maddeler:**
  - Eğitimde ve doğrulamada hiç görülmemiş **10 çalışma koşulu grubu (539 kayıt)**
  - **Doğruluk (Accuracy):** **`%74,95`**
  - **Kesinlik (Precision):** **`%85,86`**
  - **Duyarlılık (Recall):** **`%41,26`**
  - **F1-Skoru (F1-Score):** **`%55,74`**
  - **Confusion Matrix:** `TN = 319`, `FP = 14`, `FN = 121`, `TP = 85`
- **Görsel / Ekran Görüntüsü:** Bölüm B — 4 Performans Kartı ve Nihai Test Confusion Matrix Isı Haritası.
- **Sözlü Anlatım:** Modelin 333 sağlam döngüde yalnızca 14 yanlış alarm verdiğini (`%85,86` kesinlik), ancak 206 gerçek sızıntının 85'ini yakalayıp 121'ini kaçırdığını dürüstçe vurgulayın.

---

## Slayt 11 — Web Uygulaması: Canlı Tahmin Paneli (Bölüm A)
- **Başlık:** Streamlit Web Arayüzü — Bölüm A: Makine Sızıntı Tahmini
- **Slayttaki Kısa Maddeler:**
  - Altı sensör için eğitim medyanlarıyla başlatılan sayısal giriş alanları
  - Eğitim min–maks aralığı dışındaki girdilerde değer kırpılmadan otomatik uyarı gösterimi
  - `P(Sızıntı Yok = 0)` ve `P(Sızıntı Var = 1)` sınıf skorları ve eşik çizgili yatay Plotly grafiği
  - Kenar çubuğundaki **Ortak Karar Eşiği** kaydırıcısıyla anlık sınıf kararı güncellemesi
- **Görsel / Ekran Görüntüsü:** Bölüm A — 6 sensör giriş alanı, tahmin sonuç kartı ve sınıf olasılıkları grafiği.
- **Sözlü Anlatım:** Kullanıcı eşik kaydırıcısını değiştirdiğinde ham olasılıkların sabit kaldığını, yalnızca sınıf kararının güncellendiğini gösterin.

---

## Slayt 12 — Web Uygulaması: Örnek Test Kaydı Analizi (Bölüm D)
- **Başlık:** Bölüm D: Gerçek Test Döngüleri Üzerinde Tahmin Karşılaştırması
- **Slayttaki Kısa Maddeler:**
  - Yalnızca 539 test kaydının seçilebildiği döngü inceleme paneli (**Sabit Eşik: `0,30`**)
  - Dört sınıflandırma durumuna ait gerçek sunum örnekleri:
    - **TN (`Döngü 466`):** Gerçek `0`, Tahmin `0` (`P(1) = %0,61`) — Doğru Negatif
    - **TP (`Döngü 476`):** Gerçek `1`, Tahmin `1` (`P(1) = %100,00`) — Doğru Pozitif
    - **FP (`Döngü 469`):** Gerçek `0`, Tahmin `1` (`P(1) = %100,00`) — Yanlış Alarm
    - **FN (`Döngü 527`):** Gerçek `1`, Tahmin `0` (`P(1) = %1,06`) — Kaçırılan Sızıntı
- **Görsel / Ekran Görüntüsü:** Bölüm D (`D. Örnek Kayıt Analizi`) — Gerçek Durum ve Modelin Tahmini karşılaştırma kartları (`Döngü 476` veya `Döngü 527`).
- **Sözlü Anlatım:** Bölüm D'deki örnekler üzerinden modelin hangi çalışma koşullarında sızıntıyı yakaladığını ve hangi koşullarda kaçırdığını somut olarak gösterin.

---

## Slayt 13 — Deneysel Öznitelik Mühendisliği Analizi (Aşama 8 — `deneyler/` Bulguları)
- **Başlık:** Feature Selection ve Feature Extraction Analizi (`n_doğrulama = 518`, Eşik = `0,30`)
- **Slayttaki Kısa Maddeler:**
  - **ANOVA F-Skoru (`SelectKBest`, `n_eğitim = 1.148`):** `VS1_ortalama` ($F = 0,11$, son sıra) sınıfları hiç ayıramazken, döngü içi standart sapma **`VS1_std` ($F = 185,67$, 3. sıra)** güçlü ayrım sağlar
  - **Ana Model (6 Ortalama):** `Accuracy = %67,76`, `Precision = %56,55`, `Recall = %44,09`, `F1 = %49,55` (`TP=82, FP=63`)
  - **Feature Selection (`VS1` Hariç 5 Ortalama):** Yanlış alarmlar `63`'ten **`29`'a** düşer (`Accuracy = %71,62`, `Precision = %70,10`, `F1 = %48,06`)
  - **12 Öznitelik (`6 Ort + 6 Std`):** Yüksek korelasyon (`PS1_std–EPS1_std r = 0,9990`) nedeniyle model aşırı tutucu olur (`TP = 37, F1 = %33,18`)
  - **`PS2` Hariç 10 Öznitelik (`5 Ort + 5 Std`):** Yanlış alarmlar sıfırlanır (**`FP = 0`, `Precision = %100,00`**), **`Accuracy = %77,41`**, **`F1 = %54,12` (`TP = 69`)**
- **Görsel / Ekran Görüntüsü:** Akademik Proje Raporu Bölüm 11.3'teki 12 deney karşılaştırma tablosu ve `deneyler/sonuclar/karsilastirma_tablosu.csv` çıktısı (canlı `app.py` sekmesi olarak değil, çevrimdışı deney raporu olarak sunulur).
- **Sözlü Anlatım:** `GaussianNB`'ye korelasyonlu 12 özniteliğin tamamını vermenin başarıyı düşürdüğünü, ancak `PS2` elenerek 10 öznitelik (`5 Ort + 5 Std`) kullanıldığında doğrulama kümesinde en yüksek F1 (`%54,12`) ve Doğruluk (`%77,41`) değerine ulaşıldığını açıklayın.

---

## Slayt 14 — Eğitim Verisi Miktarı Analizi (Aşama 9 — `deneyler/` Bulguları)
- **Başlık:** Eğitim Verisi Miktarı Analizi (`%40 ⊂ %60 ⊂ %80 ⊂ %100`, 31 Deney)
- **Slayttaki Kısa Maddeler:**
  - Mevcut 1.148 eğitim kaydındaki **29 çalışma koşulu grubu bölünmeden** 10 rastgele tohumla (`4201..4210`) iç içe alt kümeler oluşturuldu
  - **Ortalama Duyarlılık (`Recall` / `TP`) Artışı:** `%40` (`%29,35`, `TP=54,6`) → `%60` (`%30,81`, `TP=57,3`) → `%80` (`%44,19`, `TP=82,2`) → `%100` (`%44,09`, `TP=82,0`)
  - **En Yüksek Ortalama F1-Skoru:** **`%100` Tam Eğitim Kümesinde (`%49,55`)** (`%40: %42,86`, `%60: %35,49`, `%80: %41,80`)
  - **Metodolojik Bulgu:** `S3-V100-A130` (`243` kayıt: `221` sağlam, `22` sızıntılı) grubunun alt kümeye girmesi ve `%40 Tekrar 9`'da Sınıf `0` `FS1` standart sapmasının `0,0572 L/dk`'ya çökmesi, küçük alt kümelerdeki şans eseri yüksek skorların neden genelleme kanıtı olamayacağını gösterir
- **Görsel / Ekran Görüntüsü:** Akademik Proje Raporu Bölüm 12.1'deki eğitim oranları özet tablosu ve `deneyler/sonuclar/egitim_miktari_ozet.csv` çıktısı (canlı `app.py` sekmesi olarak değil, çevrimdışı deney raporu olarak sunulur).
- **Sözlü Anlatım:** `GaussianNB` modelinde örnek sayısından ziyade eğitim kümesindeki çalışma koşulu grubu çeşitliliğinin belirleyici olduğunu ve 29 grubun tamamının (`%100`) en dengeli modeli ürettiğini anlatın.

---

## Slayt 15 — Bilimsel Sınırlamalar ve Metodolojik Değerlendirme
- **Başlık:** Projenin Sınırlamaları ve Düşük Recall Değerinin Nedenleri
- **Slayttaki Kısa Maddeler:**
  - **Koşullu Bağımsızlık İhlali:** `PS1–PS2` (`r = 0,9948`) ve `PS1_std–EPS1_std` (`r = 0,9990`) sınıf içi yüksek korelasyonları olasılıkları uç değerlere (`0` veya `1`) iter
  - **Zaman Serisi Özeti:** 60 saniyelik döngü özeti, döngü içindeki zamansal faz geçişlerini gizler
  - **Görülmemiş Çalışma Koşulları ve Doğrulama Uyumu Riski:** Çoklu deneylerden doğrulama kümesinde seçim yapmak `validation overfitting` riski taşır; 539 kayıtlık Test kümesi tüm deneysel seçimlerden yalıtılmıştır
  - **Kalibrasyon Notu:** Sınıf skorları kalibre edilmiş fiziksel arıza olasılığı değildir
- **Görsel / Ekran Görüntüsü:** Akademik Proje Raporu Bölüm 11.1 genel vs sınıf içi korelasyon özeti ve Bölüm B nihai test sonuçları.
- **Sözlü Anlatım:** Modelin neden `%41,26` test Recall değeri ürettiğini ve deneysel sonuçların neden bağımsız test başarısı yerine geçmediğini açıklayın.

---

## Slayt 16 — Sonuç ve Gelecek Çalışmalar
- **Başlık:** Sonuç, Kazanımlar ve Gelecek Çalışmalar
- **Slayttaki Kısa Maddeler:**
  - **Kazanımlar:** Veri sızıntısız 48 koşul grubu ayrımı, doğrulama tabanlı eşik seçimi (`0,30`), `%85,86` test kesinliği, öznitelik mühendisliği (12 deney), eğitim miktarı analizi (31 deney) ve 4 aktif sekmeli (`A, B, C ve D`) sade HydroGuard Streamlit uygulaması
  - **Gelecek Çalışmalar:**
    - Döngü içi faz bazlı (sabit basınç / valf geçiş fazı) zaman serisi özniteliklerinin çıkarılması
    - Korelasyonlu sensörler için dikleştirme (PCA) ve olasılık kalibrasyonu (`CalibratedClassifierCV`)
    - 3 sınıflı (`Yok / Zayıf / Ciddi`) sızıntı şiddeti sınıflandırması
- **Görsel / Ekran Görüntüsü:** Proje mimarisi özeti ve soru-cevap ekranı.
- **Sözlü Anlatım:** Projenin temel kazanımlarını özetleyin ve hocanızın sorularını davet edin.

# HYDROGUARD — NAIVE BAYES TABANLI HİDROLİK POMPA SIZINTI TAHMİN SİSTEMİ
## Akademik Dönem Projesi Raporu

**Ders:** Makine Öğrenmesi (Bilgisayar Mühendisliği Bölümü)
**Uygulama / Proje Adı:** HydroGuard (Proje Deposu: `HydroGuard-AI`) — Naive Bayes Tabanlı Hidrolik Pompa Sızıntı Tahmin Sistemi
**Kullanılan Algoritma:** Gaussian Naive Bayes (`GaussianNB`)  
**Veri Seti:** UCI Condition Monitoring of Hydraulic Systems (Dataset #447 — ZeMA gGmbH)  

---

## Bölüm 1 — Projenin Amacı

### 1.1 Hidrolik Sistemler Nedir?
Hidrolik sistemler; sıkıştırılamaz bir akışkanın (genellikle mineral esaslı hidrolik yağın) basınçlandırılması yoluyla mekanik kuvvet ve hareket üreten güç iletim sistemleridir. Üretim hatları, iş makineleri, presler, havacılık eyleyicileri ve ağır sanayi ekipmanlarında yüksek güç yoğunluğu ve hassas kontrol sağladıkları için yaygın biçimde kullanılırlar. Tipik bir hidrolik devre; elektrik motoruyla tahrik edilen bir **hidrolik pompa**, basınç ve yön kontrol **valfleri**, ani basınç dalgalanmalarını sönümleyen **hidrolik akümülatör**, akışkan sıcaklığını dengede tutan **soğutucu** ve sistem durumunu izleyen basınç, debi, sıcaklık, güç ve titreşim sensörlerinden oluşur.

### 1.2 Hidrolik Pompalarda İç Sızıntı (Internal Pump Leakage) Nedir?
Hidrolik pompanın temel görevi, mekanik enerjiyi hidrolik enerjiye (basınç ve debiye) dönüştürmektir. Zamanla pompa içindeki hareketli parçalar (piston-silindir yüzeyleri, dişliler veya plaka contaları) arasındaki mikroskobik boşluklar sürtünme, kavitasyon ve yaşlanma nedeniyle genişler. Bu aşınma sonucunda yüksek basınçlı çıkış hattındaki akışkanın bir kısmı, devreye iletilmek yerine pompa gövdesi içinden düşük basınçlı emiş tarafına geri kaçar. Bu olguya **iç pompa sızıntısı (internal pump leakage)** adı verilir.

### 1.3 Arıza Tespiti Neden Önemlidir?
Dış sızıntıların aksine iç pompa sızıntısı sistem dışına yağ damlamasına yol açmadığı için operatör tarafından gözle fark edilemez. İç sızıntı büyüdükçe:
1. **Hacimsel verim düşer:** Aynı işi yapmak için pompanın daha fazla güç tüketmesi veya daha uzun süre çalışması gerekir.
2. **Isıl yük artar:** Yüksek basınçtan düşük basınca dar aralıklardan geçen akışkan sürtünmeyle ısınır, yağın viskozitesini düşürür ve aşınmayı hızlandırır.
3. **Plansız duruş riski doğar:** Erken aşamada tespit edilmeyen iç sızıntı, pompanın tamamen devre dışı kalmasına ve üretim hattında maliyetli duruşlara yol açar.

### 1.4 Makine Öğrenmesi Bu Problemi Çözmek İçin Nasıl Kullanılabilir?
İç sızıntı doğrudan ölçülemediği durumlarda, sistem üzerindeki çoklu sensörlerin (basınç, hacimsel akış, motor gücü, sıcaklık ve titreşim) çalışma döngüsü boyunca sergilediği ortak değişim örüntülerinden dolaylı olarak çıkarılabilir. Denetimli makine öğrenmesi (supervised learning) sınıflandırma algoritmaları, geçmişteki sağlam ve sızıntılı çalışma döngülerinin sensör özniteliklerinden istatistiksel bir karar sınırı öğrenerek yeni bir çalışma döngüsünün sızıntı sınıfına ait olup olmadığını otomatik olarak tahmin edebilir.

### 1.5 HydroGuard Projesinin Amacı
**HydroGuard** (depo adı: `HydroGuard-AI`) projesinin amacı; UCI *Condition Monitoring of Hydraulic Systems* veri setindeki **2.205 çalışma döngüsünden** altı temel sensörün 60 saniyelik ortalama değerlerini çıkarmak, veri sızıntısını (data leakage) önleyen **48 çalışma koşulu grubuna dayalı** bir eğitim/doğrulama/test ayrımı kurmak, yalnızca **Gaussian Naive Bayes (`GaussianNB`)** algoritmasıyla ikili sızıntı sınıflandırması (`0: Sızıntı Yok`, `1: Sızıntı Var`) yapmak, doğrulama kümesi üzerinde karar eşiği analizi gerçekleştirmek ve tüm sonuçları **Streamlit + Plotly** tabanlı dört sekmeli (`A, B, C ve D`) etkileşimli bir web uygulamasında sunmaktır.

> **Kapsam Notu:** Modelimiz bir arızanın gelecekte ne zaman meydana geleceğini (kalan faydalı ömür / RUL) tahmin etmez; mevcut 60 saniyelik çalışma döngüsünün sensör ölçümlerine göre hangi sızıntı sınıfına ait olduğunu sınıflandırır.

---

## Bölüm 2 — Kullanılan Veri Seti

### 2.1 Veri Setinin Kaynağı ve Genel Yapısı
- **Veri Seti Adı:** *Condition Monitoring of Hydraulic Systems* (UCI Machine Learning Repository — Dataset #447)
- **Orijinal Kaynak:** ZeMA gGmbH (Zentrum für Mechatronik und Automatisierungstechnik), Saarbrücken, Almanya (Helwig, Pignanelli ve Schütze, 2015)
- **Resmî Bağlantı:** https://archive.ics.uci.edu/dataset/447/condition+monitoring+of+hydraulic+systems

Veri seti, endüstriyel bir hidrolik test düzeneğinde kontrollü olarak oluşturulan farklı arıza ve çalışma koşullarından elde edilmiş **2.205 adet çalışma döngüsü (load cycle)** içermektedir. Her bir çalışma döngüsü tam **60 saniye** sürmektedir. Her sensör ayrı bir sekme (`\t`) ayracıyla biçimlendirilmiş, başlıksız `.txt` dosyasında tutulur; dosyalardaki her satır bir çalışma döngüsünü (`0..2204`), sütunlar ise 60 saniye içindeki zaman örneklerini temsil eder.

### 2.2 Seçilen Altı Sensör, Birimleri ve Örnekleme Sıklıkları
Ham veri setinde farklı noktalarda konumlandırılmış basınç, debi, sıcaklık, motor gücü ve titreşim sensörleri yer almaktadır. Projemizde hidrolik pompanın fiziksel davranışını farklı boyutlarıyla (basınç, debi, elektriksel güç, ısıl durum ve mekanik titreşim) temsil eden aşağıdaki **6 sensör** seçilmiştir:

| Sıra | Sensör Dosyası | Öznitelik Adı | Ölçülen Fiziksel Büyüklük | Birim | Örnekleme Frekansı | Döngü Başına Ham Sütun (60 sn) | Veri Türü |
|---:|---|---|---|---|---:|---:|---|
| **1** | `PS1.txt` | `PS1_ortalama` | Basınç 1 (Ana pompa çıkış hattı) | `bar` | `100 Hz` | `6.000` | `float64` |
| **2** | `PS2.txt` | `PS2_ortalama` | Basınç 2 (İkinci basınç ölçüm noktası) | `bar` | `100 Hz` | `6.000` | `float64` |
| **3** | `FS1.txt` | `FS1_ortalama` | Hacimsel akış (Devre debisi) | `L/dk` | `10 Hz` | `600` | `float64` |
| **4** | `EPS1.txt` | `EPS1_ortalama` | Motor gücü (Pompa elektrik motoru) | `W` | `100 Hz` | `6.000` | `float64` |
| **5** | `TS1.txt` | `TS1_ortalama` | Sıcaklık (Hidrolik yağ sıcaklığı) | `°C` | `1 Hz` | `60` | `float64` |
| **6** | `VS1.txt` | `VS1_ortalama` | Titreşim (Mekanik titreşim hızı) | `mm/sn` | `1 Hz` | `60` | `float64` |

### 2.3 Neden Yalnızca Altı Sensörün Döngü Ortalaması Kullanıldı?
Ham dosyalar tek bir çalışma döngüsü için toplam `6000 + 6000 + 600 + 6000 + 60 + 60 = 18.720` zaman noktası içermektedir. `GaussianNB` algoritmasına 18.720 yüksek korelasyonlu zaman adımını doğrudan vermek hem boyut lanetine (curse of dimensionality) hem de aşırı sayısal kararsızlığa yol açar. Bunun yerine her sensörün 60 saniyelik çalışma döngüsü ortalamasını almak:
1. Farklı örnekleme frekanslarına (`100 Hz`, `10 Hz`, `1 Hz`) sahip sensörleri döngü bazında ortak bir zaman ölçeğinde hizalar.
2. Her özniteliğin doğrudan fiziksel bir anlam (`bar`, `L/dk`, `W`, `°C`, `mm/sn`) taşımasını sağlar.
3. Web arayüzünde kullanıcının 6 sensör değerini elle girerek gerçek zamanlı tahmin alabilmesine olanak tanır.

### 2.4 Orijinal Sızıntı Sınıfları ve İkili Sınıflandırmaya Dönüştürme
`profile.txt` (`2.205 satır × 5 sütun`) dosyası her döngünün sistem durum etiketlerini içerir:
1. Sütun (`sogutucu`): Soğutucu verimi (`3`, `20`, `100` %)
2. Sütun (`valf`): Valf anahtarlama durumu (`73`, `80`, `90`, `100` %)
3. Sütun (`pompa_sizintisi_orijinal`): **Pompa iç sızıntı durumu** (`0`, `1`, `2`)
4. Sütun (`akumulator`): Akümülatör ön gaz basıncı (`90`, `100`, `115`, `130` bar)
5. Sütun (`kararlilik_bayragi`): Kararlılık bayrağı (`0`: kararlı, `1`: henüz kararlı olmayabilir)

Orijinal pompa iç sızıntısı (`pompa_sizintisi_orijinal`) dağılımı:
- **`0` (Sızıntı yok):** `1.221` kayıt (`%55,37`)
- **`1` (Zayıf sızıntı):** `492` kayıt (`%22,31`)
- **`2` (Ciddi sızıntı):** `492` kayıt (`%22,31`)

Projemizde problem, pompanın sağlıklı olup olmadığını belirleyen **ikili sınıflandırma (`sizinti`)** problemine dönüştürülmüştür:
- **`0` (Sızıntı Yok):** Orijinal etiket `0` → **`1.221` kayıt (`%55,37`)**
- **`1` (Sızıntı Var):** Orijinal etiket `1` veya `2` (`492 + 492`) → **`984` kayıt (`%44,63`)**

---

## Bölüm 3 — Veri Ön İşleme

Veri inceleme ve ön işleme adımları [veri_incele.py](../veri_incele.py) ve [veri_hazirla.py](../veri_hazirla.py) betiklerinde gerçekleştirilmiştir.

### 3.1 Ham Sensör Dosyalarının Okunması ve Geçerlilik Kontrolleri
- `veri_incele.sensor_dosyasini_kontrol_et()` fonksiyonu altı sensör dosyasının tamamını `pd.read_csv(..., sep="\t", header=None)` ile okumuş ve her dosyanın satır/sütun boyutunu (`2205 × 6000`, `2205 × 600`, `2205 × 60`), tüm sütunların sayısal (`float`) olduğunu, eksik değer (`NaN`) sayısının **`0`**, sonsuz değer (`inf`) sayısının **`0`** ve negatif ölçüm sayısının **`0`** olduğunu doğrulamıştır.
- `veri_incele.profili_kontrol_et()` fonksiyonu `profile.txt` dosyasındaki 5 sütunun tamamının yalnızca resmî UCI dokümantasyonunda tanımlı küme değerlerini içerdiğini ve geçersiz kayıt sayısının **`0`** olduğunu doğrulamıştır.

### 3.2 Sensör Ortalamalarının Hesaplanması ve Bağımsız Doğrulama
- `veri_hazirla.sensor_ortalamasini_hesapla(sensor_adi, beklenen_olcum_sayisi)` fonksiyonu her sensör matrisini okuyup `ham_veri.mean(axis=1)` işlemiyle her çalışma döngüsü için tek bir `float64` ortalama değer üretir.
- `veri_hazirla.ornek_ortalamalari_dogrula(tablo)` fonksiyonu `[0, 500, 1102, 1750, 2204]` numaralı kontrol döngülerinde `pandas` kullanmadan, doğrudan standart kütüphanedeki `math.fsum` ile ham metin satırlarının ortalamasını hesaplayıp `pandas` çıktısıyla karşılaştırmış ve en büyük farkın `< 1e-9` olduğunu `assert` ile kanıtlamıştır.

### 3.3 Hedef Değişken, Grup Kimliği ve Metaveri Ayrımı
- `veri_hazirla.hedefi_ikili_yap(pompa_sizintisi)` fonksiyonu `(pompa_sizintisi > 0).astype(int)` kuralıyla ikili `sizinti` sütununu üretir.
- `veri_hazirla.grup_kimligi_olustur(profil)` fonksiyonu yalnızca soğutucu, valf ve akümülatör durumlarını birleştirerek `S<sogutucu>-V<valf>-A<akumulator>` biçiminde (ör. `S3-V100-A130`) 48 benzersiz `grup_kimligi` değerini oluşturur.
- `veri_hazirla.veriyi_hazirla()` çıktısı `veri/islenmis/ozellikler.csv` (`2.205 satır × 14 sütun`) dosyasına kaydedilir.
- **Metaverilerin Model Girdilerinden Ayrılması:** `ozellikler.csv` içinde yer alan `dongu_no`, `sizinti`, `pompa_sizintisi_orijinal`, `sogutucu`, `valf`, `akumulator`, `kararlilik_bayragi` ve `grup_kimligi` sütunları metaveri/hedef sütunlarıdır. Model eğitiminde ve tahminlerde yalnızca `MODEL_GIRDILERI = ["PS1_ortalama", "PS2_ortalama", "FS1_ortalama", "EPS1_ortalama", "TS1_ortalama", "VS1_ortalama"]` listesi seçilerek metaverilerin modele sızması kesin olarak engellenmiştir.

---

## Bölüm 4 — Veri Setinin Bölünmesi

### 4.1 Neden Üç Ayrı Veri Kümesi (Eğitim, Doğrulama, Test) Oluşturduk?
Makine öğrenmesinde model parametrelerini öğrenmek (**Eğitim**), karar eşiği gibi hiperparametreleri seçmek (**Doğrulama**) ve nihai genelleme başarısını ölçmek (**Test**) aynı veri üzerinde yapılırsa sonuçlar aşırı iyimser (yanlı) olur. Bu nedenle:
1. **Eğitim Kümesi:** Yalnızca `GaussianNB` modelinin sınıf ortalama ve varyanslarını öğrenmek ve keşifsel sensör analizini (Bölüm D) yapmak için kullanılmıştır.
2. **Doğrulama Kümesi:** Test verisine hiç dokunmadan `0,01–0,99` aralığında karar eşiği analizi yapmak (Bölüm C) ve birincil karar eşiğini (`0,30`) belirlemek için kullanılmıştır.
3. **Test Kümesi:** Model ve karar eşiği (`0,30`) kilitlendikten sonra yalnızca tek bir kez nihai performansı ölçmek (Bölüm B) ve örnek döngü tahminlerini göstermek (Bölüm E) için kullanılmıştır.

### 4.2 Veri Sızıntısı (Data Leakage) ve Gruplu Ayrımın Gerekliliği
[veri_incele.py](../veri_incele.py) analizinde deneyin çalışma koşullarını art arda onlarca döngü boyunca sabit tuttuğu belirlenmiştir. Eğer 2.205 döngü standart rastgele `train_test_split` ile ayrılırsa, test kümesindeki bir döngünün hemen bir önceki veya bir sonraki saniyelerde aynı soğutucu, valf ve akümülatör şartlarında kaydedilmiş neredeyse ikizi eğitim kümesinde kalır. Bu durum **veri sızıntısına (data leakage)** yol açar; model yeni bir çalışma koşulunda sızıntıyı tanımayı değil, ezberlediği çalışma koşulunu hatırlamayı öğrenir.

### 4.3 48 Çalışma Koşulu Grubu ve `StratifiedGroupKFold` Yaklaşımı
- Grup anahtarı olarak hedef değişkeni (`pompa_sizintisi`) içermeyen **`(sogutucu, valf, akumulator)`** üçlüsü seçilmiştir (`3 × 4 × 4 = 48` çalışma koşulu grubu).
- Hedef etiket grup tanımına dahil edilmemiştir; böylece her çalışma koşulu grubunun içinde hem sızıntısız (`0`) hem sızıntılı (`1` ve `2`) döngüler birlikte yer alır ve model çalışma koşulunu değil sızıntı örüntüsünü ayırt etmeye zorlanır.
- [model_egit.py](../model_egit.py) içindeki `veriyi_ayir_ve_dogrula()` fonksiyonunda iki aşamalı `StratifiedGroupKFold(random_state=42)` uygulanmıştır:
  1. **1. Aşama:** 48 grubu bölmeden `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` ile ilk katman **Test Kümesi** olarak ayrılmıştır.
  2. **2. Aşama:** Kalan geliştirme verisi `StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=42)` ile bölünerek ilk katman **Doğrulama Kümesi**, kalan 3 katman **Eğitim Kümesi** olarak ayrılmıştır.

### 4.4 Gerçek Küme Dağılımı ve Oranların Neden Tam %60 / %20 / %20 Olmadığı

| Küme | Kayıt Sayısı | Toplam Veri Oranı | Koşul Grubu Sayısı | Sızıntı Yok (`0`) | Sızıntı Var (`1`) | Sızıntı Var Oranı |
|---|---:|---:|---:|---:|---:|---:|
| **Eğitim (`egitim`)** | **1.148** | **`%52,06`** | `29` grup | `556` | `592` | `%51,57` |
| **Doğrulama (`dogrulama`)** | **518** | **`%23,49`** | `9` grup | `332` | `186` | `%35,91` |
| **Test (`test`)** | **539** | **`%24,44`** | `10` grup | `333` | `206` | `%38,22` |
| **Toplam** | **2.205** | **`%100,00`** | **`48` grup** | **`1.221`** | **`984`** | **`%44,63`** |

**Oranların Farklılaşma Nedeni:** 48 çalışma koşulu grubunun döngü sayıları eşit değildir; çoğu grup 30 döngü içerirken, deneydeki üç büyük geçiş koşulu grubu (`S3-V100-A130`: `312` döngü, `S20-V100-A90`: `288` döngü, `S100-V100-A90`: `285` döngü) tek başına veri setinin yaklaşık `%40`'ını oluşturmaktadır. Bir grubun parçalanmaması kuralı nedeniyle büyük gruplardan biri doğrulama veya test katmanına düştüğünde küme oranları tam `%60 / %20 / %20` yerine **`%52,06 / %23,49 / %24,44`** olarak gerçekleşmiştir. Buna karşılık üç küme arasındaki **döngü kesişimi `0`** ve **koşul grubu kesişimi `0`** olarak `assert` ile garanti altına alınmıştır.

---

## Bölüm 5 — Gaussian Naive Bayes

### 5.1 Bayes Teoremi ve Kavramlar
Sınıflandırma probleminde $X = (x_1, x_2, \dots, x_6)$ altı sensör ortalamasından oluşan öznitelik vektörünü ve $y \in \{0, 1\}$ sızıntı sınıfını göstersin. **Bayes Teoremi**, gözlenen sensör vektörü $X$ verildiğinde döngünün $y$ sınıfına ait olma **sonsal olasılığını (posterior probability)** şu şekilde tanımlar:

$$P(y \mid X) = \frac{P(y) \cdot P(X \mid y)}{P(X)}$$

Burada:
- **$P(y)$ — Önsel Olasılık (Prior Probability):** Sensör ölçümlerini görmeden önce eğitim kümesinde $y$ sınıfının görülme sıklığıdır.
- **$P(X \mid y)$ — Olabilirlik (Likelihood):** Gerçek sınıf $y$ olduğunda $X$ sensör değerlerinin gözlenme koşullu olasılık yoğunluğudur.
- **$P(X)$ — Kanıt (Evidence):** Tüm sınıflar üzerinden toplam olasılık yoğunluğudur: $P(X) = P(y=0)P(X \mid y=0) + P(y=1)P(X \mid y=1)$.
- **$P(y \mid X)$ — Sonsal Olasılık (Posterior Probability):** Gözlenen sensör değerleri altında döngünün $y$ sınıfına ait olma olasılığıdır.

### 5.2 "Naive" (Koşullu Bağımsızlık) Varsayımı
Altı sürekli değişkenin ortak koşullu yoğunluğu $P(x_1, \dots, x_6 \mid y)$ doğrudan tahmin edilmek istendiğinde karmaşık kovaryans yapıları gerekir. **Naive Bayes** algoritması, sınıf $y$ bilindiğinde her bir sensör özniteliğinin diğerlerinden **koşullu bağımsız (conditionally independent)** olduğunu varsayar:

$$P(X \mid y) = P(x_1, x_2, \dots, x_6 \mid y) \approx \prod_{i=1}^{6} P(x_i \mid y)$$

Böylece sonsal olasılık:

$$P(y \mid X) = \frac{P(y) \prod_{i=1}^{6} P(x_i \mid y)}{\sum_{c \in \{0, 1\}} P(y=c) \prod_{i=1}^{6} P(x_i \mid y=c)}$$

biçimini alır.

### 5.3 Gaussian Dağılımı ve Sürekli Özniteliklerle Çalışma Mantığı
Altı sensör özniteliğimiz (`bar`, `L/dk`, `W`, `°C`, `mm/sn`) sürekli (`float64`) sayısal değişkenlerdir. **Gaussian Naive Bayes (`GaussianNB`)**, her sınıf $y \in \{0, 1\}$ içinde her bir öznitelik $x_i$'nin ortalaması $\mu_{i,y}$ ve varyansı $\sigma^2_{i,y}$ olan tek değişkenli bir **Gaussian (Normal) dağılımdan** geldiğini varsayar:

$$P(x_i \mid y) = \frac{1}{\sqrt{2\pi\sigma^2_{i,y}}} \exp\left( -\frac{(x_i - \mu_{i,y})^2}{2\sigma^2_{i,y}} \right)$$

Sayısal kararlılık için `scikit-learn` her varyansa `var_smoothing` ($10^{-9} \times \max(\sigma^2)$) kadar çok küçük bir terim ekler ve çarpım sırasında alt taşmayı (underflow) önlemek için hesaplamaları logaritmik uzayda ($\log P(y) + \sum_{i=1}^6 \log P(x_i \mid y)$) gerçekleştirir.

### 5.4 Model Eğitim Sırasında (`fit()`) Ne Öğrenir?
[model_egit.py](../model_egit.py) içinde `model.fit(egitim_verisi, egitim_hedef)` çağrıldığında `GaussianNB` herhangi bir yinelemeli gradyan inişi yapmaz; **1.148 eğitim kaydı** üzerinden analitik olarak yalnızca şu parametreleri hesaplayıp saklar:

1. **Sınıf Sayıları (`class_count_`) ve Önsel Olasılıklar (`class_prior_`):**
   - Sınıf `0` (Sızıntı Yok): $N_0 = 556 \implies P(y=0) = \frac{556}{1148} \approx 0,4843$
   - Sınıf `1` (Sızıntı Var): $N_1 = 592 \implies P(y=1) = \frac{592}{1148} \approx 0,5157$

2. **Her Sınıf ve Öznitelik İçin Öğrenilen Ortalama (`theta_` / $\mu_{i,y}$) ve Standart Sapma ($\sqrt{\text{var\_}}$ / $\sigma_{i,y}$):**

| Öznitelik ($x_i$) | Birim | $\mu_{i,0}$ (Sızıntı Yok Ort.) | $\sigma_{i,0}$ (Sızıntı Yok Std.) | $\mu_{i,1}$ (Sızıntı Var Ort.) | $\sigma_{i,1}$ (Sızıntı Var Std.) |
|---|---|---:|---:|---:|---:|
| **`PS1_ortalama`** | `bar` | `158,6802` | `2,6610` | `162,1052` | `5,9920` |
| **`PS2_ortalama`** | `bar` | `107,5604` | `2,5732` | `111,0326` | `6,4551` |
| **`FS1_ortalama`** | `L/dk` | `6,5776` | `0,4289` | `5,7210` | `1,3022` |
| **`EPS1_ortalama`** | `W` | `2450,0842` | `63,5061` | `2529,8402` | `74,1775` |
| **`TS1_ortalama`** | `°C` | `47,8366` | `7,7385` | `45,5752` | `8,6622` |
| **`VS1_ortalama`** | `mm/sn` | `0,6207` | `0,0513` | `0,6219` | `0,0737` |

Toplamda model yalnızca **2 önsel olasılık + 12 ortalama + 12 varyans = 26 sayısal parametre** öğrenmektedir.

### 5.5 `predict_proba()` ve `predict()` Arasındaki Fark ve Öğretici Örnek
- **`model.predict_proba(X)`:** Her kayıt için $[P(y=0 \mid X),\, P(y=1 \mid X)]$ şeklinde toplamı `1,0` olan iki sütunlu sonsal olasılık matrisini döndürür.
- **`model.predict(X)`:** Varsayılan olarak en yüksek sonsal olasılığa sahip sınıfı (iki sınıflı durumda $P(y=1 \mid X) \ge 0,50$ kuralını) döndürür.
- **Projede Karar Verme Mantığı (Örnek):**
  Web arayüzünde varsayılan eğitim medyanları (`PS1=158,94`, `PS2=107,67`, `FS1=6,52`, `EPS1=2480,86`, `TS1=44,89`, `VS1=0,618`) modele verildiğinde:
  - Bu değerler Sınıf `0` ortalamalarına ($\mu_{i,0}$) çok yakın ve Sınıf `0`'ın daha dar olan standart sapmaları ($\sigma_{i,0}$) içinde kaldığı için Sınıf `0` Gaussian yoğunlukları yüksek çıkar.
  - `predict_proba()` çıktısı $P(y=0 \mid X) = 0,979955$ (`%98,00`) ve $P(y=1 \mid X) = 0,020045$ (`%2,00`) olarak hesaplanır.
  - Seçili karar eşiği $T = 0,30$ olduğunda $0,020045 < 0,30$ olduğu için model **`0` (Sızıntı Yok)** kararını verir.

---

## Bölüm 6 — Model Eğitimi ve Değerlendirme Ölçütleri

### 6.1 Modelin Eğitilmesi ve `joblib` ile Kaydedilmesi
[model_egit.py](../model_egit.py) içindeki `modeli_kaydet_ve_dogrula()` fonksiyonu, eğitilen `GaussianNB` nesnesini, `ozellik_sirasi` listesini, `sinif_etiketleri` (`[0, 1]`), `varsayilan_esik` (`0.50`), `rastgele_tohum` (`42`), yalnızca eğitim kümesinden hesaplanan `egitim_istatistikleri` (`min, max, median`) ve `kume_indeksleri` sözlüğünü tek bir paket halinde `modeller/hydroguard_model.joblib` (`8,18 KB`) dosyasına kaydeder. Kayıttan hemen sonra dosya geri yüklenerek doğrulama kümesi üzerindeki olasılıkların `atol=0.0, rtol=0.0` hassasiyetle birebir aynı olduğu doğrulanmıştır.

### 6.2 Confusion Matrix (Karmaşıklık Matrisi) ve Temel Kavramlar
Pozitif sınıf **`1 = Sızıntı Var`**, negatif sınıf **`0 = Sızıntı Yok`** olarak tanımlanmıştır:
- **TN (True Negative — Doğru Negatif):** Gerçekte sızıntı olmayan (`0`) döngünün doğru biçimde `0` tahmin edilmesi.
- **FP (False Positive — Yanlış Pozitif / Yanlış Alarm):** Gerçekte sızıntı olmayan (`0`) döngüye yanlışlıkla `1 (Sızıntı Var)` denmesi.
- **FN (False Negative — Yanlış Negatif / Kaçırılan Sızıntı):** Gerçekte sızıntı olan (`1`) döngüye yanlışlıkla `0 (Sızıntı Yok)` denmesi.
- **TP (True Positive — Doğru Pozitif):** Gerçekte sızıntı olan (`1`) döngünün doğru biçimde `1` olarak yakalanması.

### 6.3 Değerlendirme Ölçütleri ve Formülleri
1. **Doğruluk (Accuracy):** Tüm çalışma döngüleri içinde doğru sınıflandırılanların oranıdır:
   $$\text{Accuracy} = \frac{TP + TN}{TP + TN + FP + FN}$$
2. **Kesinlik (Precision):** Modelin *"Sızıntı Var"* dediği döngülerin gerçekte ne kadarının sızıntılı olduğunu ölçer (yanlış alarm kontrolü):
   $$\text{Precision} = \frac{TP}{TP + FP}$$
3. **Duyarlılık (Recall / Sensitivity):** Gerçekteki tüm sızıntılı döngülerin ne kadarının model tarafından yakalandığını ölçer (arıza kaçırmama yeteneği):
   $$\text{Recall} = \frac{TP}{TP + FN}$$
4. **F1-Skoru (F1-Score):** Kesinlik ve Duyarlılığın harmonik ortalamasıdır; iki ölçüt arasındaki dengeyi özetler:
   $$\text{F1-Score} = 2 \cdot \frac{\text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}} = \frac{2 \cdot TP}{2 \cdot TP + FP + FN}$$

---

## Bölüm 7 — Karar Eşiği Analizi

### 7.1 Karar Eşiği Nedir ve Varsayılan 0,50 Eşiği Ne Anlama Gelir?
`GaussianNB` her döngü için $p = P(y=1 \mid X) \in [0, 1]$ sızıntı olasılık skoru üretir. **Karar eşiği ($T$)**, hangi skorun üzerindeki döngülere *"Sızıntı Var (`1`)"* deneceğini belirleyen sınır değerdir:

$$\hat{y} = \begin{cases} 1 (\text{Sızıntı Var}), & \text{eğer } P(y=1 \mid X) \ge T \\ 0 (\text{Sızıntı Yok}), & \text{eğer } P(y=1 \mid X) < T \end{cases}$$

Standart `model.predict()` fonksiyonu $T = 0,50$ kullanır. Ancak **518 kayıtlık Doğrulama kümesi** (`332` yok, `186` var) üzerinde yapılan incelemede, sızıntısız (`0`) hiçbir doğrulama kaydının $0,3764$ üzerinde olasılık almadığı ve $[0,50,\, 0,99)$ aralığında hiçbir doğrulama kaydının bulunmadığı görülmüştür. Bu nedenle $T = 0,50$ eşiğinde yanlış alarm sıfır (`FP = 0`, `Precision = %100,00`) olmasına rağmen, 186 gerçek sızıntının yalnızca 37'si yakalanabilmiştir (`Recall = %19,89`, `FN = 149`).

### 7.2 Doğrulama Kümesi (`n = 518`) Karar Eşiği Tablosu ve Precision–Recall Dengesi
[esik_analizi.py](../esik_analizi.py) ile doğrulama kümesinde elde edilen gerçek sonuçlar:

| Karar Eşiği ($T$) | Doğruluk (Accuracy) | Kesinlik (Precision) | Duyarlılık (Recall) | F1-Skoru (F1-Score) | TP | TN | FP | FN | Pozitif Tahmin |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **0,01** | `%41,12` | `%37,73` | **`%98,39`** | **`%54,55`** | `183` | `30` | `302` | `3` | `485` |
| **0,05** | `%34,17` | `%28,29` | `%54,30` | `%37,20` | `101` | `76` | `256` | `85` | `357` |
| **0,10** | `%34,94` | `%28,61` | `%54,30` | `%37,48` | `101` | `80` | `252` | `85` | `353` |
| **0,20** | `%36,49` | `%29,28` | `%54,30` | `%38,04` | `101` | `88` | `244` | `85` | `345` |
| **0,30 (Seçilen)** | **`%67,76`** | **`%56,55`** | **`%44,09`** | **`%49,55`** | **`82`** | **`269`** | **`63`** | **`104`** | **`145`** |
| **0,40** | **`%74,52`** | **`%100,00`** | `%29,03` | `%45,00` | `54` | `332` | **`0`** | `132` | `54` |
| **0,50 (Varsayılan)** | `%71,24` | **`%100,00`** | `%19,89` | `%33,18` | `37` | `332` | `0` | `149` | `37` |
| **0,60 – 0,99** | `%71,24` | `%100,00` | `%19,89` | `%33,18` | `37` | `332` | `0` | `149` | `37` |

### 7.3 Neden 0,30 Karar Eşiğini Seçtik?
1. **`0,50` Eşiği Çok Tutucudur:** Gerçek sızıntıların `%80,11`'ini (`149 / 186`) kaçırmaktadır (`Recall = %19,89`).
2. **`0,01` – `0,20` Eşikleri Aşırı Yanlış Alarm Üretir:** `0,01` eşiğinde F1-Skoru matematiksel olarak `%54,55` ile en yüksek değerine ulaşsa da 332 sağlam döngünün **302 tanesinde yanlış alarm (`FP = 302`)** üretmektedir. Özellikle sistemin henüz ısınma/geçiş rejiminde olduğu `kararlilik_bayragi = 1` kayıtlarında `0,20` ve altında yanlış alarmlar patlamaktadır (`233` sağlam kaydın `205`–`223`'ü yanlış alarm). Bu durum, **yüksek F1-Skorunun tek başına endüstriyel uygunluğu garanti etmediğini** kanıtlar.
3. **`0,30` Dengeli Karar Noktasıdır:** Eşik `0,50`'den `0,30`'a indirildiğinde yakalanan gerçek sızıntı sayısı `37`'den **`82`'ye** (`Recall: %19,89 → %44,09`), F1-Skoru ise `%33,18`'den **`%49,55`'e** yükselirken, yanlış alarmlar (`FP = 63`, `Precision = %56,55`) `0,20` altındaki çöküş bölgesine girmeden makul sınırda tutulmuştur. Bu karar **test sonuçları görülmeden önce** verilmiş ve sabitlenmiştir.

---

## Bölüm 8 — Nihai Test Sonuçları

Doğrulama analizinde kilitlenen **`0,30` sabit karar eşiği**, eğitim ve doğrulama aşamalarında hiç kullanılmamış olan **10 çalışma koşulu grubundaki 539 bağımsız Test kaydı** (`333` Sızıntı Yok, `206` Sızıntı Var) üzerinde [nihai_test.py](../nihai_test.py) ile tek sefer değerlendirilmiş ve [nihai_test_sonuclari.json](../sonuclar/nihai_test_sonuclari.json) dosyasına kaydedilmiştir.

### 8.1 Sabit Nihai Test Performans Ölçütleri (`n = 539`, Eşik = `0,30`)

| Ölçüt | Oran | Yüzde | Açıklama |
|---|---:|---:|---|
| **Doğruluk (Accuracy)** | `0,749536` | **`%74,95`** | `539` test döngüsünün `404` tanesi (`319 + 85`) doğru sınıflandırılmıştır. |
| **Kesinlik (Precision)** | `0,858586` | **`%85,86`** | Modelin sızıntı uyarısı verdiği `99` döngünün `85`'i gerçekte sızıntılıdır. |
| **Duyarlılık (Recall)** | `0,412621` | **`%41,26`** | Gerçekte sızıntılı olan `206` döngünün `85`'i yakalanmış, `121`'i kaçırılmıştır. |
| **F1-Skoru (F1-Score)** | `0,557377` | **`%55,74`** | Kesinlik (`%85,86`) ve Duyarlılığın (`%41,26`) harmonik ortalamasıdır. |

### 8.2 Nihai Test Confusion Matrix (`n = 539`, Eşik = `0,30`)

| | Tahmin: Sızıntı Yok (`0`) | Tahmin: Sızıntı Var (`1`) | Satır Toplamı |
|---|---:|---:|---:|
| **Gerçek: Sızıntı Yok (`0`)** | **TN = 319** | **FP = 14** | `333` |
| **Gerçek: Sızıntı Var (`1`)** | **FN = 121** | **TP = 85** | `206` |
| **Sütun Toplamı** | `440` | `99` | **`539`** |

### 8.3 Sonuçların Akademik Yorumu ve Düşük Recall Değerlendirmesi
- **Güçlü Yön (Yüksek Kesinlik ve Düşük Yanlış Alarm):** Model, daha önce hiç görmediği 10 çalışma koşulu grubundaki `333` sızıntısız döngünün **`319` tanesini doğru tanımış (`TN = 319`)** ve yalnızca **`14` yanlış alarm (`FP = 14`)** üretmiştir (`Precision = %85,86`).
- **Zayıf Yön (Düşük Recall = `%41,26` ve `FN = 121`):** Model, test kümesindeki **`206` gerçek sızıntılı döngünün yalnızca `85` tanesini yakalayabilmiş (`TP = 85`) ve `121` gerçek sızıntıyı kaçırmıştır (`FN = 121`)**. Orijinal sızıntı şiddetine göre incelendiğinde model zayıf sızıntıların (`1`) `36 / 103`'ünü (`%34,95`), ciddi sızıntıların (`2`) ise `49 / 103`'ünü (`%47,57`) yakalayabilmiştir.
- **Kararlılık Bayrağı Alt Grupları:** Test kümesinde kararlı döngülerde (`kararlilik_bayragi = 0`, `n = 300`: `100` yok, `200` var) `TP = 83, TN = 88, FP = 12, FN = 117` (`Precision = %87,37`, `Recall = %41,50`, `F1 = %56,27`) elde edilirken; henüz kararlı olmayabilecek döngülerde (`kararlilik_bayragi = 1`, `n = 239`: `233` yok, `6` var) `TP = 2, TN = 231, FP = 2, FN = 4` (`Accuracy = %97,49`) elde edilmiştir.

---

## Bölüm 9 — Streamlit Web Uygulaması ([app.py](../app.py))

Web arayüzü güncel uygulama adı olan **HydroGuard** başlığıyla, koyu lacivert (`#0F172A`, `#1E293B`), turkuaz (`#06B6D4`) ve kehribar (`#F59E0B`) kurumsal renk paletiyle tasarlanmış olup sol kenar çubuğunda **Ortak Karar Eşiği** kaydırıcısını (`key="ortak_karar_esigi"`, `0,01–0,99`, varsayılan `0,30`) ve ana ekranda üniversite sunumu için sadeleştirilmiş **dört aktif sekmeyi (Bölüm A, B, C ve D)** barındırır:

1. **Bölüm A — Makine Sızıntı Tahmini (`bolum_a_tahmin_paneli`):**
   - **Veri Kapsamı:** Tekil kullanıcı girdisi (varsayılan başlangıç değerleri ve referans aralıklar: **1.148 Eğitim kaydının** medyan ve min–maks değerleri).
   - **Çalışma Biçimi:** 2 satır × 3 sütun düzeninde 6 sayısal giriş alanı sunar. Eğitim aralığı dışındaki değerleri sessizce kırpmaz, kullanıcıya `st.warning` ile uyarı gösterir. *"Sızıntı Tahmini Yap"* butonuna basıldığında `tahmin_yap()` fonksiyonu `GaussianNB` modelinden ham olasılıkları hesaplayıp `st.session_state["son_tahmin"]` içine kaydeder. Kenar çubuğundaki ortak karar eşiği değiştirildiğinde ham olasılıklar değişmeden sınıf kararı (`Sızıntı Yok` / `Sızıntı Var`) ve Plotly yatay çubuk grafiği üzerindeki eşik çizgisi anlık güncellenir.
2. **Bölüm B — Nihai Model Performansı (`bolum_b_nihai_performans`):**
   - **Veri Kapsamı:** **539 kayıtlık Test kümesi** ([nihai_test_sonuclari.json](../sonuclar/nihai_test_sonuclari.json) dosyasından okunur, **Sabit Eşik: `0,30`**).
   - **Çalışma Biçimi:** `Doğruluk (%74,95)`, `Kesinlik (%85,86)`, `Duyarlılık (%41,26)` ve `F1-Skoru (%55,74)` kartlarını, Plotly Confusion Matrix ısı haritasını (`TN=319, FP=14, FN=121, TP=85`) ve açıklamalı özet tabloyu gösterir. Kenar çubuğu kaydırıcısından kesinlikle etkilenmez.
3. **Bölüm C — İnteraktif Karar Eşiği Analizi (`bolum_c_esik_analizi`):**
   - **Veri Kapsamı:** Yalnızca **518 kayıtlık Doğrulama kümesi** (`kume == "dogrulama"`).
   - **Çalışma Biçimi:** `dogrulama_analiz_verisini_hazirla()` fonksiyonu `@st.cache_data` ile 518 doğrulama kaydının olasılıklarını ve `0,01–0,99` (99 noktalı) performans tablosunu önbelleğe alır. Ortak karar eşiği kaydırıcısı hareket ettirildiğinde 4 performans kartı, 4 metrikli karar eşiği–performans çizgi grafiği, dinamik Confusion Matrix ısı haritası ve `TP/TN/FP/FN` hata dağılımı grafiği anlık olarak güncellenir.
4. **Bölüm D — Örnek Kayıt Analizi (`bolum_e_ornek_analizi`):**
   - **Veri Kapsamı:** Yalnızca **539 kayıtlık Test kümesi** (`kume == "test"`, **Sabit Eşik: `0,30`**).
   - **Çalışma Biçimi:** Kullanıcının 539 test döngüsünden birini seçmesini sağlar (altında `TN: 466`, `TP: 476`, `FP: 469`, `FN: 527` sunum ipucu yer alır). Seçilen döngünün 6 gerçek sensör ortalamasını salt-okunur kartlarda gösterir, **Gerçek Durum** ile **Modelin Tahmini (Sabit Eşik = 0,30)** kartlarını yan yana karşılaştırır, sonucun `TN / TP / FP / FN` türünü açıklar ve sınıf skorlarını olasılık grafiğiyle görselleştirir. (Önceki geliştirme aşamalarında `Bölüm E` olarak adlandırılan bu sekme, sadeleştirilmiş dört sekmeli arayüzde `D. Örnek Kayıt Analizi` olarak gösterilmektedir.)

> **Arayüz Sadeleştirme Notu (Aşama 11 ve Aşama 12):**
> Önceki geliştirme aşamalarında oluşturulan keşifsel sensör veri analizi (eski Bölüm D), öznitelik mühendisliği karşılaştırması (eski Bölüm F) ve eğitim verisi miktarı analizi (eski Bölüm G) sekmeleri, sayfa sonlarındaki uzun akademik yorum blokları ve Örnek Kayıt Analizi altındaki metaveri tablosu canlı sunum arayüzünü sadeleştirmek amacıyla `app.py` dosyasından çıkarılmış; uygulama başlığı **HydroGuard** ve aktif sekmeler **`A, B, C ve D`** olarak düzenlenmiştir. Buna karşılık Aşama 8 ve Aşama 9 kapsamında gerçekleştirilen tüm deneysel çalışmaların Python betikleri (`deneyler/`), sonuç dosyaları (`deneyler/sonuclar/`) ve bu rapordaki **Bölüm 11** ile **Bölüm 12** bulguları proje kayıtları olarak eksiksiz korunmaktadır.

---

## Bölüm 10 — Kullanılan Teknolojiler

| Teknoloji / Kütüphane | Sürüm | Projedeki Görevi |
|---|---|---|
| **Python** | `3.13.16` | Veri işleme, model eğitimi, analiz betikleri ve web uygulamasının temel programlama dili. |
| **pandas** | `3.1.1` | Sekme ayracıyla biçimlenmiş ham sensör matrislerinin okunması, döngü ortalama ve standart sapmalarının (`ddof=1`) alınması, `DataFrame` işlemleri ve CSV yönetimi. |
| **numpy** | `2.5.5` | Sayısal dizi işlemleri, sonluluk (`isfinite`) ve olasılık toplamı (`allclose`) doğrulamaları, rastgele tohumlu (`default_rng`) grup örneklemesi. |
| **scikit-learn** | `1.9.1` | `GaussianNB` sınıflandırma modeli, `StratifiedGroupKFold` gruplu veri ayrımı, `SelectKBest` / `f_classif` ANOVA F-testi ve performans ölçütleri. |
| **Streamlit** | `1.67.0` | Dört aktif sekmeli (`A, B, C ve D`) etkileşimli HydroGuard web arayüzünün, `@st.cache_data` / `@st.cache_resource` önbelleklemesinin ve `AppTest` otomatik arayüz doğrulamasının çalıştırılması. |
| **Plotly** | `7.1.0` | Sınıf olasılık grafiği, Confusion Matrix ısı haritası, eşik–performans çizgi grafikleri ve hata dağılımı grafiklerinin çizimi. |
| **joblib** | `1.6.0` | Eğitilmiş ana `GaussianNB` modelinin ve eğitim kümesi metaverilerinin `hydroguard_model.joblib` olarak serileştirilmesi ve yüklenmesi. |

---

## Bölüm 11 — Deneysel Öznitelik Mühendisliği Analizi (Aşama 8 — `deneyler/` Kayıtları)

Ana `GaussianNB` modelini, veri ayrımını ve 539 kayıtlık Test kümesini hiç değiştirmeden; [deneyler/oznitelik_secimi.py](../deneyler/oznitelik_secimi.py), [deneyler/oznitelik_cikarimi.py](../deneyler/oznitelik_cikarimi.py) ve [deneyler/deneysel_karsilastirma.py](../deneyler/deneysel_karsilastirma.py) betikleriyle **Feature Selection (Öznitelik Seçimi)** ve **Feature Extraction (Yeni Öznitelik Çıkarımı)** yöntemleri araştırılmıştır. Tüm seçimler yalnızca **1.148 eğitim kaydında** yapılmış, tüm deneysel modeller yalnızca **518 doğrulama kaydında (`Sabit Eşik = 0,30`)** karşılaştırılmıştır.

### 11.1 Feature Selection: Genel vs Sınıf İçi Korelasyon ve ANOVA F-Skoru (`SelectKBest`)
- **Genel ve Sınıf İçi Korelasyon Farkı:** `GaussianNB` genel korelasyondan ziyade sınıf verildiğinde ($y=0$ veya $y=1$ içinde) özniteliklerin koşullu bağımsız olduğunu varsayar. Eğitim kümesinde `PS1_ortalama` ile `PS2_ortalama` hem genel veride (`r = 0,9948`) hem de her iki sınıfın kendi içinde (`Sınıf 0: 0,9825`, `Sınıf 1: 0,9970`) neredeyse tam doğrusal bağımlılık göstermektedir. `EPS1_ortalama` ile `TS1_ortalama` ise genel veride orta düzeyde (`r = -0,4101`) ilişkiliyken, `Sınıf 0` içinde çok güçlü negatif korelasyon (`r = -0,8784`) sergilemektedir.
- **ANOVA F-Testi (`f_classif`) Sıralaması (`n = 1.148`):**
  1. `EPS1_ortalama`: $F = 380,04$ ($p = 2,53 \times 10^{-73}$)
  2. `FS1_ortalama`: $F = 218,00$ ($p = 2,71 \times 10^{-45}$)
  3. `PS1_ortalama`: $F = 153,01$ ($p = 4,44 \times 10^{-33}$)
  4. `PS2_ortalama`: $F = 139,73$ ($p = 1,66 \times 10^{-30}$)
  5. `TS1_ortalama`: $F = 21,62$ ($p = 3,71 \times 10^{-6}$)
  6. `VS1_ortalama`: **$F = 0,11$ ($p = 0,7454$ — Sınıf 0 ort: `0,6207`, Sınıf 1 ort: `0,6219 mm/sn`; sınıfları doğrusal olarak hiç ayıramamaktadır).**

### 11.2 Feature Extraction: Döngü İçi Standart Sapma (`ddof = 1`) Çıkarımı
`veri/ham/` altındaki 6 ham sensör matrisinin her satırı (60 saniyelik çalışma döngüsü) üzerinden örneklem standart sapması (`std(axis=1, ddof=1)`) hesaplanarak 6 mevcut ortalama + 6 yeni standart sapma = **12 öznitelikli** [deneysel_ozellikler_12.csv](../deneyler/sonuclar/deneysel_ozellikler_12.csv) tablosu oluşturulmuştur.
- **`VS1_ortalama` vs `VS1_std` Bulgusu:** Ortalama titreşim (`VS1_ortalama`, $F = 0,11$) sınıfları hiç ayıramazken, döngü içi titreşim standart sapması (**`VS1_std`**, **$F = 185,67$**, $p = 2,70 \times 10^{-39}$) tüm 12 öznitelik içinde en ayırt edici 3. öznitelik olmuştur.
- **Yeni Öznitelikler Arası Korelasyon:** 12 öznitelik arasındaki 66 çiftten **27'sinde `|r| >= 0,70`** bulunmuştur (`PS1_std – EPS1_std r = 0,9990`, `PS2_ortalama – PS2_std r = 0,9882`, `PS1_ortalama – PS2_std r = 0,9831`).

### 11.3 12 Deneyin Doğrulama Kümesi (`n = 518`, Sabit Eşik = `0,30`) Sonuçları

| Deney Adı | Kategori | Öznitelik | Accuracy (%) | Precision (%) | Recall (%) | F1-Score (%) | TP | TN | FP | FN |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1. Temel Model (6 Ortalama)** | Feature Selection | `6` | `67,76` | `56,55` | `44,09` | `49,55` | `82` | `269` | `63` | `104` |
| **2. PS2 Çıkarılmış (5 Ortalama)** | Feature Selection | `5` | `35,91` | `29,02` | `54,30` | `37,83` | `101` | `85` | `247` | `85` |
| **3.1. SelectKBest (`k=2: FS1, EPS1`)** | Feature Selection | `2` | `34,75` | `28,53` | `54,30` | `37,41` | `101` | `79` | `253` | `85` |
| **3.2. SelectKBest (`k=3: PS1, FS1, EPS1`)** | Feature Selection | `3` | `53,09` | `39,00` | `54,30` | `45,39` | `101` | `174` | `158` | `85` |
| **3.3. SelectKBest (`k=4: PS1, PS2, FS1, EPS1`)** | Feature Selection | `4` | `72,01` | `100,00` | `22,04` | `36,12` | `41` | `332` | `0` | `145` |
| **3.4. SelectKBest (`k=5: VS1 Hariç 5 Ortalama`)** | Feature Selection | `5` | `71,62` | `70,10` | `36,56` | `48,06` | `68` | `303` | `29` | `118` |
| **4.1. 12 Öznitelik (`6 Ortalama + 6 Std`)** | Feature Extraction | `12` | `71,24` | `100,00` | `19,89` | `33,18` | `37` | `332` | `0` | `149` |
| **4.2. Yalnızca 6 Standart Sapma (`PS1_std..VS1_std`)** | Feature Extraction | `6` | `71,24` | `100,00` | `19,89` | `33,18` | `37` | `332` | `0` | `149` |
| **4.3. PS2 Hariç 10 Öznitelik (`5 Ortalama + 5 Std`)** | **Extraction + Selection** | **`10`** | **`77,41`** | **`100,00`** | `37,10` | **`54,12`** | **`69`** | **`332`** | **`0`** | `117` |
| **4.4. 12 Öznitelikten SelectKBest (`k=4`)** | Extraction + Selection | `4` | `36,49` | `30,08` | **`58,06`** | `39,63` | `108` | `81` | `251` | `78` |
| **4.5. 12 Öznitelikten SelectKBest (`k=6`)** | Extraction + Selection | `6` | `36,49` | `29,15` | `53,76` | `37,81` | `100` | `89` | `243` | `86` |
| **4.6. 12 Öznitelikten SelectKBest (`k=8`)** | Extraction + Selection | `8` | `72,39` | `100,00` | `23,12` | `37,55` | `43` | `332` | `0` | `143` |

- **Temel Bulgular:**
  1. `VS1_ortalama` çıkarıldığında (`Deney 3.4`), yanlış alarmlar `63`'ten **`29`'a** inmiş ve Kesinlik `%56,55`'ten **`%70,10`'a** yükselmiştir.
  2. `12 Öznitelik` (`Deney 4.1`) ile `Yalnızca 6 Standart Sapma` (`Deney 4.2`) modellerinin sürekli `P(1)` olasılık skorları farklıdır (ortalama mutlak fark `0,0487`, maks fark `0,0977`); ancak her iki modelde de `[0,16 – 0,99]` bandında kayıt bulunmadığı için `0,30` eşiğinde yalnızca `S3-V100-A90` (`20` kayıt) ve `S3-V80-A115` (`17` kayıt) gruplarındaki aynı **37 uç sızıntılı döngü** pozitif tahmin edilmiştir (`TP = 37, FP = 0, F1 = %33,18`).
  3. Yedekli `PS2_ortalama` ve `PS2_std` çıkarıldığında (`Deney 4.3: PS2 Hariç 10 Öznitelik`), 332 sağlam doğrulama kaydının tamamında en yüksek `P(1)` skoru `0,2400 < 0,30` kalarak **`FP = 0` (`Precision = %100,00`)** korunmuş; buna karşılık üç `S100` koşul grubundan (`S100-V100-A115: 8`, `S100-V100-A90: 10`, `S100-V73-A130: 14`) toplam **32 ek sızıntı yakalanarak `TP` sayısı `37`'den `69`'a (`Accuracy = %77,41`, `F1 = %54,12`)** yükselmiştir.

---

## Bölüm 12 — Eğitim Verisi Miktarı Analizi ve Metodolojik Değerlendirme (Aşama 9 — `deneyler/` Kayıtları)

[deneyler/egitim_miktari_analizi.py](../deneyler/egitim_miktari_analizi.py) betiğiyle, mevcut **1.148 kayıtlık Eğitim kümesindeki 29 çalışma koşulu grubunun** bütünlüğü korunarak (hiçbir grup bölünmeden) yaklaşık **`%40`, `%60`, `%80` ve `%100`** oranlarında iç içe büyüyen ($G_{40} \subset G_{60} \subset G_{80} \subset G_{100}$) alt kümeler oluşturulmuş; `%40, %60, %80` oranları kayıtlı 10 rastgele tohumla (`4201..4210`) tekrarlanarak toplam **31 deney** **518 kayıtlık Doğrulama kümesinde (`Sabit Eşik = 0,30`)** değerlendirilmiştir.

### 12.1 Eğitim Oranlarına Göre Doğrulama Özeti (`n_doğrulama = 518`, Eşik = `0,30`)

| Eğitim Oranı | Tekrar | Benzersiz Alt Küme | Gerçek Kayıt (`Ort ± Std [Min–Maks]`) | Grup (`Ort`) | Sızıntı Var (`%`) | Accuracy (`% Ort ± Std`) | Precision (`% Ort ± Std`) | Recall (`% Ort ± Std`) | F1-Score (`% Ort ± Std`) | TP (`Ort`) | FP (`Ort`) | FN (`Ort`) |
|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`%40`** | `10` | `10 / 10` | `459,0 ± 11,3 [446–476]` | `14,0` | `%62,32` | `74,58 ± 6,92` | `99,58 ± 1,32` | `29,35 ± 19,35` | `42,86 ± 18,37` | `54,6` | `0,3` | `131,4` |
| **`%60`** | `10` | `10 / 10` | `691,9 ± 10,9 [682–715]` | `19,2` | `%56,83` | `61,20 ± 16,68` | `78,86 ± 34,04` | `30,81 ± 16,32` | `35,49 ± 3,09` | `57,3` | `72,3` | `128,7` |
| **`%80`** | `10` | `9 / 10` | `924,0 ± 12,8 [905–938]` | `23,3` | `%51,58` | `55,87 ± 15,09` | `55,55 ± 30,31` | **`44,19 ± 14,02`** | `41,80 ± 6,60` | **`82,2`** | `124,8` | **`103,8`** |
| **`%100`** | `1` | `1 / 1` | **`1.148,0 [1148–1148]`** | **`29,0`** | **`%51,57`** | **`67,76 ± 0,00`** | **`56,55 ± 0,00`** | **`44,09 ± 0,00`** | **`49,55 ± 0,00`** | **`82,0`** | **`63,0`** | **`104,0`** |

### 12.2 Kritik Metodolojik Bulgular ve Kontroller
1. **Neden `%40` Alt Kümelerinde Ortalama Sızıntılı Kayıt Oranı `%62,32` Çıkmıştır (Tam Eğitim Kümesinde `%51,57` İken)?**
   - Tam eğitim kümesindeki 29 gruptan 23 standart grup (`30` kayıt: `10` Yok, `20` Var → `%66,67` sızıntı) ve 5 orta grup (`43` kayıt: `21` Yok, `22` Var → `%51,16` sızıntı) toplam `905` kayıtta **`%62,98` sızıntı oranına** sahiptir. Tam eğitim kümesinin oranını `%51,57`'ye çeken tek unsur, **`243` kaydının `221`'i sızıntısız (`0`) ve yalnızca `22`'si sızıntılı (`%9,05` sızıntı)** olan büyük **`S3-V100-A130`** geçiş grubudur.
   - `%40` (`~459` kayıt) seviyesinde `243` kayıtlık bu tek blok alt kümeye eklendiğinde ya boyut sınırını aşmakta ya da sızıntı oranını `%28`'e düşürmektedir. Bu nedenle `%40` alt kümeleri diğer 28 gruptan oluşmuş ve ortalama sızıntı oranı doğal olarak **`%62,32`** (`%59,34 – %63,87`) seviyesinde gerçekleşmiştir. Bu sınıf dağılımı farkı, `%40` modellerinde hem Sınıf `1` önsel olasılığının ($P(y=1) \approx 0,623$) yüksek hem de Sınıf `0` varyansının ($\sigma_{i,0}^2$) dar kalmasına yol açmaktadır.
2. **10 Rastgele Tohumun Ürettiği Benzersiz Grup Alt Kümesi Sayısı:**
   - `%40` oranında **10 tekrarda 10 benzersiz** grup alt kümesi, `%60` oranında **10 tekrarda 10 benzersiz** grup alt kümesi üretilmiştir.
   - `%80` oranında ise **10 tekrarda 9 benzersiz** grup alt kümesi oluşmuştur: `Tekrar 3 (Tohum 4203)` ve `Tekrar 9 (Tohum 4209)`, `243` kayıtlık `S3-V100-A130` dışındaki kalan **28 grubun tamamını (`905` kayıt)** seçtiği için aynı alt kümeyi paylaşmıştır.
3. **`%40` Oranındaki `Tekrar 9 (Tohum 4209: Accuracy = %93,05, F1 = %89,29)` Sonucunun İncelenmesi ve Neden Genelleme Başarısı Olarak Sunulamayacağı:**
   - `Tekrar 9` (`%40`, `446` kayıt, `14` grup) incelendiğinde, eğitimdeki altı `S20` (`%20` soğutucu verimi) grubundan beşinin ve `S3-V100` gruplarının dışarıda kaldığı görülmüştür.
   - Seçilen bu 14 gruptaki `162` sızıntısız (`Sınıf 0`) döngünün tamamında hacimsel debi (`FS1_ortalama`) neredeyse sabit kaldığı için, modelin öğrendiği **Sınıf `0` `FS1_ortalama` standart sapması $\sigma_{\text{FS1},0} = 0,4289\text{ L/dk}$'dan $\mathbf{0,0572\text{ L/dk}}$'ya (7,5 kat daha dar!) çökmüştür**.
   - Sınıf `0` debi varyansı bu kadar daralınca, doğrulama kümesinde debisi `6,64 L/dk`'nın biraz altına inen tüm sızıntılı döngüler (`S20` ve `S100` grupları dahil `150 / 186` kayıt) Sınıf `0` dağılımından dışlanarak `TP = 150` (`Recall = %80,65, FP = 0`) olarak sınıflandırılmıştır.
   - **Kanıt:** Aynı `Tohum 4209` alt kümesine `%60` (`21` grup) ve `%80` (`28` grup) aşamalarında kalan normal eğitim grupları eklendiğinde $\sigma_{\text{FS1},0}$ gerçek fiziksel genişliğine dönmüş ve aynı tohumun F1-Skoru `%89,29`'dan hemen **`%33,18`'e** (`TP = 37`) düşmüştür. Dolayısıyla bu tekil uç sonuç, **Sınıf `0` çalışma koşulu varyansının eksik örneklenmesinden (under-sampling) kaynaklanan şans eseri bir doğrulama uyumudur** ve gerçek model genelleme başarısı olarak sunulamaz.

---

## Bölüm 13 — Projenin Genel Sınırlamaları

1. **GaussianNB Koşullu Bağımsızlık Varsayımı ve Korelasyonlu Sensörler:** Eğitim kümesinde `PS1_ortalama` – `PS2_ortalama` (`r = 0,9948`) ve `PS1_std` – `EPS1_std` (`r = 0,9990`) arasındaki çok yüksek sınıf içi ve genel korelasyonlar, `GaussianNB`'nin bağımsızlık varsayımını ihlal ederek olasılıkları `0` ve `1` uçlarına itmektedir.
2. **Döngü Özeti Sınırlaması ve Düşük Duyarlılık (`Recall = %41,26`):** 60 saniyelik döngüleri ortalama (veya ortalama + standart sapma) ile özetlemek döngü içi zamansal faz bilgisini gizlemekte; nihai test kümesinde 206 gerçek sızıntının 121'i (`%58,74`) kaçırılmaktadır (`FN = 121`).
3. **Gruplu Veri Ayrımı ve Alt Küme Varyansı:** 48 çalışma koşulu grubunun homojen olmayan boyutları (`S3-V100-A130`: `243` eğitim kaydı) hem küme oranlarını hem de küçük eğitim alt kümelerinde öğrenilen sınıf varyanslarını doğrudan etkilemektedir.
4. **Doğrulama Kümesine Uyum (Validation Overfitting) Riski:** Aşama 8 (12 deney) ve Aşama 9 (31 deney) sonuçları 518 kayıtlık doğrulama kümesi üzerinde elde edilmiş **keşifsel** analizlerdir; çok sayıda deney içinden en yüksek doğrulama F1 değerini seçmek bağımsız test kümesinde aynı artışı garanti etmez.
5. **Endüstriyel Kullanım Sınırı:** Sistem akademik bir dönem projesidir; gerçek bir endüstriyel tesiste doğrudan arıza tespit sistemi olarak doğrulanmamıştır.

---

## Bölüm 14 — Sonuç ve Gelecek Çalışmalar

### 14.1 Projenin Kazanımları
HydroGuard (proje deposu: `HydroGuard-AI`) kapsamında ham endüstriyel sensör verilerinin okunmasından veri sızıntısını önleyen 48 koşul grubu ayrımına (`StratifiedGroupKFold`), `GaussianNB` model eğitiminden doğrulama kümesi üzerinde karar eşiği seçimine (`0,30`), bağımsız nihai test değerlendirmesinden (`%74,95` Doğruluk, `%85,86` Kesinlik) öznitelik mühendisliği (Aşama 8) ve eğitim verisi miktarı (Aşama 9) deneylerine kadar uçtan uca doğrulanmış, **dört aktif sekmeli (`A, B, C ve D`)** sade ve odaklı bir Streamlit uygulaması ile kapsamlı bir akademik dokümantasyon seti oluşturulmuştur.

### 14.2 Gelecek Çalışmalar İçin Öneriler
1. **Döngü İçi Faz Bazlı Zaman Serisi Öznitelikleri:** 60 saniyelik döngünün tamamının tek özeti yerine, valf anahtarlama ve sabit basınç fazlarının ayrı ayrı modellenmesi ve min/maks/eğim/çarpıklık özniteliklerinin araştırılması.
2. **Korelasyon Giderme ve Olasılık Kalibrasyonu:** Korelasyonlu sensör grupları üzerinde dikleştirme (PCA) ve `CalibratedClassifierCV` ile olasılık kalibrasyonu yapılması.
3. **Çok Sınıflı ve Farklı Algoritmalarla Karşılaştırma:** `0: Yok`, `1: Zayıf`, `2: Ciddi` sızıntı seviyelerinin 3 sınıflı olarak incelenmesi ve ağaç/topluluk modelleriyle karşılaştırılması.

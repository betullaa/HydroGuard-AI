# HYDROGUARD — PYTHON KAYNAK KODLARI REHBERİ

Bu rehber, **HydroGuard** (proje klasörü ve deposu: `HydroGuard-AI`) projesindeki **7 ana Python kaynak dosyasının** ve `deneyler/` klasöründeki deneysel analiz betiklerinin görevlerini, içerdiği fonksiyonları, girdi/çıktılarını, diğer dosyalarla bağlantılarını ve gerçek kod bloklarını açıklar. Sunum sırasında kodun herhangi bir satırı sorulduğunda hızlı referans olarak kullanılmak üzere hazırlanmıştır.

---

## 1. Genel Mimari ve Dosya Bağlantı Şeması

Projede veri akışı ve modül bağlantıları şu sırayla çalışır:

1. **`veri_incele.py`** → `veri/ham/*.txt` dosyalarını salt-okunur inceler ve doğrular.
2. **`veri_hazirla.py`** → `veri/ham/*.txt` dosyalarından 6 sensör ortalamasını çıkarır ve **`veri/islenmis/ozellikler.csv`** dosyasını üretir.
3. **`veri_ayrimi_analiz.py`** → `ozellikler.csv` üzerinde gruplu veri ayrımı stratejilerini salt-okunur analiz eder.
4. **`model_egit.py`** → `ozellikler.csv` verisini `StratifiedGroupKFold` ile ayırır, **`veri/islenmis/kume_ayrimi.csv`** dosyasını kaydeder, yalnızca eğitim kümesiyle `GaussianNB` modelini eğitir ve **`modeller/hydroguard_model.joblib`** paketini kaydeder.
5. **`esik_analizi.py`** → Kayıtlı modeli ve doğrulama kümesini (`518` kayıt) yükler, `0,01–0,99` karar eşiği analizini yapar ve Plotly grafik fonksiyonlarını barındırır.
6. **`nihai_test.py`** → `esik_analizi.py` fonksiyonlarını `import` eder, kayıtlı modeli sabit `0,30` eşiğiyle test kümesinde (`539` kayıt) değerlendirir ve **`sonuclar/nihai_test_sonuclari.json`** dosyasını üretir.
7. **`app.py`** → `esik_analizi.py` fonksiyonlarını `import` eder; kayıtlı modeli (`hydroguard_model.joblib`), nihai test sonuçlarını (`nihai_test_sonuclari.json`) ve işlenmiş CSV dosyalarını okuyarak 4 aktif sekmeli (`A, B, C ve D`) **HydroGuard** Streamlit web arayüzünü çalıştırır.

---

## 2. `veri_incele.py` (Aşama 1 — Ham Veri İnceleme Betiği)

- **Dosyanın Görevi:** Ham UCI veri dosyalarının (`PS1.txt`, `PS2.txt`, `FS1.txt`, `EPS1.txt`, `TS1.txt`, `VS1.txt` ve `profile.txt`) boyutlarını, veri türlerini, eksik/sonsuz değer durumunu, sınıf dağılımını, kararlılık bayrağını ve ardışık çalışma koşulu bloklarını salt-okunur olarak kontrol etmek.
- **Kullanılan Temel Kütüphaneler:** `pathlib.Path`, `numpy`, `pandas`.
- **Diğer Dosyalarla Bağlantısı:** `veri/ham/` klasörünü okur; hiçbir dosya oluşturmaz veya değiştirmez.

### Önemli Fonksiyonlar
| Fonksiyon | Aldığı Girdiler | Ürettiği Çıktılar / Görevi |
|---|---|---|
| `sensor_dosyasini_kontrol_et(sensor_adi, olcum, birim, frekans)` | Sensör adı (`"PS1"` vb.), ölçüm türü, birim, frekans (`100`, `10`, `1` Hz) | Dosyayı okur, boyutun `2205 × (frekans*60)` olduğunu, eksik (`NaN`), sonsuz (`inf`) ve negatif değer sayısını sözlük olarak döndürür. |
| `hedefi_ikili_yap(pompa_sizintisi)` | `profile.txt` 3. sütun (`Series`: `0, 1, 2`) | `(pompa_sizintisi > 0).astype(int)` ile ikili hedefi (`0` veya `1`) döndürür. |
| `ardisik_bloklari_ekle(profil)` | `profil` (`DataFrame`) | Koşul sütunlarından herhangi biri bir önceki satırdan farklıysa `.ne(profil.shift()).any(axis=1).cumsum()` ile yeni `blok_no` atar. |
| `kosul_gruplarini_incele(profil, grup_sutunlari, aciklama)` | `profil`, gruplama sütun listesi, açıklama | Seçilen sütunlara göre kaç benzersiz koşul grubu oluştuğunu ve grupların saf/karışık sınıf yapısını raporlar. |

### Gerçek Kod Alıntısı (`veri_incele.py`)
```python
def ardisik_bloklari_ekle(profil):
    # Koşul sütunlarından herhangi biri bir önceki döngüden farklıysa yeni blok başlar
    kosul_degisti = profil[KOSUL_SUTUNLARI].ne(profil[KOSUL_SUTUNLARI].shift()).any(axis=1)
    profil["blok_no"] = kosul_degisti.cumsum()
    return profil
```

---

## 3. `veri_hazirla.py` (Aşama 2 — Öznitelik Çıkarımı ve CSV Kayıt Betiği)

- **Dosyanın Görevi:** Altı ham sensör dosyasından her çalışma döngüsü için 60 saniyelik aritmetik ortalamayı hesaplamak, ikili `sizinti` hedefini ve `grup_kimligi` sütununu oluşturmak, bağımsız matematiksel doğrulama yapmak ve tabloyu `veri/islenmis/ozellikler.csv` (`2.205 satır × 14 sütun`) olarak kaydetmek.
- **Kullanılan Temel Kütüphaneler:** `math`, `itertools.islice`, `pathlib.Path`, `numpy`, `pandas`.
- **Diğer Dosyalarla Bağlantısı:** `veri/ham/` klasörünü okur ve sonraki tüm aşamaların kullandığı `veri/islenmis/ozellikler.csv` dosyasını üretir.

### Önemli Fonksiyonlar
| Fonksiyon | Aldığı Girdiler | Ürettiği Çıktılar / Görevi |
|---|---|---|
| `sensor_ortalamasini_hesapla(sensor_adi, beklenen_olcum_sayisi)` | Sensör adı, beklenen sütun sayısı (`6000`, `600`, `60`) | Ham matrisi okur, boyutu `assert` ile doğrular ve `ham_veri.mean(axis=1)` ile 2.205 döngü ortalamasını döndürür. |
| `grup_kimligi_olustur(profil)` | `profil` (`DataFrame`) | Hedef etiketi katmadan `"S" + sogutucu + "-V" + valf + "-A" + akumulator` biçiminde 48 koşul grubunu üretir. |
| `veriyi_hazirla()` | Yok | 6 sensör ortalamasını, `sizinti` hedefini ve metaverileri birleştirip `2205 × 14` boyutlu `DataFrame` döndürür. |
| `ham_satir_ortalamasi(sensor_adi, dongu_no)` | Sensör adı, döngü indeksi | `pandas` kullanmadan `math.fsum` ile ilgili satırın ortalamasını bağımsız hesaplar (`< 1e-9` fark kontrolü için). |

### Gerçek Kod Alıntısı (`veri_hazirla.py`)
```python
def sensor_ortalamasini_hesapla(sensor_adi, beklenen_olcum_sayisi):
    # Dosya okunur, her satırın (döngünün) ortalaması alınır; ham matris fonksiyon bitince bellekten silinir
    ham_veri = pd.read_csv(HAM_VERI_KLASORU / f"{sensor_adi}.txt", sep="\t", header=None)
    assert ham_veri.shape == (BEKLENEN_DONGU_SAYISI, beklenen_olcum_sayisi), \
        f"{sensor_adi} boyutu beklenmedik: {ham_veri.shape}"
    return ham_veri.mean(axis=1)

def grup_kimligi_olustur(profil):
    # Grup yalnızca çalışma koşullarından oluşur; pompa sızıntısı ve kararlılık bayrağı dahil değildir
    return ("S" + profil["sogutucu"].astype(str)
            + "-V" + profil["valf"].astype(str)
            + "-A" + profil["akumulator"].astype(str))
```

---

## 4. `veri_ayrimi_analiz.py` (Aşama 3A — Veri Ayrımı Stratejisi Analiz Betiği)

- **Dosyanın Görevi:** `ozellikler.csv` üzerinde 48 çalışma koşulu grubuna dayalı (`grup_kimligi`) ve ardışık bloklara dayalı (`ardisik_blok_3kosul`, `ardisik_blok_4kosul`) iki aşamalı `StratifiedGroupKFold` ayrımlarını karşılaştırmak ve grup/koşul kesişimlerini kontrol etmek.
- **Kullanılan Temel Kütüphaneler:** `numpy`, `pandas`, `sklearn.model_selection.StratifiedGroupKFold`.
- **Diğer Dosyalarla Bağlantısı:** `veri/islenmis/ozellikler.csv` dosyasını salt-okunur inceler.

### Önemli Fonksiyonlar
| Fonksiyon | Aldığı Girdiler | Ürettiği Çıktılar / Görevi |
|---|---|---|
| `iki_asamali_gruplu_ayir(tablo, grup_sutunu, tohum=42)` | Veri tablosu, grup sütun adı, rastgele tohum (`42`) | Önce 5 katmanlı `StratifiedGroupKFold` ile Test kümesini, ardından kalan veride 4 katmanlı `StratifiedGroupKFold` ile Eğitim ve Doğrulama indekslerini döndürür. |
| `ayrim_butunlugunu_dogrula(...)` | Tablo ve üç kümenin indeksleri | Döngü ve grup kesişiminin `0` olduğunu `assert` ile doğrular. |

---

## 5. `model_egit.py` (Aşama 3B — Model Eğitimi ve Kayıt Betiği)

- **Dosyanın Görevi:** Onaylanan 48 koşul grubu ayrımını (`1.148` eğitim / `518` doğrulama / `539` test) doğrulayıp `veri/islenmis/kume_ayrimi.csv` dosyasına kaydetmek; **yalnızca 1.148 eğitim kaydı ve 6 sayısal öznitelik** ile `GaussianNB` modelini eğitmek; doğrulama kümesinde varsayılan `0,50` eşik performansını raporlamak ve modeli `modeller/hydroguard_model.joblib` olarak kaydetmek.
- **Kullanılan Temel Kütüphaneler:** `joblib`, `numpy`, `pandas`, `sklearn.naive_bayes.GaussianNB`, `sklearn.model_selection.StratifiedGroupKFold`, `sklearn.metrics`.
- **Diğer Dosyalarla Bağlantısı:** `ozellikler.csv`'yi okur; `kume_ayrimi.csv` ve `hydroguard_model.joblib` dosyalarını üretir.

### Önemli Fonksiyonlar
| Fonksiyon | Aldığı Girdiler | Ürettiği Çıktılar / Görevi |
|---|---|---|
| `veriyi_ayir_ve_dogrula(tablo)` | `ozellikler.csv` tablosu | `1148 / 518 / 539` ayrımını yapar, `BEKLENEN_AYRIM` ile `assert` kontrolü yapar, `kume_ayrimi.csv` dosyasını yazar ve küme indekslerini döndürür. |
| `modeli_egit(egitim_verisi, egitim_hedef)` | `egitim_verisi` (`1148 × 6`), `egitim_hedef` (`1148,`) | `GaussianNB()` modelini `fit()` ile eğitir, öğrenilen `theta_` ve `var_` parametrelerini yazdırır ve modeli döndürür. |
| `dogrulama_degerlendir(model, dogrulama_tablosu)` | Eğitilmiş model, `dogrulama_tablosu` (`518` satır) | `predict_proba` ile olasılıkları hesaplar, `0.50` eşiğinde doğrulama metriklerini yazdırır. |
| `modeli_kaydet_ve_dogrula(...)` | Model, eğitim tablosu, indeksler, doğrulama çıktıları | Eğitim kümesi `min, max, median` istatistikleriyle birlikte modeli `hydroguard_model.joblib` dosyasına kaydeder ve geri yükleyerek birebir aynı tahmini verdiğini doğrular. |

### Gerçek Kod Alıntısı (`model_egit.py`)
```python
def modeli_egit(egitim_verisi, egitim_hedef):
    # Modele yalnızca 6 özniteliğin ve beklenen sırayla verildiğini doğrula
    assert egitim_verisi.shape == (1148, 6)
    assert list(egitim_verisi.columns) == MODEL_GIRDILERI

    # Varsayılan parametrelerle GaussianNB (priors=None, var_smoothing=1e-9)
    model = GaussianNB()
    model.fit(egitim_verisi, egitim_hedef)
    return model
```

---

## 6. `esik_analizi.py` (Aşama 4 — Karar Eşiği Analizi ve Ortak Grafik Modülü)

- **Dosyanın Görevi:** Kaydedilmiş `GaussianNB` modelini yalnızca **518 kayıtlık Doğrulama kümesi** üzerinde farklı karar eşiklerinde (`0,01–0,99`) değerlendirmek ve hem komut satırında hem de `app.py` ile `nihai_test.py` içinde ortak kullanılan olasılık, metrik ve Plotly grafik fonksiyonlarını sağlamak.
- **Kullanılan Temel Kütüphaneler:** `joblib`, `numpy`, `pandas`, `plotly.graph_objects`, `sklearn.metrics`.
- **Diğer Dosyalarla Bağlantısı:** `nihai_test.py` ve `app.py` tarafından doğrudan `import` edilen temel analiz modülüdür.

### Önemli Fonksiyonlar
| Fonksiyon | Aldığı Girdiler | Ürettiği Çıktılar / Görevi |
|---|---|---|
| `dogrulama_verisini_ve_modeli_yukle()` | Yok | `hydroguard_model.joblib`, `ozellikler.csv` ve `kume_ayrimi.csv` dosyalarını yükler; yalnızca `kume == "dogrulama"` olan 518 kaydı döndürür. |
| `sinif_olasiliklarini_hesapla(model, ozellik_tablosu)` | `GaussianNB` modeli, 6 sütunlu `DataFrame` | `model.classes_ == [0, 1]` sırasını, olasılıkların sonlu olduğunu ve satır toplamlarının `1.0` olduğunu `assert` ile doğrulayarak `predict_proba()` matrisini döndürür. |
| `esige_gore_performans_hesapla(gercek_hedef, sizinti_olasiligi, esik)` | Gerçek etiket dizisi, `P(1)` olasılık dizisi, karar eşiği (`float`) | `(sizinti_olasiligi >= esik).astype(int)` kuralıyla `accuracy, precision, recall, f1, tp, tn, fp, fn` sözlüğünü döndürür. |
| `coklu_esik_tablosu_olustur(gercek_hedef, sizinti_olasiligi, esik_listesi)` | Gerçek etiketler, `P(1)` dizisi, eşik listesi | Listedeki tüm eşikler için performans metriklerini içeren `DataFrame` döndürür. |
| `esik_metrik_grafigi_olustur(esik_tablosu, secili_esik)` | Eşik tablosu, seçili eşik | 4 performans metriğinin (`Accuracy, Precision, Recall, F1-Score`) eşiğe göre değişimini ve seçili eşik dikey çizgisini içeren Plotly `go.Figure` döndürür. |
| `esik_karmasiklik_grafigi_olustur(esik_tablosu, secili_esik)` | Eşik tablosu, seçili eşik | `TP, TN, FP, FN` sayılarının eşiğe göre değişimini gösteren Plotly `go.Figure` döndürür. |
| `karmasiklik_matrisi_grafigi_olustur(tn, fp, fn, tp, esik)` | `tn, fp, fn, tp` tamsayıları, eşik | 2×2 Türkçe etiketli Confusion Matrix ısı haritasını (`go.Heatmap`) döndürür. |

### Gerçek Kod Alıntısı (`esik_analizi.py`)
```python
def sinif_olasiliklarini_hesapla(model, ozellik_tablosu):
    # Pozitif sınıfın (1 = sızıntı var) ikinci sütunda olduğu classes_ ile doğrulanır
    assert list(model.classes_) == [0, 1], f"Beklenmeyen sınıf sırası: {model.classes_}"
    olasiliklar = model.predict_proba(ozellik_tablosu)

    assert np.isfinite(olasiliklar).all(), "Olasılıklar arasında geçersiz/sonsuz değer var!"
    assert np.allclose(olasiliklar.sum(axis=1), 1.0), "Sınıf olasılıklarının toplamı 1.0 değil!"
    return olasiliklar

def esige_gore_performans_hesapla(gercek_hedef, sizinti_olasiligi, esik):
    # Sızıntı olasılığı eşikten büyük veya eşitse pozitif (1 = sızıntı var) tahmin edilir
    tahminler = (sizinti_olasiligi >= esik).astype(int)
    karmasiklik = confusion_matrix(gercek_hedef, tahminler, labels=[0, 1])
    tn, fp, fn, tp = (int(x) for x in karmasiklik.ravel())
```

---

## 7. `nihai_test.py` (Aşama 4B — Nihai Test Değerlendirme ve JSON Kayıt Betiği)

- **Dosyanın Görevi:** Doğrulama aşamasında belirlenen **`0,30` sabit karar eşiği** ile kayıtlı `GaussianNB` modelini **539 kayıtlık bağımsız Test kümesi** üzerinde değerlendirmek, kararlılık bayrağı alt gruplarını incelemek ve sonuçları `sonuclar/nihai_test_sonuclari.json` dosyasına kaydetmek.
- **Kullanılan Temel Kütüphaneler:** `json`, `datetime`, `joblib`, `pandas`, `esik_analizi` (`esige_gore_performans_hesapla`, `sinif_olasiliklarini_hesapla`).
- **Diğer Dosyalarla Bağlantısı:** `esik_analizi.py` fonksiyonlarını kullanır ve `app.py` Bölüm B'nin okuduğu `sonuclar/nihai_test_sonuclari.json` dosyasını üretir.

### Önemli Fonksiyonlar
| Fonksiyon | Aldığı Girdiler | Ürettiği Çıktılar / Görevi |
|---|---|---|
| `test_verisini_ve_modeli_dogrula()` | Yok | Test kümesinin 539 kayıt (`333` yok, `206` var, `10` grup) olduğunu ve Eğitim/Doğrulama kümeleriyle kesişiminin `0` olduğunu doğrular. |
| `test_performansini_hesapla(...)` | Model, öznitelik sırası, test ve doğrulama tabloları | Sabit `NIHAI_ESIK = 0.30` ile nihai test metriklerini (`%74,95 / %85,86 / %41,26 / %55,74`) hesaplar. |
| `sonuclari_kaydet(...)` | Hesaplanan test ve doğrulama sonuç sözlükleri | Sonuçları UTF-8 kodlamasıyla `sonuclar/nihai_test_sonuclari.json` dosyasına yazar ve geri okuyarak doğrular. |

---

## 8. `app.py` (Dört Aktif Sekmeli HydroGuard Streamlit Web Arayüzü: A, B, C ve D)

- **Dosyanın Görevi:** HydroGuard projesinin sadeleştirilmiş son kullanıcı ve üniversite sunum arayüzünü sağlamak. Model eğitmez; önceden eğitilmiş modeli ve kaydedilmiş veri/sonuç dosyalarını önbelleğe alarak 4 aktif etkileşimli sekme (`Bölüm A, B, C ve D`) sunar.
- **Kullanılan Temel Kütüphaneler:** `json`, `pathlib.Path`, `joblib`, `numpy`, `pandas`, `plotly.graph_objects`, `streamlit`, `esik_analizi`.

### Önemli Fonksiyonlar
| Fonksiyon | Satır Aralığı | Aldığı Girdiler | Ürettiği Çıktılar / Görevi |
|---|---|---|---|
| `sayfa_tasarimini_uygula()` | `95–177` | Yok | Koyu lacivert (`#0F172A`), turkuaz (`#06B6D4`) ve kehribar (`#F59E0B`) kurumsal kart ve rozet CSS stillerini uygular. |
| `modeli_yukle(model_yolu_str)` | `180–186` | Model dosya yolu (`str`) | `@st.cache_resource` ile `hydroguard_model.joblib` paketini belleğe tek sefer yükler. |
| `test_sonuclarini_yukle(sonuc_yolu_str)` | `189–195` | JSON dosya yolu (`str`) | `@st.cache_data` ile `nihai_test_sonuclari.json` dosyasını okur. |
| `dogrulama_analiz_verisini_hazirla()` | `198–215` | Yok | `@st.cache_data` ile 518 doğrulama kaydının olasılıklarını ve `0,01–0,99` (99 eşikli) performans tablosunu tek sefer hazırlar. |
| `test_orneklerini_yukle()` | `218–249` | Yok | `@st.cache_data` ile yalnızca 539 test kaydını `dongu_no` sırasıyla yükler ve eğitim/doğrulama ile kesişimin `0` olduğunu doğrular. |
| `kenar_cubugunu_olustur()` | `260–283` | Yok | Sol kenar çubuğundaki `HydroGuard` başlığını ve `key="ortak_karar_esigi"` (`0,01–0,99`, varsayılan `0,30`) kaydırıcısını oluşturur. |
| `olasilik_grafigi_olustur(olasilik_yok, olasilik_var, secili_esik)` | `286–310` | Sınıf olasılıkları ve karar eşiği | Bölüm A ve Bölüm D'de kullanılan yatay Plotly olasılık çubuk grafiğini ve eşik çizgisini oluşturur. |
| `tahmin_yap(model, ozellik_sirasi, sensor_degerleri)` | `313–321` | Model, 6 öznitelik sırası, sensör sözlüğü | Girdilerin sonlu olduğunu doğrular, `ozellik_sirasi` sütunlarıyla 1 satırlık `DataFrame` oluşturup `(olasilik_yok, olasilik_var)` döndürür. |
| `bolum_a_tahmin_paneli(model_paketi, secili_esik)` | `324–434` | Model paketi, ortak karar eşiği | 2×3 sensör giriş alanlarını, aralık dışı uyarılarını, tahmin butonunu, sınıf karar kartını ve olasılık grafiğini oluşturur. |
| `performans_kartlari(metrikler)` | `437–474` | Performans metrikleri sözlüğü | Bölüm B ve Bölüm C'de kullanılan 4 performans kartını (`Accuracy`, `Precision`, `Recall`, `F1-Score`) çizer. |
| `bolum_b_nihai_performans(test_sonuclari)` | `477–517` | Nihai test JSON sözlüğü | 539 test kaydının sabit `0,30` eşiğindeki 4 metrik kartını, Confusion Matrix ısı haritasını ve özet tablosunu gösterir. |
| `bolum_c_esik_analizi(dogrulama_paketi, secili_esik)` | `520–589` | Doğrulama paketi, ortak karar eşiği | 518 doğrulama kaydı üzerinde seçili eşiğe göre güncellenen 4 metrik kartını, eşik–performans grafiğini, dinamik Confusion Matrix'i ve hata dağılımı grafiğini çizer. |
| `tahmin_turunu_belirle(gercek_durum, tahmin_edilen_durum)` | `599–626` | Gerçek etiket ve tahmin etiketi | Tekil test kaydı için `TN`, `TP`, `FP` veya `FN` sonucunu ve kısa açıklamasını belirler. |
| `ornek_kayit_analizi(model, ozellik_sirasi, satir_serisi, sabit_esik=0.30)` | `629–661` | Model, öznitelik sırası, seçilen test satırı, sabit `0.30` eşiği | Seçilen test döngüsünün yalnızca 6 sensör değerini modele verir, sabit `0,30` eşiğinde tahmini ve `TN / TP / FP / FN` sonucunu döndürür. |
| `bolum_e_ornek_analizi(model_paketi, test_ornek_paketi, sabit_esik=0.30)` | `664–778` | Model paketi, test örnek paketi, sabit `0.30` eşiği | Arayüzde **`D. Örnek Kayıt Analizi`** sekmesini, döngü seçimini, 6 salt-okunur sensör kartını, Gerçek Durum vs Model Tahmini kartlarını, `TN/TP/FP/FN` açıklamasını ve olasılık grafiğini oluşturur (fonksiyon adı geriye dönük uyumluluk için `bolum_e_ornek_analizi` olarak korunmuştur). |
| `main()` | `781–839` | Yok | `HydroGuard` sayfa başlığını uygular, modeli ve veri paketlerini yükler, 4 aktif sekmeyi (`A, B, C, D`) oluşturur ve ilgili bölüm fonksiyonlarını çağırır. |

### Gerçek Kod Alıntısı (`app.py` — Tekil Tahmin)
```python
def tahmin_yap(model, ozellik_sirasi, sensor_degerleri):
    # Girilen değerlerin sayısal ve sonlu olduğu doğrulanır; sütun sırası modele birebir uyar
    girdi_dizisi = [float(sensor_degerleri[ozellik]) for ozellik in ozellik_sirasi]
    if not np.isfinite(girdi_dizisi).all():
        raise ValueError("Sensör değerlerinin tamamı sonlu sayısal değer olmalıdır.")

    girdi_tablosu = pd.DataFrame([girdi_dizisi], columns=ozellik_sirasi)
    olasiliklar = sinif_olasiliklarini_hesapla(model, girdi_tablosu)
    return float(olasiliklar[0, 0]), float(olasiliklar[0, 1])
```

---

## 9. Aşama 8 ve Aşama 9 Deneysel Analiz Dosyaları (`deneyler/` Klasörü — Çevrimdışı Deney Kayıtları)

Canlı Streamlit arayüzü (`app.py`) dört ana sekmeden (`A, B, C ve D`) oluşacak şekilde sadeleştirilmiştir; ancak geçmişte gerçekleştirdiğimiz **Öznitelik Mühendisliği (Aşama 8)** ve **Eğitim Verisi Miktarı (Aşama 9)** deneylerinin Python betikleri ve sonuç dosyaları `deneyler/` klasöründe korunmaktadır. Sunumda hocanız bu deneylerin hangi kodlarla üretildiğini sorduğunda aşağıdaki 4 dosyayı ve satır numaralarını gösterebilirsiniz:

### 9.1 `deneyler/oznitelik_secimi.py` (Aşama 8A — Feature Selection)
- **Veri Nereden Okunur?** `egitim_ve_dogrulama_yukle()` (satır `46–59`): `veri/islenmis/ozellikler.csv` ve `veri/islenmis/kume_ayrimi.csv` dosyalarından yalnızca `kume == "egitim"` (`1.148` kayıt) ve `kume == "dogrulama"` (`518` kayıt) satırlarını okur.
- **Korelasyon ve ANOVA F-Skoru Nerede Hesaplanır?**
  - `egitim_korelasyonlarini_incele(egitim_df)` (satır `62–100`): Yalnızca 1.148 eğitim kaydında genel korelasyonu (`egitim_df[ALTI_ORTALAMA].corr()`) ve sınıf içi korelasyonları (`HEDEF == 0` ve `HEDEF == 1` için ayrı ayrı `.corr()`) hesaplar.
  - `anova_f_skorlarini_hesapla(egitim_df)` (satır `103–124`): `f_classif(egitim_df[ALTI_ORTALAMA], egitim_df[HEDEF])` ile ANOVA F-Skorlarını hesaplar.
- **Model Nerede Eğitilir ve Performans Nerede Hesaplanır?**
  - `deneysel_gnb_degerlendir(...)` (satır `127–156`): `model = GaussianNB()` nesnesini yalnızca `egitim_df[secili_oznitelikler]` üzerinde `.fit()` eder; `dogrulama_df[secili_oznitelikler]` üzerinde `sinif_olasiliklarini_hesapla()` ve `esige_gore_performans_hesapla(..., esik=0.30)` ile doğrulama metriklerini hesaplar.
- **Sunumda Gösterilecek Kritik Satırlar:** Satır `105` (`f_classif` çağrısı), satır `129–134` (`GaussianNB.fit` ve doğrulama değerlendirmesi) ve satır `180–193` (`SelectKBest` döngüsü: `k = 2, 3, 4, 5`).

### 9.2 `deneyler/oznitelik_cikarimi.py` (Aşama 8B — Feature Extraction)
- **Veri Nereden Okunur ve Standart Sapma Nasıl Hesaplanır?**
  - `sensor_ortalama_ve_std_hesapla(sensor_adi, beklenen_sutun)` (satır `41–51`): `veri/ham/{sensor_adi}.txt` dosyasını okur, `ham_matris.mean(axis=1)` ve **`ham_matris.std(axis=1, ddof=1)`** ile 2.205 döngünün örneklem standart sapmasını hesaplar.
  - `on_iki_oznitelikli_tabloyu_olustur()` (satır `54–113`): 6 ortalama + 6 standart sapma = 12 öznitelikli tabloyu doğrular ve `deneyler/sonuclar/deneysel_ozellikler_12.csv` dosyasına kaydeder (mevcut `ozellikler.csv` dosyasına dokunmaz).
- **Sunumda Gösterilecek Kritik Satırlar:** Satır `49–50` (`mean(axis=1)` ve `std(axis=1, ddof=1)` hesabı) ve satır `121` (`12` öznitelik üzerinde `f_classif` ile `VS1_std` F-Skorunun hesaplanması).

### 9.3 `deneyler/deneysel_karsilastirma.py` (Aşama 8C — 12 Deneyin Birleşik Karşılaştırması)
- **Görev ve İşleyiş:** `oznitelik_secimi.py` (6 deney) ve `oznitelik_cikarimi_deneylerini_calistir()` (satır `47–115`: `12 Öznitelik`, `Yalnızca 6 Std`, `PS2 Hariç 10 Öznitelik` ve `SelectKBest k=4, 6, 8` olmak üzere 6 deney) sonuçlarını birleştirerek toplam **12 deneyi** `deneyler/sonuclar/karsilastirma_sonuclari.json` dosyasına kaydeder.
- **Sunumda Gösterilecek Kritik Satırlar:** Satır `76–84` (`PS2` sensörüne ait `PS2_ortalama` ve `PS2_std` çıkarılarak 10 öznitelikli modelin oluşturulması ve `%77,41 Accuracy / %54,12 F1 / FP=0` sonucunun üretilmesi).

### 9.4 `deneyler/egitim_miktari_analizi.py` (Aşama 9 — Eğitim Verisi Miktarı Analizi: 31 Deney)
- **Veri Nereden Okunur ve Yalıtım Nasıl Doğrulanır?**
  - `verileri_ve_yalitimi_dogrula()` (satır `53–72`): `ozellikler.csv` ve `kume_ayrimi.csv` üzerinden 1.148 eğitim (`29` grup), 518 doğrulama (`9` grup) ve 539 test (`10` grup) ayrımını ve sıfır grup kesişimini `assert` ile doğrular; yalnızca `egitim_df` ve `dogrulama_df` tablolarını döndürür (Test kümesi kullanılmaz).
- **İç İçe Büyüyen Alt Kümeler Nasıl Oluşturulur?**
  - `ic_ice_egitim_alt_kumeleri_olustur(egitim_df, tohum)` (satır `75–133`): `TEKRAR_TOHUMLARI = [4201..4210]` içindeki her tohum için 29 eğitim koşul grubunu bölmeden, sınıf oranını (`%51,57`) gözeten pencere seçimiyle `%40 ⊂ %60 ⊂ %80 ⊂ %100` iç içe grup listelerini üretir ve satır `131`'de `assert set(alt_kumeler[40]) < set(alt_kumeler[60]) < set(alt_kumeler[80]) < set(alt_kumeler[100])` ile doğrular.
- **Model Nerede Eğitilir ve Performans Nerede Hesaplanır?**
  - `alt_kumede_model_egit_ve_degerlendir(...)` (satır `136–175`): Seçilen eğitim alt kümesinde `GaussianNB().fit(alt_egitim[ALTI_ORTALAMA], alt_egitim[HEDEF])` ile modeli eğitir ve sabit 518 doğrulama kaydında (`KARAR_ESIGI = 0.30`) `Accuracy, Precision, Recall, F1, TP, TN, FP, FN` değerlerini hesaplar.
  - `deneyleri_calistir_ve_ozetle(...)` (satır `178–235`): 31 deneyin tamamını çalıştırır, her oran için `Ortalama, Standart Sapma (ddof=1), Minimum, Maksimum` istatistiklerini hesaplar ve `egitim_miktari_sonuclari.json` dosyasına kaydeder.
- **Sunumda Gösterilecek Kritik Satırlar:** Satır `131` (iç içe alt küme `assert` doğrulaması), satır `146–151` (`GaussianNB` eğitimi ve `0,30` eşiğinde doğrulama hesabı) ve satır `178–235` (31 deneyin `Ortalama ± Standart Sapma (ddof=1)` özet istatistiklerinin hesaplanıp JSON olarak kaydedilmesi).

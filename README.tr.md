<div align="center">

# HydroGuard-AI

**Gaussian Naive Bayes Tabanlı Hidrolik Pompa İç Sızıntı Tahmin ve Analiz Sistemi**

[![English](https://img.shields.io/badge/Language-English-1f6feb?style=for-the-badge)](README.md)
[![Türkçe](https://img.shields.io/badge/Dil-T%C3%BCrk%C3%A7e-e11d48?style=for-the-badge)](README.tr.md)

[![Durum](https://img.shields.io/badge/Durum-Akademik%20Proje%20(Tamamland%C4%B1)-10b981?style=flat-square)]()
[![Python](https://img.shields.io/badge/Python-3.13+-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9.1-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.67.0-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Plotly](https://img.shields.io/badge/Plotly-7.1.0-3F4F75?style=flat-square&logo=plotly&logoColor=white)](https://plotly.com/)

</div>

---

## Proje Hakkında

**HydroGuard-AI**, Bilgisayar Mühendisliği Makine Öğrenmesi dersi kapsamında geliştirilmiş; hidrolik test düzeneğinden alınan çoklu sensör döngü ortalamalarını kullanarak ana pompadaki iç sızıntıyı (`Sızıntı Yok` / `Sızıntı Var`) **Gaussian Naive Bayes (`GaussianNB`)** algoritmasıyla sınıflandıran ve analiz sonuçlarını etkileşimli bir **Streamlit** web arayüzünde sunan bir makine öğrenmesi projesidir.

> **Akademik Kapsam Notu:** Bu sistem eğitim ve akademik değerlendirme amacıyla geliştirilmiştir; sahada doğrulanmış bir endüstriyel kestirimci bakım ürünü değildir. Basınç sensörleri (`PS1`, `PS2`) arasındaki yüksek korelasyon nedeniyle `GaussianNB` çıktıları kesin fiziksel arıza olasılığı olarak değil, karar skoru olarak yorumlanmalıdır.

---

## Projenin Amacı ve Çözülen Problem

Endüstriyel hidrolik pompalarda iç aşınma kaynaklı sıvı kaçakları dışarıdan gözle görülemez; erken tespit için basınç, debi, motor gücü, yağ sıcaklığı ve titreşim sensörlerinin birlikte analiz edilmesi gerekir.

Hidrolik durum izleme veri setlerinde sık karşılaşılan **veri sızıntısı (data leakage)** problemi, aynı çalışma koşulundaki ardışık döngülerin rastgele ayrım ile hem eğitim hem test kümesine düşmesinden kaynaklanır. HydroGuard-AI bu sorunu şu yöntemlerle çözer:
- 2.205 çalışma döngüsünü **48 benzersiz çalışma koşulu grubuna** (soğutucu + valf + akümülatör durumu) ayırarak iki aşamalı **`StratifiedGroupKFold` (`random_state=42`)** uygular; hiçbir çalışma koşulu eğitim, doğrulama ve test arasında paylaşılmaz.
- Karar eşiğini (`0,30`) yalnızca **Doğrulama kümesinde** optimize ederek bağımsız Test kümesini tek seferde değerlendirir.
- **Öznitelik seçimi (ANOVA F-skoru)**, **öznitelik çıkarımı (döngü standart sapmaları)** ve **eğitim verisi miktarı** deneylerini kilitli Test kümesine dokunmadan gerçekleştirir.

---

## Temel Özellikler

- **Veri Sızıntısız Bölünme:** 48 çalışma koşulu grubu üzerinden iki aşamalı `StratifiedGroupKFold` (`1.148` Eğitim / `518` Doğrulama / `539` Test).
- **Yorumlanabilir GaussianNB Modeli:** 60 saniyelik 6 fiziksel sensör ortalaması (`PS1`, `PS2`, `FS1`, `EPS1`, `TS1`, `VS1`) üzerinde eğitilmiş, `joblib` paketiyle saklanan model.
- **Karar Eşiği Optimizasyonu:** Doğrulama kümesinde `0,01–0,99` taramasıyla varsayılan `0,50` eşiğine kıyasla sızıntı yakalama oranını (Recall) artıran `0,30` karar eşiği.
- **Etkileşimli Streamlit Arayüzü (`app.py`):** Dört aktif analiz sekmesi:
  - **A. Makine Sızıntı Tahmini:** Eğitim medyanı varsayılanlarıyla manuel sensör girişi ve anlık olasılık tahmini.
  - **B. Nihai Model Performansı:** Kilitli Test kümesi (`n = 539`, eşik `0,30`) metrikleri ve karmaşıklık matrisi.
  - **C. İnteraktif Karar Eşiği Analizi:** Doğrulama kümesi (`n = 518`) üzerinde `0,01–0,99` dinamik eşik kaydırıcısı.
  - **D. Örnek Kayıt Analizi:** Tekil Test döngüsü (`n = 539`) gerçek etiket ve tahmin karşılaştırması.
- **Kontrollü Deney Hattı (`deneyler/`):** ANOVA öznitelik sıralaması, 6 vs. 12 öznitelik (ortalama + standart sapma) karşılaştırması ve iç içe büyüyen eğitim miktarı (`%40`, `%60`, `%80`, `%100`) analizi.

---

## Kullanılan Teknolojiler

| Bileşen | Kütüphaneler ve Sürümler |
|---|---|
| **Veri İşleme** | `pandas==3.1.1`, `numpy==2.5.5` |
| **Makine Öğrenmesi** | `scikit-learn==1.9.1` (`GaussianNB`, `StratifiedGroupKFold`), `joblib==1.6.0` |
| **Web Arayüzü ve Görselleştirme** | `streamlit==1.67.0`, `plotly==7.1.0` |

---

## Sistem Mimarisi

```mermaid
flowchart LR
    RAW[UCI Veri Seti #447\nHam 100Hz / 10Hz / 1Hz Dosyaları] --> PREP[veri_hazirla.py\n60sn Döngü Ortalamaları]
    PREP --> CSV[veri/islenmis/ozellikler.csv\n2.205 Döngü x 6 Öznitelik]
    CSV --> SPLIT[model_egit.py\nStratifiedGroupKFold\n48 Çalışma Koşulu Grubu]
    SPLIT -->|1.148 Eğitim| GNB[GaussianNB Modeli\nmodeller/hydroguard_model.joblib]
    SPLIT -->|518 Doğrulama| THR[esik_analizi.py\nEşik Taraması 0,01-0,99\nKilitli Eşik = 0,30]
    GNB --> TEST[nihai_test.py\n539 Bağımsız Test Döngüsü]
    THR --> TEST
    TEST --> JSON[sonuclar/nihai_test_sonuclari.json]
    GNB --> APP[Streamlit Web Uygulaması\napp.py]
    JSON --> APP
```

---

## Proje Klasör Yapısı

```text
HydroGuard-AI/
├── app.py                         # Etkileşimli 4 sekmeli Streamlit web arayüzü
├── HydroGuard_Baslat.bat          # Windows hızlı başlatıcı (.venv Streamlit)
├── veri_incele.py                 # Keşifsel sensör ve koşul grubu analizi
├── veri_hazirla.py                # 60 saniyelik döngü ortalaması çıkarımı
├── veri_ayrimi_analiz.py          # Grup bölünmesi ve veri sızıntısı doğrulaması
├── model_egit.py                  # StratifiedGroupKFold ayrımı ve GaussianNB eğitimi
├── esik_analizi.py                # Doğrulama kümesi karar eşiği analizi (0,01–0,99)
├── nihai_test.py                  # Bağımsız Test kümesi nihai değerlendirmesi (eşik 0,30)
├── modeller/
│   └── hydroguard_model.joblib    # Kaydedilmiş GaussianNB modeli ve meta veriler
├── sonuclar/
│   └── nihai_test_sonuclari.json  # Kilitli Test ve Doğrulama sonuçları
├── veri/
│   └── islenmis/                  # İşlenmiş döngü öznitelikleri ve küme ayrımı (CSV)
├── deneyler/                      # Öznitelik seçimi, çıkarımı ve eğitim miktarı deneyleri
├── dokumantasyon/                 # Akademik rapor, kod rehberi ve teknik notlar
├── requirements.txt
├── .gitignore
├── README.md
└── README.tr.md
```

> **Veri Seti Lisansı ve Paylaşım:** Ham UCI veri seti (`veri/ham/`, ~530 MB) `.gitignore` ile depo dışında tutulmuştur ve aşağıdaki resmî UCI bağlantısından doğrudan indirilebilir.

---

## Veri Seti ve Sensör Öznitelikleri

- **Veri Seti:** *Condition Monitoring of Hydraulic Systems* — [UCI Machine Learning Repository (#447)](https://archive.ics.uci.edu/dataset/447/condition+monitoring+of+hydraulic+systems) (ZeMA gGmbH, Helwig, Pignanelli ve Schütze, 2015).
- **Kayıt Sayısı:** Eksik (`NaN`) değer içermeyen **2.205** adet 60 saniyelik çalışma döngüsü.
- **İkili Hedef (`sizinti`):**
  - `0` (Sızıntı Yok): `1.221` döngü (`%55,37`)
  - `1` (Sızıntı Var — zayıf ve ciddi sızıntı birleşimi): `984` döngü (`%44,63`)

| Sıra | Öznitelik | Ham Dosya | Fiziksel Büyüklük | Birim | Örnekleme Sıklığı |
|---:|---|---|---|---|---:|
| 1 | `PS1_ortalama` | `PS1.txt` | Ana pompa çıkış hattı basıncı | `bar` | `100 Hz` |
| 2 | `PS2_ortalama` | `PS2.txt` | İkinci basınç noktası | `bar` | `100 Hz` |
| 3 | `FS1_ortalama` | `FS1.txt` | Hacimsel akış debisi | `L/dk` | `10 Hz` |
| 4 | `EPS1_ortalama` | `EPS1.txt` | Elektrik motoru güç tüketimi | `W` | `100 Hz` |
| 5 | `TS1_ortalama` | `TS1.txt` | Hidrolik akışkan sıcaklığı | `°C` | `1 Hz` |
| 6 | `VS1_ortalama` | `VS1.txt` | Mekanik titreşim hızı | `mm/sn` | `1 Hz` |

---

## Model Performansı ve Test Sonuçları

Aşağıdaki tüm metrikler [sonuclar/nihai_test_sonuclari.json](sonuclar/nihai_test_sonuclari.json) dosyasından doğrulanmıştır:

### Doğrulama Kümesi Eşik Karşılaştırması (`n = 518`)

| Karar Eşiği | Doğruluk (Accuracy) | Kesinlik (Precision) | Duyarlılık (Recall) | F1 Skoru | TP | TN | FP | FN |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0,50` (Varsayılan) | %71,24 | %100,00 | %19,89 | %33,18 | 37 | 332 | 0 | 149 |
| **`0,30` (Seçilen)** | **%67,76** | **%56,55** | **%44,09** | **%49,55** | **82** | **269** | **63** | **104** |

### Bağımsız Nihai Test Sonuçları (`n = 539`, 10 Görülmemiş Çalışma Grubu, Eşik `0,30`)

| Değerlendirme Kapsamı | Döngü | Doğruluk | Kesinlik | Duyarlılık | F1 Skoru | TP / TN / FP / FN |
|---|---:|---:|---:|---:|---:|---|
| **Genel Test Kümesi** | **539** | **%74,95** | **%85,86** | **%41,26** | **%55,74** | `85 / 319 / 14 / 121` |
| Kararlı Rejim (`bayrak = 0`) | 300 | %57,00 | %87,37 | %41,50 | %56,27 | `83 / 88 / 12 / 117` |
| Geçici Rejim (`bayrak = 1`) | 239 | %97,49 | %50,00 | %33,33 | %40,00 | `2 / 231 / 2 / 4` |

### Öznitelik Seçimi Bulguları (Eğitim Kümesi ANOVA F-Skoru)

Eğitim kümesindeki ayırt edicilik sıralaması (`deneyler/sonuclar/karsilastirma_sonuclari.json`): `EPS1_ortalama` (`F = 380,04`), `FS1_ortalama` (`F = 218,00`), `PS1_ortalama` (`F = 153,01`), `PS2_ortalama` (`F = 139,73`), `TS1_ortalama` (`F = 21,62`) ve `VS1_ortalama` (`F = 0,11`).

---

## Kurulum ve Çalıştırma

### 1. Sanal Ortam Oluşturma ve Bağımlılıklar

```bash
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Streamlit Uygulamasını Başlatma

```bash
streamlit run app.py
```

### 3. Eğitim ve Değerlendirme Hattını Yeniden Çalıştırma (İsteğe Bağlı)

```bash
python model_egit.py
python esik_analizi.py
python nihai_test.py
```

*(Ham veriyi yeniden işlemek için `veri_hazirla.py` çalıştırılmadan önce UCI #447 ham dosyalarının `veri/ham/` klasörüne indirilmesi gerekir.)*

---

## Gelecekte Yapılabilecek Geliştirmeler

- Korelasyonlu sensör olasılıklarını iyileştirmek için olasılık kalibrasyonu (Platt / izotonik kalibrasyon) uygulanması.
- İkili sınıflandırmadan 3 sınıflı sızıntı şiddeti tahminine (`Yok`, `Zayıf`, `Ciddi`) genişletilmesi.
- Aynı veri sızıntısız `StratifiedGroupKFold` protokolü altında ağaç tabanlı ve zaman serisi modellerinin karşılaştırılması.

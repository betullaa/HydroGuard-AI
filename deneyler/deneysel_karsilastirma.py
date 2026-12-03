"""
HydroGuard AI - Aşama 8C: Deneysel Öznitelik Mühendisliği Karşılaştırması

Feature Selection (Öznitelik Seçimi) ve Feature Extraction (6 Ortalama + 6 Std)
deneylerinin tamamını yalnızca 1.148 kayıtlık Eğitim kümesinde eğitir ve
yalnızca 518 kayıtlık Doğrulama kümesinde (Sabit Karar Eşiği = 0.30)
değerlendirerek karşılaştırma tablosunu ve JSON özetini kaydeder.

539 kayıtlık Test kümesi kesinlikle kullanılmaz. Ana model ve mevcut proje
dosyaları değiştirilmez.

Çalıştırma:  .venv\\Scripts\\python.exe deneyler\\deneysel_karsilastirma.py
"""

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif

PROJE_KLASORU = Path(__file__).resolve().parent.parent
if str(PROJE_KLASORU) not in sys.path:
    sys.path.insert(0, str(PROJE_KLASORU))

from deneyler.oznitelik_cikarimi import (
    DENEYSEL_CIKTI_DOSYASI,
    ON_IKI_OZNITELIK,
    ORTALAMA_SUTUNLARI,
    STANDART_SAPMA_DDOF,
    STD_SUTUNLARI,
    on_iki_oznitelikli_tabloyu_olustur,
    yeni_oznitelikleri_egitimde_incele,
)
from deneyler.oznitelik_secimi import (
    ALTI_ORTALAMA,
    ANA_MODEL_DOSYASI,
    HEDEF,
    KARAR_ESIGI,
    KUME_DOSYASI,
    anova_f_skorlarini_hesapla,
    deneysel_gnb_degerlendir,
    egitim_korelasyonlarini_incele,
    egitim_ve_dogrulama_yukle,
    oznitelik_secimi_deneylerini_calistir,
)

SONUC_KLASORU = PROJE_KLASORU / "deneyler" / "sonuclar"
KARSILASTIRMA_CSV = SONUC_KLASORU / "karsilastirma_tablosu.csv"
KARSILASTIRMA_JSON = SONUC_KLASORU / "karsilastirma_sonuclari.json"


def baslik_yazdir(metin):
    print("\n" + "=" * 80)
    print(metin)
    print("=" * 80)


def oznitelik_cikarimi_deneylerini_calistir(deneysel_tablo):
    kume_ayrimi = pd.read_csv(KUME_DOSYASI)
    assert (deneysel_tablo["dongu_no"] == kume_ayrimi["dongu_no"]).all()

    egitim_12 = deneysel_tablo.loc[kume_ayrimi["kume"] == "egitim"].reset_index(drop=True)
    dogrulama_12 = deneysel_tablo.loc[kume_ayrimi["kume"] == "dogrulama"].reset_index(drop=True)
    assert len(egitim_12) == 1148 and len(dogrulama_12) == 518

    baslik_yazdir(f"4. FEATURE EXTRACTION DENEY SONUÇLARI (DOĞRULAMA n = 518, EŞİK = {KARAR_ESIGI:.2f})")

    deneyler = []

    # 1. 12 Özniteliğin Tamamı (6 Ortalama + 6 Standart Sapma)
    d_12 = deneysel_gnb_degerlendir(
        egitim_12,
        dogrulama_12,
        ON_IKI_OZNITELIK,
        "4.1. 12 Öznitelik (6 Ortalama + 6 Standart Sapma)",
    )
    d_12["kategori"] = "Feature Extraction"
    deneyler.append(d_12)

    # 2. Yalnızca 6 Yeni Standart Sapma Özniteliği
    d_std6 = deneysel_gnb_degerlendir(
        egitim_12,
        dogrulama_12,
        STD_SUTUNLARI,
        "4.2. Yalnızca 6 Standart Sapma (PS1_std..VS1_std)",
    )
    d_std6["kategori"] = "Feature Extraction"
    deneyler.append(d_std6)

    # 3. PS2_ortalama ve PS2_std çıkarılmış 10 öznitelik (5 Ortalama + 5 Std)
    ps2_haric_10 = [oz for oz in ON_IKI_OZNITELIK if not oz.startswith("PS2_")]
    d_10 = deneysel_gnb_degerlendir(
        egitim_12,
        dogrulama_12,
        ps2_haric_10,
        "4.3. PS2 Hariç 10 Öznitelik (5 Ortalama + 5 Std)",
    )
    d_10["kategori"] = "Feature Extraction + Selection"
    deneyler.append(d_10)

    # 4. 12 Öznitelik İçinden SelectKBest (ANOVA F-skoru) k = 4, 6, 8
    for k in [4, 6, 8]:
        secici = SelectKBest(score_func=f_classif, k=k)
        secici.fit(egitim_12[ON_IKI_OZNITELIK], egitim_12[HEDEF])
        secilenler = [ON_IKI_OZNITELIK[i] for i in secici.get_support(indices=True)]
        d_k = deneysel_gnb_degerlendir(
            egitim_12,
            dogrulama_12,
            secilenler,
            f"4.{k//2 + 2}. 12 Öznitelikten SelectKBest (k={k})",
        )
        d_k["kategori"] = "Feature Extraction + Selection"
        deneyler.append(d_k)

    ozet_df = pd.DataFrame(deneyler)
    gosterim = ozet_df[
        ["deney_adi", "oznitelik_sayisi", "accuracy", "precision", "recall", "f1_score", "tp", "tn", "fp", "fn"]
    ].copy()
    for s in ["accuracy", "precision", "recall", "f1_score"]:
        gosterim[s] = (gosterim[s] * 100).round(2)
    print(gosterim.to_string(index=False))
    return deneyler


def korunan_dosyalari_dogrula():
    baslik_yazdir("5. KORUNAN PROJE DOSYALARI VE TEST KÜMESİ YALITIM KONTROLÜ")
    paket = joblib.load(ANA_MODEL_DOSYASI)
    assert paket["ozellik_sirasi"] == ALTI_ORTALAMA
    assert paket["varsayilan_esik"] == 0.50

    nihai_json_yolu = PROJE_KLASORU / "sonuclar" / "nihai_test_sonuclari.json"
    with open(nihai_json_yolu, encoding="utf-8") as f:
        nihai = json.load(f)
    assert nihai["test_kayit_sayisi"] == 539
    assert nihai["nihai_karar_esigi"] == 0.30
    assert nihai["test_metrikleri"]["tp"] == 85 and nihai["test_metrikleri"]["tn"] == 319
    print("[OK] Ana model (hydroguard_model.joblib) ve nihai test sonuçları (nihai_test_sonuclari.json) korundu.")


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    egitim_df, dogrulama_df = egitim_ve_dogrulama_yukle()
    _, _, _, cift_6_df = egitim_korelasyonlarini_incele(egitim_df)
    anova_6_df = anova_f_skorlarini_hesapla(egitim_df)
    secim_deneyleri = oznitelik_secimi_deneylerini_calistir(egitim_df, dogrulama_df)

    deneysel_tablo = on_iki_oznitelikli_tabloyu_olustur()
    anova_12_df, _, yuksek_12_df = yeni_oznitelikleri_egitimde_incele(deneysel_tablo)
    cikarim_deneyleri = oznitelik_cikarimi_deneylerini_calistir(deneysel_tablo)

    tum_deneyler = secim_deneyleri + cikarim_deneyleri
    tum_df = pd.DataFrame(tum_deneyler)

    baslik_yazdir(f"TÜM DENEYLERİN BİRLEŞİK KARŞILAŞTIRMASI (DOĞRULAMA n = 518, EŞİK = {KARAR_ESIGI:.2f})")
    gosterim = tum_df[
        ["deney_adi", "kategori", "oznitelik_sayisi", "accuracy", "precision", "recall", "f1_score", "tp", "tn", "fp", "fn"]
    ].copy()
    for s in ["accuracy", "precision", "recall", "f1_score"]:
        gosterim[s] = (gosterim[s] * 100).round(2)
    print(gosterim.to_string(index=False))

    SONUC_KLASORU.mkdir(parents=True, exist_ok=True)
    tum_df.to_csv(KARSILASTIRMA_CSV, index=False, encoding="utf-8")

    json_icerik = {
        "degerlendirme_kumesi": "Doğrulama Kümesi (n = 518: 332 Sızıntı Yok, 186 Sızıntı Var)",
        "egitim_kumesi": "Eğitim Kümesi (n = 1.148: 556 Sızıntı Yok, 592 Sızıntı Var)",
        "test_kumesi_notu": "539 kayıtlık Test kümesi bu deneysel karşılaştırmada kesinlikle kullanılmamıştır.",
        "karar_esigi": KARAR_ESIGI,
        "standart_sapma_ddof": STANDART_SAPMA_DDOF,
        "anova_6_ortalama": anova_6_df.to_dict(orient="records"),
        "anova_12_oznitelik": anova_12_df.to_dict(orient="records"),
        "yuksek_korelasyon_6": cift_6_df.to_dict(orient="records"),
        "yuksek_korelasyon_12": yuksek_12_df.to_dict(orient="records"),
        "deney_sonuclari": tum_deneyler,
    }
    with open(KARSILASTIRMA_JSON, "w", encoding="utf-8") as f:
        json.dump(json_icerik, f, ensure_ascii=False, indent=2)

    korunan_dosyalari_dogrula()
    print(f"\nDeneysel sonuçlar kaydedildi:\n  - {KARSILASTIRMA_CSV}\n  - {KARSILASTIRMA_JSON}")


if __name__ == "__main__":
    main()

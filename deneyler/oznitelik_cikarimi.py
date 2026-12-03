"""
HydroGuard AI - Aşama 8B: Deneysel Öznitelik Çıkarımı (Feature Extraction)

veri/ham/ klasöründeki 6 ham sensör dosyasını salt-okunur ve bellek-dostu
biçimde sırayla okuyarak her 60 saniyelik çalışma döngüsü için mevcut
ortalamalara ek olarak örneklem standart sapmasını (ddof=1) hesaplar.

6 mevcut ortalama + 6 yeni standart sapma = 12 öznitelikli deneysel veri
tablosunu deneyler/sonuclar/deneysel_ozellikler_12.csv dosyasına kaydeder.
Mevcut veri/islenmis/ozellikler.csv dosyasına kesinlikle dokunulmaz.

Çalıştırma:  .venv\\Scripts\\python.exe deneyler\\oznitelik_cikarimi.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_selection import f_classif

PROJE_KLASORU = Path(__file__).resolve().parent.parent
HAM_VERI_KLASORU = PROJE_KLASORU / "veri" / "ham"
MEVCUT_VERI_DOSYASI = PROJE_KLASORU / "veri" / "islenmis" / "ozellikler.csv"
KUME_DOSYASI = PROJE_KLASORU / "veri" / "islenmis" / "kume_ayrimi.csv"
DENEYSEL_CIKTI_DOSYASI = PROJE_KLASORU / "deneyler" / "sonuclar" / "deneysel_ozellikler_12.csv"

BEKLENEN_DONGU_SAYISI = 2205
STANDART_SAPMA_DDOF = 1
SENSORLER = {"PS1": 6000, "PS2": 6000, "FS1": 600, "EPS1": 6000, "TS1": 60, "VS1": 60}

ORTALAMA_SUTUNLARI = [f"{s}_ortalama" for s in SENSORLER]
STD_SUTUNLARI = [f"{s}_std" for s in SENSORLER]
ON_IKI_OZNITELIK = ORTALAMA_SUTUNLARI + STD_SUTUNLARI
HEDEF = "sizinti"


def baslik_yazdir(metin):
    print("\n" + "=" * 80)
    print(metin)
    print("=" * 80)


def sensor_ortalama_ve_std_hesapla(sensor_adi, beklenen_sutun):
    # Ham sensör matrisi tek tek okunur; ortalama ve örneklem standart sapması (ddof=1) hesaplanıp bellek boşaltılır
    dosya_yolu = HAM_VERI_KLASORU / f"{sensor_adi}.txt"
    ham_matris = pd.read_csv(dosya_yolu, sep="\t", header=None)
    assert ham_matris.shape == (BEKLENEN_DONGU_SAYISI, beklenen_sutun), (
        f"{sensor_adi} beklenmeyen boyut: {ham_matris.shape}"
    )

    ortalama = ham_matris.mean(axis=1).astype("float64")
    std = ham_matris.std(axis=1, ddof=STANDART_SAPMA_DDOF).astype("float64")
    return ortalama, std


def on_iki_oznitelikli_tabloyu_olustur():
    baslik_yazdir(f"1. HAM SENSÖR DOSYALARINDAN 12 ÖZNİTELİK ÇIKARIMI (ddof = {STANDART_SAPMA_DDOF})")

    mevcut_tablo = pd.read_csv(MEVCUT_VERI_DOSYASI)
    assert len(mevcut_tablo) == BEKLENEN_DONGU_SAYISI

    yeni_sutunlar = {"dongu_no": mevcut_tablo["dongu_no"].copy()}
    ortalamalar = {}
    stdler = {}

    for sensor_adi, beklenen_sutun in SENSORLER.items():
        ort, std = sensor_ortalama_ve_std_hesapla(sensor_adi, beklenen_sutun)
        ort_sutun = f"{sensor_adi}_ortalama"
        std_sutun = f"{sensor_adi}_std"

        # Hesaplanan ortalamanın mevcut ozellikler.csv ile birebir eşleştiğini doğrula
        fark = np.max(np.abs(ort.to_numpy() - mevcut_tablo[ort_sutun].to_numpy()))
        assert fark < 1e-11, f"{ort_sutun} mevcut CSV ile uyuşmadı! Maks fark: {fark}"

        ortalamalar[ort_sutun] = ort
        stdler[std_sutun] = std
        print(
            f"{sensor_adi:<5} ({beklenen_sutun:>4} örnek/döngü) -> "
            f"Ortalama farkı: {fark:.2e} | Std min/medyan/maks: "
            f"{std.min():.4f} / {std.median():.4f} / {std.max():.4f}"
        )

    for sutun in ORTALAMA_SUTUNLARI:
        yeni_sutunlar[sutun] = ortalamalar[sutun]
    for sutun in STD_SUTUNLARI:
        yeni_sutunlar[sutun] = stdler[sutun]

    # Hedef ve metaveri sütunlarını mevcut tablodan koru
    metaveri_sutunlari = [
        "sizinti",
        "pompa_sizintisi_orijinal",
        "sogutucu",
        "valf",
        "akumulator",
        "kararlilik_bayragi",
        "grup_kimligi",
    ]
    for sutun in metaveri_sutunlari:
        yeni_sutunlar[sutun] = mevcut_tablo[sutun].copy()

    deneysel_tablo = pd.DataFrame(yeni_sutunlar)

    # Döngü numarası, veri türü, eksik/sonsuz/negatif değer kontrolleri
    assert (deneysel_tablo["dongu_no"] == mevcut_tablo["dongu_no"]).all()
    sayisal_matris = deneysel_tablo[ON_IKI_OZNITELIK].to_numpy()
    assert all(deneysel_tablo[ON_IKI_OZNITELIK].dtypes == "float64")
    assert not deneysel_tablo[ON_IKI_OZNITELIK].isna().any().any(), "Eksik (NaN) değer bulundu!"
    assert np.isfinite(sayisal_matris).all(), "Sonsuz (inf) değer bulundu!"
    assert (sayisal_matris >= 0.0).all(), "Negatif standart sapma veya ortalama bulundu!"

    DENEYSEL_CIKTI_DOSYASI.parent.mkdir(parents=True, exist_ok=True)
    deneysel_tablo.to_csv(DENEYSEL_CIKTI_DOSYASI, index=False, encoding="utf-8")
    print(f"\n12 öznitelikli deneysel tablo kaydedildi ve doğrulandı: {DENEYSEL_CIKTI_DOSYASI}")
    print(f"Boyut: {deneysel_tablo.shape[0]} satır x {deneysel_tablo.shape[1]} sütun (Eksik: 0, Sonsuz: 0)")
    return deneysel_tablo


def yeni_oznitelikleri_egitimde_incele(deneysel_tablo):
    kume_ayrimi = pd.read_csv(KUME_DOSYASI)
    assert (deneysel_tablo["dongu_no"] == kume_ayrimi["dongu_no"]).all()
    egitim_df = deneysel_tablo.loc[kume_ayrimi["kume"] == "egitim"].reset_index(drop=True)
    assert len(egitim_df) == 1148

    baslik_yazdir("2. EĞİTİM KÜMESİNDE (n = 1.148) 12 ÖZNİTELİĞİN SINIF ORTALAMALARI VE ANOVA F-SKORLARI")
    f_degerleri, p_degerleri = f_classif(egitim_df[ON_IKI_OZNITELIK], egitim_df[HEDEF])
    anova_tablo = pd.DataFrame(
        {
            "oznitelik": ON_IKI_OZNITELIK,
            "tur": ["Ortalama"] * 6 + ["Standart Sapma (ddof=1)"] * 6,
            "anova_f_skoru": f_degerleri,
            "p_degeri": p_degerleri,
            "ort_yok_0": [egitim_df.loc[egitim_df[HEDEF] == 0, oz].mean() for oz in ON_IKI_OZNITELIK],
            "ort_var_1": [egitim_df.loc[egitim_df[HEDEF] == 1, oz].mean() for oz in ON_IKI_OZNITELIK],
        }
    ).sort_values("anova_f_skoru", ascending=False).reset_index(drop=True)
    anova_tablo["sira"] = anova_tablo.index + 1
    print(
        anova_tablo[["sira", "oznitelik", "tur", "anova_f_skoru", "p_degeri", "ort_yok_0", "ort_var_1"]]
        .round({"anova_f_skoru": 4, "ort_yok_0": 4, "ort_var_1": 4})
        .to_string(index=False)
    )

    baslik_yazdir("3. EĞİTİM KÜMESİNDE 12 ÖZNİTELİK ARASI YÜKSEK KORELASYONLAR (|r| >= 0.70)")
    kor_12 = egitim_df[ON_IKI_OZNITELIK].corr()
    yuksek_ciftler = []
    for i in range(len(ON_IKI_OZNITELIK)):
        for j in range(i + 1, len(ON_IKI_OZNITELIK)):
            o1, o2 = ON_IKI_OZNITELIK[i], ON_IKI_OZNITELIK[j]
            r_deger = float(kor_12.loc[o1, o2])
            if abs(r_deger) >= 0.70:
                yuksek_ciftler.append({"oznitelik_1": o1, "oznitelik_2": o2, "pearson_r": round(r_deger, 4)})

    yuksek_df = pd.DataFrame(yuksek_ciftler).sort_values("pearson_r", key=lambda s: s.abs(), ascending=False)
    print(yuksek_df.to_string(index=False))
    return anova_tablo, kor_12, yuksek_df


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    if DENEYSEL_CIKTI_DOSYASI.exists():
        deneysel_tablo = pd.read_csv(DENEYSEL_CIKTI_DOSYASI)
        if len(deneysel_tablo) != BEKLENEN_DONGU_SAYISI or not all(s in deneysel_tablo.columns for s in ON_IKI_OZNITELIK):
            deneysel_tablo = on_iki_oznitelikli_tabloyu_olustur()
        else:
            baslik_yazdir("1. MEVCUT 12 ÖZNİTELİKLİ DENEYSEL TABLO DOĞRULANDI")
            print(f"Dosya: {DENEYSEL_CIKTI_DOSYASI} ({deneysel_tablo.shape[0]} satır x {deneysel_tablo.shape[1]} sütun)")
    else:
        deneysel_tablo = on_iki_oznitelikli_tabloyu_olustur()

    yeni_oznitelikleri_egitimde_incele(deneysel_tablo)


if __name__ == "__main__":
    main()

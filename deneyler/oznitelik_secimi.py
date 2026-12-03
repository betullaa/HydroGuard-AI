"""
HydroGuard AI - Aşama 8A: Deneysel Öznitelik Seçimi (Feature Selection)

Mevcut 6 sensör ortalaması üzerinde yalnızca 1.148 kayıtlık Eğitim kümesini
kullanarak genel/sınıf-içi korelasyonları ve ANOVA F-testi (SelectKBest)
skorlarını hesaplar; seçilen öznitelik alt kümeleriyle eğitilen deneysel
GaussianNB modellerini yalnızca 518 kayıtlık Doğrulama kümesinde (Eşik = 0.30)
karşılaştırır.

Ana model, işlenmiş veri dosyaları ve 539 kayıtlık Test kümesi değiştirilmez
ve bu deneyde kullanılmaz.

Çalıştırma:  .venv\\Scripts\\python.exe deneyler\\oznitelik_secimi.py
"""

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.naive_bayes import GaussianNB

PROJE_KLASORU = Path(__file__).resolve().parent.parent
if str(PROJE_KLASORU) not in sys.path:
    sys.path.insert(0, str(PROJE_KLASORU))

from esik_analizi import esige_gore_performans_hesapla, sinif_olasiliklarini_hesapla

VERI_DOSYASI = PROJE_KLASORU / "veri" / "islenmis" / "ozellikler.csv"
KUME_DOSYASI = PROJE_KLASORU / "veri" / "islenmis" / "kume_ayrimi.csv"
ANA_MODEL_DOSYASI = PROJE_KLASORU / "modeller" / "hydroguard_model.joblib"

ALTI_ORTALAMA = [
    "PS1_ortalama",
    "PS2_ortalama",
    "FS1_ortalama",
    "EPS1_ortalama",
    "TS1_ortalama",
    "VS1_ortalama",
]
HEDEF = "sizinti"
KARAR_ESIGI = 0.30


def baslik_yazdir(metin):
    print("\n" + "=" * 80)
    print(metin)
    print("=" * 80)


def egitim_ve_dogrulama_yukle():
    ozellikler = pd.read_csv(VERI_DOSYASI)
    kume_ayrimi = pd.read_csv(KUME_DOSYASI)
    assert (ozellikler["dongu_no"] == kume_ayrimi["dongu_no"]).all()

    egitim_df = ozellikler.loc[kume_ayrimi["kume"] == "egitim"].reset_index(drop=True)
    dogrulama_df = ozellikler.loc[kume_ayrimi["kume"] == "dogrulama"].reset_index(drop=True)

    assert len(egitim_df) == 1148, f"Eğitim kayıt sayısı 1148 olmalı: {len(egitim_df)}"
    assert len(dogrulama_df) == 518, f"Doğrulama kayıt sayısı 518 olmalı: {len(dogrulama_df)}"

    # Eğitim ve doğrulama koşul gruplarının kesişmediğini doğrula
    assert len(set(egitim_df["grup_kimligi"]) & set(dogrulama_df["grup_kimligi"])) == 0
    return egitim_df, dogrulama_df


def egitim_korelasyonlarini_incele(egitim_df):
    baslik_yazdir("1. EĞİTİM KÜMESİ (n = 1.148) GENEL VE SINIF BAZLI KORELASYON ANALİZİ")

    genel_kor = egitim_df[ALTI_ORTALAMA].corr()
    yok_kor = egitim_df.loc[egitim_df[HEDEF] == 0, ALTI_ORTALAMA].corr()
    var_kor = egitim_df.loc[egitim_df[HEDEF] == 1, ALTI_ORTALAMA].corr()

    print("1.1) Genel Eğitim Kümesi Pearson Korelasyon Matrisi (n = 1.148):")
    print(genel_kor.round(4).to_string())

    print("\n1.2) Sınıf 0 — Sızıntı Yok İçi Korelasyon Matrisi (n = 556) [GaussianNB Bağımsızlık Varsayımı]:")
    print(yok_kor.round(4).to_string())

    print("\n1.3) Sınıf 1 — Sızıntı Var İçi Korelasyon Matrisi (n = 592) [GaussianNB Bağımsızlık Varsayımı]:")
    print(var_kor.round(4).to_string())

    # Sınıf içi ve genel yüksek korelasyon çiftlerini (|r| >= 0.70) özetle
    ciftler = []
    for i in range(len(ALTI_ORTALAMA)):
        for j in range(i + 1, len(ALTI_ORTALAMA)):
            o1, o2 = ALTI_ORTALAMA[i], ALTI_ORTALAMA[j]
            r_genel = float(genel_kor.loc[o1, o2])
            r_yok = float(yok_kor.loc[o1, o2])
            r_var = float(var_kor.loc[o1, o2])
            if max(abs(r_genel), abs(r_yok), abs(r_var)) >= 0.70:
                ciftler.append(
                    {
                        "oznitelik_1": o1,
                        "oznitelik_2": o2,
                        "r_genel": round(r_genel, 4),
                        "r_sinif_0": round(r_yok, 4),
                        "r_sinif_1": round(r_var, 4),
                    }
                )
    cift_tablosu = pd.DataFrame(ciftler).sort_values("r_genel", key=lambda s: s.abs(), ascending=False)
    print("\nYüksek Korelasyonlu (|r| >= 0.70) Sensör Çiftleri Özeti:")
    print(cift_tablosu.to_string(index=False))
    return genel_kor, yok_kor, var_kor, cift_tablosu


def anova_f_skorlarini_hesapla(egitim_df):
    baslik_yazdir("2. EĞİTİM KÜMESİ ANOVA F-TESTİ (SelectKBest / f_classif) SIRALAMASI")
    # Yalnızca eğitim kümesi kullanılarak her özniteliğin sınıfları ayırma gücü hesaplanır
    f_degerleri, p_degerleri = f_classif(egitim_df[ALTI_ORTALAMA], egitim_df[HEDEF])

    tablo = pd.DataFrame(
        {
            "oznitelik": ALTI_ORTALAMA,
            "anova_f_skoru": f_degerleri,
            "p_degeri": p_degerleri,
            "ort_yok_0": [egitim_df.loc[egitim_df[HEDEF] == 0, oz].mean() for oz in ALTI_ORTALAMA],
            "ort_var_1": [egitim_df.loc[egitim_df[HEDEF] == 1, oz].mean() for oz in ALTI_ORTALAMA],
        }
    ).sort_values("anova_f_skoru", ascending=False).reset_index(drop=True)
    tablo["sira"] = tablo.index + 1

    print(
        tablo[["sira", "oznitelik", "anova_f_skoru", "p_degeri", "ort_yok_0", "ort_var_1"]]
        .round({"anova_f_skoru": 4, "ort_yok_0": 4, "ort_var_1": 4})
        .to_string(index=False)
    )
    return tablo


def deneysel_gnb_degerlendir(egitim_df, dogrulama_df, secili_oznitelikler, deney_adi, esik=KARAR_ESIGI):
    # Yalnızca seçilen özniteliklerle ve yalnızca eğitim kümesiyle yeni bir GaussianNB eğitilir
    model = GaussianNB()
    model.fit(egitim_df[secili_oznitelikler], egitim_df[HEDEF])

    olasiliklar = sinif_olasiliklarini_hesapla(model, dogrulama_df[secili_oznitelikler])
    p_var = olasiliklar[:, 1]
    gercek = dogrulama_df[HEDEF].to_numpy()

    sonuc_030 = esige_gore_performans_hesapla(gercek, p_var, esik)
    sonuc_050 = esige_gore_performans_hesapla(gercek, p_var, 0.50)

    return {
        "deney_adi": deney_adi,
        "kategori": "Feature Selection",
        "oznitelik_sayisi": len(secili_oznitelikler),
        "secilen_oznitelikler": list(secili_oznitelikler),
        "esik": float(esik),
        "accuracy": sonuc_030["accuracy"],
        "precision": sonuc_030["precision"],
        "recall": sonuc_030["recall"],
        "f1_score": sonuc_030["f1"],
        "tn": sonuc_030["tn"],
        "fp": sonuc_030["fp"],
        "fn": sonuc_030["fn"],
        "tp": sonuc_030["tp"],
        "f1_esik_050": sonuc_050["f1"],
        "recall_esik_050": sonuc_050["recall"],
    }


def oznitelik_secimi_deneylerini_calistir(egitim_df, dogrulama_df):
    baslik_yazdir(f"3. FEATURE SELECTION DENEY SONUÇLARI (DOĞRULAMA n = 518, EŞİK = {KARAR_ESIGI:.2f})")

    # 1. Mevcut ana modelin doğrulama sonuçlarıyla birebir uyum kontrolü
    ana_paket = joblib.load(ANA_MODEL_DOSYASI)
    ana_olasilik = sinif_olasiliklarini_hesapla(ana_paket["model"], dogrulama_df[ALTI_ORTALAMA])[:, 1]
    ana_sonuc = esige_gore_performans_hesapla(dogrulama_df[HEDEF].to_numpy(), ana_olasilik, KARAR_ESIGI)

    deneyler = []

    # Deney 1: 6 özniteliğin tamamı (Temel Model)
    temel = deneysel_gnb_degerlendir(egitim_df, dogrulama_df, ALTI_ORTALAMA, "1. Temel Model (6 Ortalama)")
    assert np.isclose(temel["accuracy"], ana_sonuc["accuracy"], atol=1e-12)
    assert np.isclose(temel["f1_score"], ana_sonuc["f1"], atol=1e-12)
    deneyler.append(temel)

    # Deney 2: PS2_ortalama çıkarılarak 5 öznitelik (PS1-PS2 r=0.9948 korelasyon elemesi)
    ps2_haric = [oz for oz in ALTI_ORTALAMA if oz != "PS2_ortalama"]
    deneyler.append(
        deneysel_gnb_degerlendir(
            egitim_df,
            dogrulama_df,
            ps2_haric,
            "2. PS2 Çıkarılmış (5 Ortalama: PS1, FS1, EPS1, TS1, VS1)",
        )
    )

    # Deney 3..6: SelectKBest (ANOVA F-skoru) k = 2, 3, 4, 5 (yalnızca eğitim kümesinde fit edilir)
    for k in [2, 3, 4, 5]:
        secici = SelectKBest(score_func=f_classif, k=k)
        secici.fit(egitim_df[ALTI_ORTALAMA], egitim_df[HEDEF])
        secilenler = [ALTI_ORTALAMA[i] for i in secici.get_support(indices=True)]
        kisa_liste = ", ".join(s.replace("_ortalama", "") for s in secilenler)
        deneyler.append(
            deneysel_gnb_degerlendir(
                egitim_df,
                dogrulama_df,
                secilenler,
                f"3.{k-1}. SelectKBest (k={k}: {kisa_liste})",
            )
        )

    ozet_df = pd.DataFrame(deneyler)
    gosterim = ozet_df[
        ["deney_adi", "oznitelik_sayisi", "accuracy", "precision", "recall", "f1_score", "tp", "tn", "fp", "fn"]
    ].copy()
    for s in ["accuracy", "precision", "recall", "f1_score"]:
        gosterim[s] = (gosterim[s] * 100).round(2)
    print(gosterim.to_string(index=False))
    return deneyler


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    egitim_df, dogrulama_df = egitim_ve_dogrulama_yukle()
    egitim_korelasyonlarini_incele(egitim_df)
    anova_f_skorlarini_hesapla(egitim_df)
    oznitelik_secimi_deneylerini_calistir(egitim_df, dogrulama_df)


if __name__ == "__main__":
    main()

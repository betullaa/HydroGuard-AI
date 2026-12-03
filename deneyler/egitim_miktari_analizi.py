"""
HydroGuard AI - Aşama 9: Eğitim Verisi Miktarı Analizi

Mevcut 1.148 kayıtlık Eğitim kümesindeki 29 çalışma koşulu grubunu bölmeden,
yaklaşık %40, %60, %80 ve %100 eğitim verisi oranlarıyla iç içe büyüyen
(G_40 < G_60 < G_80 < G_100) alt kümeler oluşturur. %40, %60 ve %80 oranlarını
kayıt altına alınmış 10 farklı rastgele tohumla (4201..4210) tekrarlar.

Her alt kümede yalnızca 6 sensör ortalaması ve varsayılan GaussianNB parametreleri
kullanılarak model eğitilir; performans yalnızca 518 kayıtlık Doğrulama kümesinde
(Sabit Karar Eşiği = 0.30) değerlendirilir. 539 kayıtlık Test kümesi kullanılmaz.

Çalıştırma:  .venv\\Scripts\\python.exe deneyler\\egitim_miktari_analizi.py
"""

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.naive_bayes import GaussianNB

PROJE_KLASORU = Path(__file__).resolve().parent.parent
if str(PROJE_KLASORU) not in sys.path:
    sys.path.insert(0, str(PROJE_KLASORU))

from esik_analizi import esige_gore_performans_hesapla, sinif_olasiliklarini_hesapla

VERI_DOSYASI = PROJE_KLASORU / "veri" / "islenmis" / "ozellikler.csv"
KUME_DOSYASI = PROJE_KLASORU / "veri" / "islenmis" / "kume_ayrimi.csv"
ANA_MODEL_DOSYASI = PROJE_KLASORU / "modeller" / "hydroguard_model.joblib"

SONUC_KLASORU = PROJE_KLASORU / "deneyler" / "sonuclar"
TUM_DENEYLER_CSV = SONUC_KLASORU / "egitim_miktari_tum_deneyler.csv"
OZET_CSV = SONUC_KLASORU / "egitim_miktari_ozet.csv"
SONUC_JSON = SONUC_KLASORU / "egitim_miktari_sonuclari.json"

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
EGITIM_ORANLARI = [0.40, 0.60, 0.80, 1.00]
TEKRAR_TOHUMLARI = [4201, 4202, 4203, 4204, 4205, 4206, 4207, 4208, 4209, 4210]


def baslik_yazdir(metin):
    print("\n" + "=" * 84)
    print(metin)
    print("=" * 84)


def verileri_ve_yalitimi_dogrula():
    ozellikler = pd.read_csv(VERI_DOSYASI)
    kume_ayrimi = pd.read_csv(KUME_DOSYASI)
    assert (ozellikler["dongu_no"] == kume_ayrimi["dongu_no"]).all()

    egitim_df = ozellikler.loc[kume_ayrimi["kume"] == "egitim"].reset_index(drop=True)
    dogrulama_df = ozellikler.loc[kume_ayrimi["kume"] == "dogrulama"].reset_index(drop=True)
    test_df = ozellikler.loc[kume_ayrimi["kume"] == "test"].reset_index(drop=True)

    assert len(egitim_df) == 1148 and egitim_df["grup_kimligi"].nunique() == 29
    assert len(dogrulama_df) == 518 and dogrulama_df["grup_kimligi"].nunique() == 9
    assert len(test_df) == 539 and test_df["grup_kimligi"].nunique() == 10

    # Üç küme arasında döngü ve çalışma koşulu grubu kesişiminin 0 olduğunu doğrula
    assert len(set(egitim_df["dongu_no"]) & set(dogrulama_df["dongu_no"])) == 0
    assert len(set(egitim_df["dongu_no"]) & set(test_df["dongu_no"])) == 0
    assert len(set(dogrulama_df["dongu_no"]) & set(test_df["dongu_no"])) == 0
    assert len(set(egitim_df["grup_kimligi"]) & set(dogrulama_df["grup_kimligi"])) == 0
    assert len(set(egitim_df["grup_kimligi"]) & set(test_df["grup_kimligi"])) == 0
    assert len(set(dogrulama_df["grup_kimligi"]) & set(test_df["grup_kimligi"])) == 0

    return egitim_df, dogrulama_df


def ic_ice_egitim_alt_kumeleri_olustur(egitim_df, tohum):
    """
    Verilen rastgele tohum için 29 eğitim koşul grubunu bölmeden, sınıf dağılımını
    koruyarak iç içe büyüyen (G_40 < G_60 < G_80 < G_100) grup listeleri üretir.
    """
    toplam_kayit = len(egitim_df)
    hedef_sinif_orani = float(egitim_df[HEDEF].mean())
    tum_gruplar = sorted(egitim_df["grup_kimligi"].unique().tolist())

    grup_bilgisi = (
        egitim_df.groupby("grup_kimligi")
        .agg(kayit=(HEDEF, "size"), var_1=(HEDEF, "sum"))
        .to_dict(orient="index")
    )

    rng = np.random.default_rng(tohum)
    kalan_gruplar = list(tum_gruplar)
    rng.shuffle(kalan_gruplar)

    secilen_gruplar = []
    mevcut_kayit = 0
    mevcut_var = 0
    alt_kumeler = {}

    for oran in [0.40, 0.60, 0.80]:
        hedef_kayit = oran * toplam_kayit
        while kalan_gruplar:
            if mevcut_kayit >= hedef_kayit - 15:
                break
            uygun_adaylar = [
                g for g in kalan_gruplar if mevcut_kayit + grup_bilgisi[g]["kayit"] <= hedef_kayit + 45
            ]
            if not uygun_adaylar:
                break

            # Rastgele karıştırılmış listedeki ilk 5 uygun aday içinden sınıf oranını %51,57'ye en çok yaklaştıranı seç
            pencere = uygun_adaylar[: min(5, len(uygun_adaylar))]
            secilen_grup = min(
                pencere,
                key=lambda g: (
                    abs(
                        (mevcut_var + grup_bilgisi[g]["var_1"]) / (mevcut_kayit + grup_bilgisi[g]["kayit"])
                        - hedef_sinif_orani
                    )
                    if mevcut_kayit > 0
                    else 0.0
                ),
            )

            kalan_gruplar.remove(secilen_grup)
            secilen_gruplar.append(secilen_grup)
            mevcut_kayit += int(grup_bilgisi[secilen_grup]["kayit"])
            mevcut_var += int(grup_bilgisi[secilen_grup]["var_1"])

        alt_kumeler[int(oran * 100)] = list(secilen_gruplar)

    alt_kumeler[100] = list(tum_gruplar)

    # İç içe büyüme (G_40 < G_60 < G_80 < G_100) doğrulaması
    assert set(alt_kumeler[40]) < set(alt_kumeler[60]) < set(alt_kumeler[80]) < set(alt_kumeler[100])
    return alt_kumeler


def alt_kumede_model_egit_ve_degerlendir(egitim_df, dogrulama_df, secilen_gruplar, hedef_oran_yuzde, tekrar_no, tohum):
    alt_egitim = egitim_df.loc[egitim_df["grup_kimligi"].isin(secilen_gruplar)].reset_index(drop=True)
    kayit_sayisi = len(alt_egitim)
    grup_sayisi = alt_egitim["grup_kimligi"].nunique()
    assert grup_sayisi == len(secilen_gruplar)

    yok_0 = int((alt_egitim[HEDEF] == 0).sum())
    var_1 = int((alt_egitim[HEDEF] == 1).sum())
    assert yok_0 > 0 and var_1 > 0, "Alt kümede her iki sınıf da bulunmalıdır!"

    # Ana modelle birebir aynı GaussianNB parametreleri (priors=None, var_smoothing=1e-9)
    model = GaussianNB()
    model.fit(alt_egitim[ALTI_ORTALAMA], alt_egitim[HEDEF])

    olasiliklar = sinif_olasiliklarini_hesapla(model, dogrulama_df[ALTI_ORTALAMA])
    p_var = olasiliklar[:, 1]
    gercek = dogrulama_df[HEDEF].to_numpy()
    sonuc = esige_gore_performans_hesapla(gercek, p_var, KARAR_ESIGI)

    return {
        "hedef_oran_yuzde": int(hedef_oran_yuzde),
        "tekrar_no": int(tekrar_no),
        "rastgele_tohum": int(tohum),
        "gercek_kayit_sayisi": int(kayit_sayisi),
        "gercek_oran_yuzde": round(kayit_sayisi / len(egitim_df) * 100, 2),
        "grup_sayisi": int(grup_sayisi),
        "sizinti_yok_0": yok_0,
        "sizinti_var_1": var_1,
        "sizinti_var_orani_yuzde": round(var_1 / kayit_sayisi * 100, 2),
        "karar_esigi": float(KARAR_ESIGI),
        "accuracy": sonuc["accuracy"],
        "precision": sonuc["precision"],
        "recall": sonuc["recall"],
        "f1_score": sonuc["f1"],
        "tp": sonuc["tp"],
        "tn": sonuc["tn"],
        "fp": sonuc["fp"],
        "fn": sonuc["fn"],
        "secilen_gruplar": list(secilen_gruplar),
    }


def deneyleri_calistir_ve_ozetle(egitim_df, dogrulama_df):
    baslik_yazdir("1. İÇ İÇE BÜYÜYEN EĞİTİM ALT KÜMELERİ DENEYLERİ (10 TEKRAR x %40, %60, %80 + %100)")

    tum_kayitlar = []
    for tekrar_idx, tohum in enumerate(TEKRAR_TOHUMLARI, start=1):
        alt_kumeler = ic_ice_egitim_alt_kumeleri_olustur(egitim_df, tohum)
        for oran_yuzde in [40, 60, 80]:
            sonuc = alt_kumede_model_egit_ve_degerlendir(
                egitim_df,
                dogrulama_df,
                alt_kumeler[oran_yuzde],
                oran_yuzde,
                tekrar_idx,
                tohum,
            )
            tum_kayitlar.append(sonuc)

    # %100 Eğitim kümesi (29 grubun tamamı, 1.148 kayıt)
    tum_gruplar = sorted(egitim_df["grup_kimligi"].unique().tolist())
    sonuc_100 = alt_kumede_model_egit_ve_degerlendir(egitim_df, dogrulama_df, tum_gruplar, 100, 1, 42)

    # Ana modelin doğrulama sonuçlarıyla birebir eşleştiğini doğrula
    ana_paket = joblib.load(ANA_MODEL_DOSYASI)
    ana_p = sinif_olasiliklarini_hesapla(ana_paket["model"], dogrulama_df[ALTI_ORTALAMA])[:, 1]
    ana_sonuc = esige_gore_performans_hesapla(dogrulama_df[HEDEF].to_numpy(), ana_p, KARAR_ESIGI)
    assert np.isclose(sonuc_100["accuracy"], ana_sonuc["accuracy"], atol=1e-12)
    assert np.isclose(sonuc_100["f1_score"], ana_sonuc["f1"], atol=1e-12)
    tum_kayitlar.append(sonuc_100)

    tum_df = pd.DataFrame(tum_kayitlar).sort_values(["hedef_oran_yuzde", "tekrar_no"]).reset_index(drop=True)

    # Her eğitim oranı için ortalama, standart sapma, min ve maks özet tablosu oluştur
    ozet_satirlari = []
    metrik_sutunlari = [
        "gercek_kayit_sayisi",
        "gercek_oran_yuzde",
        "grup_sayisi",
        "sizinti_var_orani_yuzde",
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "tp",
        "tn",
        "fp",
        "fn",
    ]

    for oran_yuzde, grup in tum_df.groupby("hedef_oran_yuzde"):
        satir = {
            "hedef_oran_yuzde": int(oran_yuzde),
            "tekrar_sayisi": int(len(grup)),
        }
        for sutun in metrik_sutunlari:
            seri = grup[sutun].astype(float)
            satir[f"{sutun}_ort"] = float(seri.mean())
            satir[f"{sutun}_std"] = float(seri.std(ddof=1)) if len(seri) > 1 else 0.0
            satir[f"{sutun}_min"] = float(seri.min())
            satir[f"{sutun}_maks"] = float(seri.max())
        ozet_satirlari.append(satir)

    ozet_df = pd.DataFrame(ozet_satirlari)
    return tum_df, ozet_df


def sonuclari_yazdir_ve_kaydet(tum_df, ozet_df):
    for oran_yuzde in [40, 60, 80, 100]:
        alt = tum_df[tum_df["hedef_oran_yuzde"] == oran_yuzde].copy()
        baslik_yazdir(f"EĞİTİM ORANI %{oran_yuzde} — TEKRAR BAZLI DOĞRULAMA SONUÇLARI (n_doğrulama = 518, Eşik = 0.30)")
        for s in ["accuracy", "precision", "recall", "f1_score"]:
            alt[s] = (alt[s] * 100).round(2)
        print(
            alt[
                [
                    "tekrar_no",
                    "rastgele_tohum",
                    "gercek_kayit_sayisi",
                    "gercek_oran_yuzde",
                    "grup_sayisi",
                    "sizinti_var_orani_yuzde",
                    "accuracy",
                    "precision",
                    "recall",
                    "f1_score",
                    "tp",
                    "tn",
                    "fp",
                    "fn",
                ]
            ].to_string(index=False)
        )

    baslik_yazdir("ÖZET TABLO: EĞİTİM ORANLARINA GÖRE ORTALAMA, STD, MİN VE MAKS (DOĞRULAMA n = 518, EŞİK = 0.30)")
    gosterim = pd.DataFrame(
        {
            "Oran(%)": ozet_df["hedef_oran_yuzde"],
            "Tekrar": ozet_df["tekrar_sayisi"],
            "Kayıt(Ort±Std)": [
                f"{r['gercek_kayit_sayisi_ort']:.1f} ± {r['gercek_kayit_sayisi_std']:.1f} ({int(r['gercek_kayit_sayisi_min'])}-{int(r['gercek_kayit_sayisi_maks'])})"
                for _, r in ozet_df.iterrows()
            ],
            "Grup(Ort)": ozet_df["grup_sayisi_ort"].round(1),
            "Sızıntı%(Ort)": ozet_df["sizinti_var_orani_yuzde_ort"].round(2),
            "Acc(% Ort±Std)": [
                f"{r['accuracy_ort']*100:.2f} ± {r['accuracy_std']*100:.2f}" for _, r in ozet_df.iterrows()
            ],
            "Prec(% Ort±Std)": [
                f"{r['precision_ort']*100:.2f} ± {r['precision_std']*100:.2f}" for _, r in ozet_df.iterrows()
            ],
            "Rec(% Ort±Std)": [
                f"{r['recall_ort']*100:.2f} ± {r['recall_std']*100:.2f}" for _, r in ozet_df.iterrows()
            ],
            "F1(% Ort±Std)": [
                f"{r['f1_score_ort']*100:.2f} ± {r['f1_score_std']*100:.2f}" for _, r in ozet_df.iterrows()
            ],
            "TP(Ort)": ozet_df["tp_ort"].round(1),
            "TN(Ort)": ozet_df["tn_ort"].round(1),
            "FP(Ort)": ozet_df["fp_ort"].round(1),
            "FN(Ort)": ozet_df["fn_ort"].round(1),
        }
    )
    print(gosterim.to_string(index=False))

    SONUC_KLASORU.mkdir(parents=True, exist_ok=True)
    tum_df_csv = tum_df.copy()
    tum_df_csv["secilen_gruplar"] = tum_df_csv["secilen_gruplar"].apply(lambda g: ";".join(g))
    tum_df_csv.to_csv(TUM_DENEYLER_CSV, index=False, encoding="utf-8")
    ozet_df.to_csv(OZET_CSV, index=False, encoding="utf-8")

    json_icerik = {
        "analiz_adi": "Eğitim Verisi Miktarı Analizi (İç İçe Büyüyen Grup Alt Kümeleri)",
        "egitim_havuzu": "Mevcut Eğitim Kümesi (1.148 kayıt, 29 çalışma koşulu grubu: 556 Sızıntı Yok, 592 Sızıntı Var)",
        "degerlendirme_kumesi": "Sabit Doğrulama Kümesi (518 kayıt, 9 çalışma koşulu grubu: 332 Sızıntı Yok, 186 Sızıntı Var)",
        "test_kumesi_notu": "Bağımsız 539 kayıtlık Test kümesi bu analizde kesinlikle kullanılmamıştır.",
        "karar_esigi": KARAR_ESIGI,
        "kullanilan_oznitelikler": ALTI_ORTALAMA,
        "tekrar_tohumlari": TEKRAR_TOHUMLARI,
        "oran_ozetleri": ozet_df.to_dict(orient="records"),
        "tum_deneyler": tum_df.to_dict(orient="records"),
    }
    with open(SONUC_JSON, "w", encoding="utf-8") as f:
        json.dump(json_icerik, f, ensure_ascii=False, indent=2)

    print(f"\nSonuç dosyaları kaydedildi:\n  - {TUM_DENEYLER_CSV}\n  - {OZET_CSV}\n  - {SONUC_JSON}")


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    egitim_df, dogrulama_df = verileri_ve_yalitimi_dogrula()
    tum_df, ozet_df = deneyleri_calistir_ve_ozetle(egitim_df, dogrulama_df)
    sonuclari_yazdir_ve_kaydet(tum_df, ozet_df)


if __name__ == "__main__":
    main()

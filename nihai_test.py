"""
HydroGuard AI - Aşama 4B: Nihai test değerlendirmesi ve sonuçların kaydedilmesi

Doğrulama analizinde belirlenen 0.30 birincil karar eşiği ile kaydedilmiş
GaussianNB modelini korunan 539 kayıtlık Test kümesi üzerinde değerlendirir ve
sonuçları sonuclar/nihai_test_sonuclari.json dosyasına kaydeder.

Model yeniden eğitilmez ve test sonuçlarına bakılarak eşik değiştirilmez.

Çalıştırma:  .venv\\Scripts\\python.exe nihai_test.py
"""

import json
import sys
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd

from esik_analizi import esige_gore_performans_hesapla, sinif_olasiliklarini_hesapla

PROJE_KLASORU = Path(__file__).resolve().parent
VERI_DOSYASI = PROJE_KLASORU / "veri" / "islenmis" / "ozellikler.csv"
KUME_DOSYASI = PROJE_KLASORU / "veri" / "islenmis" / "kume_ayrimi.csv"
MODEL_DOSYASI = PROJE_KLASORU / "modeller" / "hydroguard_model.joblib"
SONUC_DOSYASI = PROJE_KLASORU / "sonuclar" / "nihai_test_sonuclari.json"

HEDEF = "sizinti"
NIHAI_ESIK = 0.30
VARSAYILAN_ESIK = 0.50


def baslik_yazdir(metin):
    print("\n" + "=" * 78)
    print(metin)
    print("=" * 78)


def test_verisini_ve_modeli_dogrula():
    paket = joblib.load(MODEL_DOSYASI)
    model = paket["model"]
    ozellik_sirasi = paket["ozellik_sirasi"]
    assert len(ozellik_sirasi) == 6, f"Beklenen öznitelik sayısı 6, gelen: {len(ozellik_sirasi)}"

    ozellikler = pd.read_csv(VERI_DOSYASI)
    kume_ayrimi = pd.read_csv(KUME_DOSYASI)
    assert (ozellikler["dongu_no"] == kume_ayrimi["dongu_no"]).all()

    # Küme kesişimsizliği ve grup yalıtımı kontrolleri
    kumeler = {
        ad: ozellikler.loc[kume_ayrimi["kume"] == ad].reset_index(drop=True)
        for ad in ["egitim", "dogrulama", "test"]
    }
    for k1, k2 in [("egitim", "dogrulama"), ("egitim", "test"), ("dogrulama", "test")]:
        assert len(set(kumeler[k1]["dongu_no"]) & set(kumeler[k2]["dongu_no"])) == 0
        assert len(set(kumeler[k1]["grup_kimligi"]) & set(kumeler[k2]["grup_kimligi"])) == 0

    test_tablosu = kumeler["test"]
    dogrulama_tablosu = kumeler["dogrulama"]

    # Beklenen test kümesi sayıları uyuşmazsa değerlendirmeye geçmeden dur
    assert len(test_tablosu) == 539, f"Test kayıt sayısı 539 olmalı, gelen: {len(test_tablosu)}"
    assert test_tablosu["grup_kimligi"].nunique() == 10
    assert int((test_tablosu[HEDEF] == 0).sum()) == 333
    assert int((test_tablosu[HEDEF] == 1).sum()) == 206

    baslik_yazdir("1. NİHAİ TEST KÜMESİ DOĞRULAMA KONTROLLERİ")
    print(f"Model dosyası       : {MODEL_DOSYASI}")
    print(f"Öznitelikler (6)    : {ozellik_sirasi}")
    print(f"Test kayıt sayısı   : {len(test_tablosu)} (333 sızıntı yok, 206 sızıntı var)")
    print(f"Test grup sayısı    : {test_tablosu['grup_kimligi'].nunique()} (Eğitim ve Doğrulama ile 0 ortak grup)")

    return model, ozellik_sirasi, test_tablosu, dogrulama_tablosu


def test_performansini_hesapla(model, ozellik_sirasi, test_tablosu, dogrulama_tablosu):
    # Yalnızca 6 sayısal öznitelik modele verilir
    test_olasilik = sinif_olasiliklarini_hesapla(model, test_tablosu[ozellik_sirasi])[:, 1]
    test_hedef = test_tablosu[HEDEF].to_numpy()
    test_sonuc = esige_gore_performans_hesapla(test_hedef, test_olasilik, NIHAI_ESIK)

    # Karşılaştırma amacıyla doğrulama kümesinin 0.50 ve 0.30 sonuçları da hesaplanır
    dog_olasilik = sinif_olasiliklarini_hesapla(model, dogrulama_tablosu[ozellik_sirasi])[:, 1]
    dog_hedef = dogrulama_tablosu[HEDEF].to_numpy()
    dog_050 = esige_gore_performans_hesapla(dog_hedef, dog_olasilik, VARSAYILAN_ESIK)
    dog_030 = esige_gore_performans_hesapla(dog_hedef, dog_olasilik, NIHAI_ESIK)

    baslik_yazdir(f"2. NİHAİ TEST SONUÇLARI (n = 539, Sabit Karar Eşiği = {NIHAI_ESIK:.2f})")
    print(f"Accuracy  (Doğruluk)   : {test_sonuc['accuracy']:.4f}  (%{test_sonuc['accuracy']*100:.2f})")
    print(f"Precision (Kesinlik)   : {test_sonuc['precision']:.4f}  (%{test_sonuc['precision']*100:.2f})")
    print(f"Recall    (Duyarlılık) : {test_sonuc['recall']:.4f}  (%{test_sonuc['recall']*100:.2f})")
    print(f"F1-Score               : {test_sonuc['f1']:.4f}  (%{test_sonuc['f1']*100:.2f})")
    print("\nConfusion Matrix (Satır: Gerçek, Sütun: Tahmin):")
    print(f"  TN (Doğru Sızıntı Yok) : {test_sonuc['tn']:>4}")
    print(f"  FP (Yanlış Pozitif)    : {test_sonuc['fp']:>4}")
    print(f"  FN (Yanlış Negatif)    : {test_sonuc['fn']:>4}")
    print(f"  TP (Doğru Sızıntı Var) : {test_sonuc['tp']:>4}")

    baslik_yazdir("3. DOĞRULAMA İLE NİHAİ TEST KARŞILAŞTIRMASI")
    karsilastirma = pd.DataFrame(
        [
            {"kume": "Doğrulama (n=518)", **dog_050},
            {"kume": "Doğrulama (n=518)", **dog_030},
            {"kume": "Nihai Test (n=539)", **test_sonuc},
        ]
    )
    for sutun in ["accuracy", "precision", "recall", "f1"]:
        karsilastirma[sutun] = (karsilastirma[sutun] * 100).round(2)
    print(
        karsilastirma[["kume", "esik", "accuracy", "precision", "recall", "f1", "tp", "tn", "fp", "fn"]].to_string(
            index=False
        )
    )

    return test_olasilik, test_sonuc, dog_050, dog_030


def test_kararlilik_bayragi_analizi(test_tablosu, test_olasilik):
    baslik_yazdir(f"4. TEST KÜMESİNDE KARARLILIK BAYRAĞI ANALİZİ (Eşik = {NIHAI_ESIK:.2f})")
    alt_sonuclar = {}
    satirlar = []
    for bayrak in [0, 1]:
        maske = (test_tablosu["kararlilik_bayragi"] == bayrak).to_numpy()
        alt_hedef = test_tablosu.loc[maske, HEDEF].to_numpy()
        alt_olasilik = test_olasilik[maske]
        sonuc = esige_gore_performans_hesapla(alt_hedef, alt_olasilik, NIHAI_ESIK)
        gercek_0 = int((alt_hedef == 0).sum())
        gercek_1 = int((alt_hedef == 1).sum())
        alt_sonuclar[f"bayrak_{bayrak}"] = {
            "kayit_sayisi": len(alt_hedef),
            "gercek_sizinti_yok_0": gercek_0,
            "gercek_sizinti_var_1": gercek_1,
            **sonuc,
        }
        satirlar.append(
            {
                "bayrak": bayrak,
                "kayit": len(alt_hedef),
                "gercek_0": gercek_0,
                "gercek_1": gercek_1,
                "acc(%)": round(sonuc["accuracy"] * 100, 2),
                "prec(%)": round(sonuc["precision"] * 100, 2),
                "rec(%)": round(sonuc["recall"] * 100, 2),
                "f1(%)": round(sonuc["f1"] * 100, 2),
                "tp": sonuc["tp"],
                "tn": sonuc["tn"],
                "fp": sonuc["fp"],
                "fn": sonuc["fn"],
            }
        )

    print(pd.DataFrame(satirlar).set_index("bayrak").to_string())

    # Orijinal sızıntı seviyelerine (0=yok, 1=zayıf, 2=ciddi) göre yakalama oranları
    tahminler = (test_olasilik >= NIHAI_ESIK).astype(int)
    print("\nOrijinal sızıntı seviyelerine göre 0.30 eşiğinde tahmin dağılımı:")
    orijinal_dagilim = pd.crosstab(
        test_tablosu["pompa_sizintisi_orijinal"],
        pd.Series(tahminler, name="tahmin"),
        margins=True,
    )
    print(orijinal_dagilim.to_string())
    return alt_sonuclar


def sonuclari_kaydet(ozellik_sirasi, test_sonuc, alt_sonuclar, dog_050, dog_030):
    def metrik_sozlugu(sonuc):
        return {
            "accuracy": round(sonuc["accuracy"], 6),
            "precision": round(sonuc["precision"], 6),
            "recall": round(sonuc["recall"], 6),
            "f1_score": round(sonuc["f1"], 6),
            "tp": sonuc["tp"],
            "tn": sonuc["tn"],
            "fp": sonuc["fp"],
            "fn": sonuc["fn"],
        }

    icerik = {
        "model_adi": "Gaussian Naive Bayes (GaussianNB)",
        "kullanilan_oznitelikler": ozellik_sirasi,
        "test_kayit_sayisi": 539,
        "test_grup_sayisi": 10,
        "test_sinif_dagilimi": {"sizinti_yok_0": 333, "sizinti_var_1": 206},
        "nihai_karar_esigi": NIHAI_ESIK,
        "test_metrikleri": metrik_sozlugu(test_sonuc),
        "kararlilik_bayragi_alt_gruplari": {
            etiket: {
                "kayit_sayisi": veri["kayit_sayisi"],
                "gercek_sizinti_yok_0": veri["gercek_sizinti_yok_0"],
                "gercek_sizinti_var_1": veri["gercek_sizinti_var_1"],
                **metrik_sozlugu(veri),
            }
            for etiket, veri in alt_sonuclar.items()
        },
        "dogrulama_karsilastirma": {
            "kayit_sayisi": 518,
            "esik_0_50": metrik_sozlugu(dog_050),
            "esik_0_30": metrik_sozlugu(dog_030),
        },
        "degerlendirme_tarihi": datetime.now().isoformat(timespec="seconds"),
        "aciklamalar": {
            "veri_ayrimi": "B yöntemi (48 çalışma koşulu grubu: soğutucu+valf+akümülatör), StratifiedGroupKFold (random_state=42)",
            "esik_secimi": "0.30 kararı test sonuçları görülmeden doğrulama analizine dayanarak sabitlenmiştir.",
            "olasilik_uyarisi": (
                "GaussianNB sınıf olasılıkları yüksek öznitelik korelasyonu (PS1-PS2) nedeniyle "
                "kesin fiziksel arıza olasılığı olarak doğrulanmamıştır; karar skoru olarak yorumlanmalıdır."
            ),
        },
    }

    SONUC_DOSYASI.parent.mkdir(parents=True, exist_ok=True)
    with open(SONUC_DOSYASI, "w", encoding="utf-8") as dosya:
        json.dump(icerik, dosya, ensure_ascii=False, indent=2)

    # Kaydedilen JSON dosyası geri okunarak doğrulama yapılır
    with open(SONUC_DOSYASI, encoding="utf-8") as dosya:
        okunan = json.load(dosya)
    assert okunan["nihai_karar_esigi"] == NIHAI_ESIK
    assert okunan["test_kayit_sayisi"] == 539

    baslik_yazdir("5. SONUÇLARIN KAYDEDİLMESİ")
    print(f"Dosya kaydedildi ve doğrulandı: {SONUC_DOSYASI}")


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    model, ozellik_sirasi, test_tablosu, dogrulama_tablosu = test_verisini_ve_modeli_dogrula()
    test_olasilik, test_sonuc, dog_050, dog_030 = test_performansini_hesapla(
        model, ozellik_sirasi, test_tablosu, dogrulama_tablosu
    )
    alt_sonuclar = test_kararlilik_bayragi_analizi(test_tablosu, test_olasilik)
    sonuclari_kaydet(ozellik_sirasi, test_sonuc, alt_sonuclar, dog_050, dog_030)


if __name__ == "__main__":
    main()

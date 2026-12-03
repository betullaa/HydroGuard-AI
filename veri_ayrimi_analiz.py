"""
HydroGuard AI - Aşama 3A: Veri ayrımı stratejisinin analizi ve doğrulanması

Bu dosya yalnızca veri ayrımı stratejilerini (B yöntemi: 48 koşul grubu ve
Ardışık deney blokları yöntemi) mevcut ozellikler.csv üzerinde analiz eder.
Model eğitmez, performans hesaplamaz ve ozellikler.csv dosyasını değiştirmez.

Çalıştırma:  .venv\\Scripts\\python.exe veri_ayrimi_analiz.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

# Windows konsolunda Türkçe karakterlerin doğru görünmesi için
sys.stdout.reconfigure(encoding="utf-8")

PROJE_KLASORU = Path(__file__).resolve().parent
VERI_DOSYASI = PROJE_KLASORU / "veri" / "islenmis" / "ozellikler.csv"

MODEL_GIRDILERI = [
    "PS1_ortalama",
    "PS2_ortalama",
    "FS1_ortalama",
    "EPS1_ortalama",
    "TS1_ortalama",
    "VS1_ortalama",
]
HEDEF = "sizinti"
BUYUK_GRUPLAR = ["S3-V100-A130", "S20-V100-A90", "S100-V100-A90"]


def baslik_yazdir(metin):
    print("\n" + "=" * 75)
    print(metin)
    print("=" * 75)


def ardisik_bloklari_olustur(tablo, blok_sutunlari):
    # Seçilen koşul sütunlarından herhangi biri bir önceki döngüden farklıysa yeni blok başlar
    degisim = tablo[blok_sutunlari].ne(tablo[blok_sutunlari].shift()).any(axis=1)
    return "BLOK_" + degisim.cumsum().astype(str)


def iki_asamali_gruplu_ayir(tablo, grup_sutunu, tohum=42):
    # 1. adım: Verinin yaklaşık %20'sini (5 katmandan 1'ini) test kümesi olarak ayır
    sgkf_test = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=tohum)
    gelistirme_indeks, test_indeks = next(
        sgkf_test.split(tablo[MODEL_GIRDILERI], tablo[HEDEF], tablo[grup_sutunu])
    )

    # 2. adım: Kalan verinin yaklaşık %25'ini (4 katmandan 1'ini) doğrulama kümesi olarak ayır
    gelistirme_tablosu = tablo.iloc[gelistirme_indeks]
    sgkf_dogrulama = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=tohum)
    egitim_alt, dogrulama_alt = next(
        sgkf_dogrulama.split(
            gelistirme_tablosu[MODEL_GIRDILERI],
            gelistirme_tablosu[HEDEF],
            gelistirme_tablosu[grup_sutunu],
        )
    )

    egitim_indeks = gelistirme_indeks[egitim_alt]
    dogrulama_indeks = gelistirme_indeks[dogrulama_alt]
    return egitim_indeks, dogrulama_indeks, test_indeks


def ayrim_butunlugunu_dogrula(tablo, egitim_indeks, dogrulama_indeks, test_indeks, grup_sutunu):
    # Hiçbir döngü kaybolmamalı ve aynı döngü birden fazla kümede yer almamalı
    tum_indeksler = np.concatenate([egitim_indeks, dogrulama_indeks, test_indeks])
    assert len(tum_indeksler) == len(tablo)
    assert len(set(egitim_indeks) & set(dogrulama_indeks)) == 0
    assert len(set(egitim_indeks) & set(test_indeks)) == 0
    assert len(set(dogrulama_indeks) & set(test_indeks)) == 0

    # Aynı grup veya blok farklı kümelere bölünmemeli
    egitim_gruplari = set(tablo.iloc[egitim_indeks][grup_sutunu])
    dogrulama_gruplari = set(tablo.iloc[dogrulama_indeks][grup_sutunu])
    test_gruplari = set(tablo.iloc[test_indeks][grup_sutunu])

    assert len(egitim_gruplari & dogrulama_gruplari) == 0
    assert len(egitim_gruplari & test_gruplari) == 0
    assert len(dogrulama_gruplari & test_gruplari) == 0


def kume_ozeti_olustur(tablo, indeksler, kume_adi, grup_sutunu):
    alt = tablo.iloc[indeksler]
    toplam = len(tablo)
    adet = len(alt)
    sizinti_var = int((alt[HEDEF] == 1).sum())
    sizinti_yok = int((alt[HEDEF] == 0).sum())
    orijinal = alt["pompa_sizintisi_orijinal"].value_counts().to_dict()
    bayrak_1 = int((alt["kararlilik_bayragi"] == 1).sum())
    buyukler = [g for g in BUYUK_GRUPLAR if g in set(alt["grup_kimligi"])]

    return {
        "kume": kume_adi,
        "kayit": adet,
        "oran_yuzde": round(adet / toplam * 100, 2),
        "grup_sayisi": alt[grup_sutunu].nunique(),
        "sizinti_yok_0": sizinti_yok,
        "sizinti_var_1": sizinti_var,
        "sizinti_var_yuzde": round(sizinti_var / adet * 100, 2),
        "orijinal_0": orijinal.get(0, 0),
        "orijinal_1": orijinal.get(1, 0),
        "orijinal_2": orijinal.get(2, 0),
        "bayrak_0": adet - bayrak_1,
        "bayrak_1": bayrak_1,
        "bayrak_1_yuzde": round(bayrak_1 / adet * 100, 2),
        "buyuk_gruplar": ",".join(buyukler) if buyukler else "-",
    }


def ayrim_tablosunu_yazdir(tablo, egitim_idx, dogrulama_idx, test_idx, grup_sutunu, aciklama):
    baslik_yazdir(aciklama)
    ayrim_butunlugunu_dogrula(tablo, egitim_idx, dogrulama_idx, test_idx, grup_sutunu)

    satirlar = [
        kume_ozeti_olustur(tablo, egitim_idx, "Egitim", grup_sutunu),
        kume_ozeti_olustur(tablo, dogrulama_idx, "Dogrulama", grup_sutunu),
        kume_ozeti_olustur(tablo, test_idx, "Test", grup_sutunu),
        kume_ozeti_olustur(tablo, tablo.index.to_numpy(), "TOPLAM", grup_sutunu),
    ]
    ozet = pd.DataFrame(satirlar).set_index("kume")
    print(
        ozet[
            ["kayit", "oran_yuzde", "grup_sayisi", "sizinti_yok_0", "sizinti_var_1", "sizinti_var_yuzde"]
        ].to_string()
    )
    print("\nOrijinal sınıflar (0/1/2), kararlılık bayrağı ve büyük gruplar:")
    print(
        ozet[
            ["orijinal_0", "orijinal_1", "orijinal_2", "bayrak_0", "bayrak_1", "bayrak_1_yuzde", "buyuk_gruplar"]
        ].to_string()
    )

    # Koşul örtüşmesi kontrolü: Aynı çalışma koşulu (grup_kimligi) farklı kümelere düştü mü?
    egitim_kosullari = set(tablo.iloc[egitim_idx]["grup_kimligi"])
    dogrulama_kosullari = set(tablo.iloc[dogrulama_idx]["grup_kimligi"])
    test_kosullari = set(tablo.iloc[test_idx]["grup_kimligi"])
    print(
        f"\nÇalışma koşulu (sogutucu+valf+akumulator) kesişimi -> "
        f"Eğitim∩Test: {len(egitim_kosullari & test_kosullari)}/48, "
        f"Eğitim∩Doğrulama: {len(egitim_kosullari & dogrulama_kosullari)}/48, "
        f"Doğrulama∩Test: {len(dogrulama_kosullari & test_kosullari)}/48"
    )


def sgkf_katman_davranisini_incele(tablo):
    baslik_yazdir("STRATIFIEDGROUPKFOLD(5) BEŞ KATMANININ TAMAMI — B YÖNTEMİ (48 GRUP)")
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    satirlar = []
    katmanlar = []
    for katman_no, (_, katman_idx) in enumerate(
        sgkf.split(tablo[MODEL_GIRDILERI], tablo[HEDEF], tablo["grup_kimligi"])
    ):
        satirlar.append(kume_ozeti_olustur(tablo, katman_idx, f"Katman_{katman_no}", "grup_kimligi"))
        katmanlar.append(katman_idx)
    katman_tablosu = pd.DataFrame(satirlar).set_index("kume")
    print(
        katman_tablosu[
            ["kayit", "oran_yuzde", "grup_sayisi", "sizinti_yok_0", "sizinti_var_1", "sizinti_var_yuzde", "bayrak_1_yuzde", "buyuk_gruplar"]
        ].to_string()
    )
    return katmanlar


def dengeli_katman_secimini_incele(tablo, katmanlar):
    baslik_yazdir("B YÖNTEMİ: 3 BÜYÜK GRUBUN ÜÇ KÜMEYE BİRER ADET DAĞILDIĞI KATMAN SEÇİMİ")
    # Her kümede tam 1 büyük grup bulunan (Eğitim=1, Doğrulama=1, Test=1) ilk katman kombinasyonunu incele
    secilen_ayrim = None
    for test_no in range(5):
        test_idx = katmanlar[test_no]
        test_buyuk = [g for g in BUYUK_GRUPLAR if g in set(tablo.iloc[test_idx]["grup_kimligi"])]
        if len(test_buyuk) != 1:
            continue
        gelistirme_idx = np.concatenate([katmanlar[i] for i in range(5) if i != test_no])
        gel_tablo = tablo.iloc[gelistirme_idx]
        sgkf4 = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=42)
        for dog_no, (eg_alt, dog_alt) in enumerate(
            sgkf4.split(gel_tablo[MODEL_GIRDILERI], gel_tablo[HEDEF], gel_tablo["grup_kimligi"])
        ):
            eg_idx = gelistirme_idx[eg_alt]
            dog_idx = gelistirme_idx[dog_alt]
            eg_buyuk = [g for g in BUYUK_GRUPLAR if g in set(tablo.iloc[eg_idx]["grup_kimligi"])]
            dog_buyuk = [g for g in BUYUK_GRUPLAR if g in set(tablo.iloc[dog_idx]["grup_kimligi"])]
            print(
                f"Aday (Test=Katman_{test_no}, Dog=Katman_{dog_no}): "
                f"Oranlar=({len(eg_idx)/len(tablo)*100:.1f}% / {len(dog_idx)/len(tablo)*100:.1f}% / {len(test_idx)/len(tablo)*100:.1f}%) | "
                f"Sızıntı=({tablo.iloc[eg_idx][HEDEF].mean()*100:.1f}% / {tablo.iloc[dog_idx][HEDEF].mean()*100:.1f}% / {tablo.iloc[test_idx][HEDEF].mean()*100:.1f}%) | "
                f"Büyük grup sayısı=(E:{len(eg_buyuk)}, D:{len(dog_buyuk)}, T:{len(test_buyuk)})"
            )
            if secilen_ayrim is None and len(eg_buyuk) == 1 and len(dog_buyuk) == 1:
                secilen_ayrim = (eg_idx, dog_idx, test_idx, test_no, dog_no)

    if secilen_ayrim is not None:
        eg_idx, dog_idx, test_idx, test_no, dog_no = secilen_ayrim
        ayrim_tablosunu_yazdir(
            tablo,
            eg_idx,
            dog_idx,
            test_idx,
            "grup_kimligi",
            f"1B) B YÖNTEMİ — DENGELİ KATMAN SEÇİMİ (Test=Katman_{test_no}, Doğrulama=Katman_{dog_no})",
        )


def main():
    tablo = pd.read_csv(VERI_DOSYASI)
    print(f"Okunan veri: {VERI_DOSYASI} ({tablo.shape[0]} satır x {tablo.shape[1]} sütun)")

    # İki farklı ardışık blok tanımı incelenir
    tablo["ardisik_blok_3kosul"] = ardisik_bloklari_olustur(tablo, ["sogutucu", "valf", "akumulator"])
    tablo["ardisik_blok_4kosul"] = ardisik_bloklari_olustur(
        tablo, ["sogutucu", "valf", "pompa_sizintisi_orijinal", "akumulator"]
    )

    baslik_yazdir("GRUP VE ARDIŞIK BLOK BOYUTLARI ÖZETİ")
    for sutun, ad in [
        ("grup_kimligi", "B Yöntemi (soğutucu+valf+akümülatör grubu)"),
        ("ardisik_blok_3kosul", "Ardışık Blok (3 çalışma koşulu değiştiğinde yeni blok)"),
        ("ardisik_blok_4kosul", "Ardışık Blok (4 koşul: çalışma koşulu veya sızıntı değiştiğinde yeni blok)"),
    ]:
        boyutlar = tablo.groupby(sutun).size().sort_values(ascending=False)
        print(
            f"{ad}:\n  Sayı: {boyutlar.size}, min: {boyutlar.min()}, "
            f"medyan: {int(boyutlar.median())}, ortalama: {boyutlar.mean():.2f}, "
            f"maks: {boyutlar.max()} | En büyük 5: {boyutlar.head(5).tolist()}"
        )

    katmanlar = sgkf_katman_davranisini_incele(tablo)

    eg_b, dog_b, te_b = iki_asamali_gruplu_ayir(tablo, "grup_kimligi", tohum=42)
    ayrim_tablosunu_yazdir(
        tablo, eg_b, dog_b, te_b, "grup_kimligi",
        "1A) B YÖNTEMİ (48 KOŞUL GRUBU) — VARSAYILAN İLK KATMAN (random_state=42)",
    )

    dengeli_katman_secimini_incele(tablo, katmanlar)

    eg_3k, dog_3k, te_3k = iki_asamali_gruplu_ayir(tablo, "ardisik_blok_3kosul", tohum=42)
    ayrim_tablosunu_yazdir(
        tablo, eg_3k, dog_3k, te_3k, "ardisik_blok_3kosul",
        "2A) ARDIŞIK BLOK YÖNTEMİ (3 ÇALIŞMA KOŞULU BAZLI — 158 BLOK, random_state=42)",
    )

    eg_4k, dog_4k, te_4k = iki_asamali_gruplu_ayir(tablo, "ardisik_blok_4kosul", tohum=42)
    ayrim_tablosunu_yazdir(
        tablo, eg_4k, dog_4k, te_4k, "ardisik_blok_4kosul",
        "2B) ARDIŞIK BLOK YÖNTEMİ (4 KOŞUL BAZLI — 194 BLOK, random_state=42)",
    )


if __name__ == "__main__":
    main()

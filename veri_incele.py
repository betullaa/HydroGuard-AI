"""
HydroGuard AI - Aşama 1: Ham veri inceleme

Bu dosya model eğitmez ve veriyi ayırmaz. Yalnızca UCI "Condition Monitoring of
Hydraulic Systems" veri setinin ham dosyalarını okuyup kontrol eder ve rapor yazdırır.

Çalıştırma:  .venv\\Scripts\\python.exe veri_incele.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Windows konsolunda Türkçe karakterlerin doğru görünmesi için
sys.stdout.reconfigure(encoding="utf-8")

HAM_VERI_KLASORU = Path(__file__).resolve().parent / "veri" / "ham"
BEKLENEN_DONGU_SAYISI = 2205
DONGU_SURESI_SN = 60

# Seçilen sensörler: dosya adı -> (ölçüm, birim, örnekleme frekansı [Hz])
SECILEN_SENSORLER = {
    "PS1": ("Basınç", "bar", 100),
    "PS2": ("Basınç", "bar", 100),
    "FS1": ("Hacimsel akış", "l/min", 10),
    "EPS1": ("Motor gücü", "W", 100),
    "TS1": ("Sıcaklık", "°C", 1),
    "VS1": ("Titreşim", "mm/s", 1),
}

PROFIL_SUTUNLARI = ["sogutucu", "valf", "pompa_sizintisi", "akumulator", "kararlilik_bayragi"]
KOSUL_SUTUNLARI = ["sogutucu", "valf", "pompa_sizintisi", "akumulator"]
CALISMA_KOSULU_SUTUNLARI = ["sogutucu", "valf", "akumulator"]

# Resmî dokümantasyonda belirtilen geçerli değerler
GECERLI_PROFIL_DEGERLERI = {
    "sogutucu": {3, 20, 100},
    "valf": {100, 90, 80, 73},
    "pompa_sizintisi": {0, 1, 2},
    "akumulator": {130, 115, 100, 90},
    "kararlilik_bayragi": {0, 1},
}


def baslik_yazdir(metin):
    print("\n" + "=" * 70)
    print(metin)
    print("=" * 70)


def dosya_listesini_incele():
    baslik_yazdir("1. HAM VERİ DOSYALARI")
    dosyalar = sorted(HAM_VERI_KLASORU.glob("*.txt"))
    for dosya in dosyalar:
        boyut_mb = dosya.stat().st_size / (1024 * 1024)
        print(f"{dosya.name:<20} {boyut_mb:>8.2f} MB")
    print(f"Toplam .txt dosyası: {len(dosyalar)}")


def sensor_dosyasini_oku(sensor_adi):
    # Dosyalar başlıksız ve sekme (tab) ile ayrılmış sayısal matrislerdir
    return pd.read_csv(HAM_VERI_KLASORU / f"{sensor_adi}.txt", sep="\t", header=None)


def sensor_dosyasini_kontrol_et(sensor_adi, olcum, birim, frekans):
    veri = sensor_dosyasini_oku(sensor_adi)
    beklenen_sutun = frekans * DONGU_SURESI_SN
    degerler = veri.to_numpy(dtype=float)
    dongu_ortalamalari = degerler.mean(axis=1)

    return {
        "sensor": sensor_adi,
        "olcum": olcum,
        "birim": birim,
        "frekans_hz": frekans,
        "satir": veri.shape[0],
        "sutun": veri.shape[1],
        "beklenen_sutun": beklenen_sutun,
        "boyut_uygun": veri.shape == (BEKLENEN_DONGU_SAYISI, beklenen_sutun),
        "tum_sutunlar_sayisal": all(pd.api.types.is_numeric_dtype(t) for t in veri.dtypes),
        "eksik_deger": int(veri.isna().sum().sum()),
        "sonsuz_deger": int(np.isinf(degerler).sum()),
        "negatif_deger": int((degerler < 0).sum()),
        "ham_min": degerler.min(),
        "ham_maks": degerler.max(),
        "ortalama_min": dongu_ortalamalari.min(),
        "ortalama_maks": dongu_ortalamalari.max(),
    }


def sensorleri_incele():
    baslik_yazdir("2. SEÇİLEN 6 SENSÖRÜN YAPISI VE GEÇERLİLİK KONTROLÜ")
    sonuclar = [
        sensor_dosyasini_kontrol_et(ad, olcum, birim, frekans)
        for ad, (olcum, birim, frekans) in SECILEN_SENSORLER.items()
    ]
    tablo = pd.DataFrame(sonuclar).set_index("sensor")

    print(tablo[["olcum", "birim", "frekans_hz", "satir", "sutun", "beklenen_sutun", "boyut_uygun"]].to_string())
    print()
    print(tablo[["tum_sutunlar_sayisal", "eksik_deger", "sonsuz_deger", "negatif_deger"]].to_string())
    print()
    print("Değer aralıkları (ham ölçümler ve döngü ortalamaları):")
    print(tablo[["birim", "ham_min", "ham_maks", "ortalama_min", "ortalama_maks"]].round(3).to_string())
    return tablo


def profili_oku():
    profil = pd.read_csv(HAM_VERI_KLASORU / "profile.txt", sep="\t", header=None, names=PROFIL_SUTUNLARI)
    profil.index.name = "dongu_no"
    return profil


def profili_kontrol_et(profil):
    baslik_yazdir("3. PROFILE.TXT YAPISI VE GEÇERLİLİK KONTROLÜ")
    print(f"Boyut: {profil.shape[0]} satır x {profil.shape[1]} sütun")
    print(f"Veri türleri: {dict(profil.dtypes.astype(str))}")
    print(f"Eksik değer: {int(profil.isna().sum().sum())}")
    for sutun, gecerli_degerler in GECERLI_PROFIL_DEGERLERI.items():
        gecersiz_sayisi = int((~profil[sutun].isin(gecerli_degerler)).sum())
        print(f"{sutun:<20} gözlenen: {sorted(profil[sutun].unique().tolist())}  geçersiz: {gecersiz_sayisi}")


def hedefi_ikili_yap(pompa_sizintisi):
    # 0 -> 0 (sızıntı yok), 1 ve 2 -> 1 (sızıntı var)
    return (pompa_sizintisi > 0).astype(int)


def oran_tablosu(seri):
    return pd.DataFrame({"kayit": seri.value_counts().sort_index(),
                         "yuzde": (seri.value_counts(normalize=True).sort_index() * 100).round(2)})


def sinif_dagilimini_incele(profil):
    baslik_yazdir("4. POMPA SIZINTISI SINIF DAĞILIMI")
    print("Orijinal sınıflar (0 = yok, 1 = zayıf, 2 = ciddi):")
    print(oran_tablosu(profil["pompa_sizintisi"]).to_string())
    print("\nİkili hedef (0 = sızıntı yok, 1 = sızıntı var):")
    print(oran_tablosu(profil["sizinti"]).to_string())


def kararlilik_bayragini_incele(profil):
    baslik_yazdir("5. KARARLILIK BAYRAĞI (0 = kararlı, 1 = henüz kararlı olmayabilir)")
    print(oran_tablosu(profil["kararlilik_bayragi"]).to_string())
    print("\nBayrak x orijinal sızıntı sınıfı:")
    print(pd.crosstab(profil["kararlilik_bayragi"], profil["pompa_sizintisi"], margins=True).to_string())
    print("\nBayrak x ikili hedef (satır yüzdesi):")
    print((pd.crosstab(profil["kararlilik_bayragi"], profil["sizinti"], normalize="index") * 100).round(2).to_string())

    # Bayrağın deney sırasındaki konumu: aynı koşul bloğunun başında mı toplanıyor?
    blok_ici_sira = profil.groupby("blok_no").cumcount()
    print("\nBayrak = 1 olan döngülerin blok içindeki sırası (0 = bloğun ilk döngüsü):")
    print(blok_ici_sira[profil["kararlilik_bayragi"] == 1].describe().round(1).to_string())


def ardisik_bloklari_ekle(profil):
    # Koşul sütunlarından herhangi biri bir önceki döngüden farklıysa yeni blok başlar
    kosul_degisti = profil[KOSUL_SUTUNLARI].ne(profil[KOSUL_SUTUNLARI].shift()).any(axis=1)
    profil["blok_no"] = kosul_degisti.cumsum()
    return profil


def kosul_degisim_sikligini_incele(profil):
    baslik_yazdir("6. DENEY SIRASINDA KOŞULLARIN DEĞİŞİM SIKLIĞI")
    for sutun in KOSUL_SUTUNLARI:
        degisim_sayisi = int(profil[sutun].ne(profil[sutun].shift()).sum() - 1)
        tek_sutun_bloklari = profil[sutun].ne(profil[sutun].shift()).cumsum()
        uzunluklar = tek_sutun_bloklari.value_counts()
        print(f"{sutun:<16} değişim sayısı: {degisim_sayisi:>5}   "
              f"sabit kalma süresi (döngü) min/medyan/maks: "
              f"{uzunluklar.min()}/{int(uzunluklar.median())}/{uzunluklar.max()}")


def ardisik_bloklari_incele(profil):
    baslik_yazdir("7. ARDIŞIK BLOK ANALİZİ (4 koşulun tamamı sabit kalan döngü dizileri)")
    blok_uzunluklari = profil.groupby("blok_no").size()
    print(f"Ardışık blok sayısı: {blok_uzunluklari.size}")
    print("Blok uzunluğu (döngü) istatistikleri:")
    print(blok_uzunluklari.describe().round(2).to_string())
    print("\nEn uzun 10 blok:")
    ilk_satirlar = profil.groupby("blok_no").head(1).set_index("blok_no")[KOSUL_SUTUNLARI]
    print(ilk_satirlar.assign(uzunluk=blok_uzunluklari).sort_values("uzunluk", ascending=False).head(10).to_string())
    print("\nİlk 15 blok (deney sırası):")
    print(ilk_satirlar.assign(uzunluk=blok_uzunluklari).head(15).to_string())


def kosul_gruplarini_incele(profil, grup_sutunlari, aciklama):
    baslik_yazdir(f"8. KOŞUL GRUPLARI — {aciklama}")
    gruplar = profil.groupby(grup_sutunlari)
    grup_boyutlari = gruplar.size()
    print(f"Grup anahtarı: {grup_sutunlari}")
    print(f"Gözlenen grup sayısı: {grup_boyutlari.size}")
    print("Grup büyüklüğü (döngü) istatistikleri:")
    print(grup_boyutlari.describe().round(2).to_string())

    # Aynı koşul dosyada birden fazla ayrı blokta tekrar ediyor mu?
    grup_basina_blok = gruplar["blok_no"].nunique()
    print(f"Birden fazla ardışık bloğa dağılmış grup sayısı: {int((grup_basina_blok > 1).sum())}")
    print(f"Grup başına blok sayısı min/medyan/maks: "
          f"{grup_basina_blok.min()}/{int(grup_basina_blok.median())}/{grup_basina_blok.max()}")

    # Grupların hedef etiket açısından saf mı karışık mı olduğu
    sinif_sayisi = gruplar["sizinti"].nunique()
    print(f"Tek sınıflı (saf) grup: {int((sinif_sayisi == 1).sum())}   "
          f"iki sınıflı (karışık) grup: {int((sinif_sayisi > 1).sum())}")
    saf_gruplar = sinif_sayisi[sinif_sayisi == 1].index
    if len(saf_gruplar) > 0:
        saf_etiketler = gruplar["sizinti"].first().loc[saf_gruplar]
        print(f"Saf grupların etiket dağılımı: {saf_etiketler.value_counts().sort_index().to_dict()}")
    return grup_boyutlari


def main():
    print("HydroGuard AI - Aşama 1: Ham veri inceleme raporu")
    dosya_listesini_incele()
    sensorleri_incele()

    profil = profili_oku()
    profili_kontrol_et(profil)
    profil["sizinti"] = hedefi_ikili_yap(profil["pompa_sizintisi"])
    profil = ardisik_bloklari_ekle(profil)

    sinif_dagilimini_incele(profil)
    kararlilik_bayragini_incele(profil)
    kosul_degisim_sikligini_incele(profil)
    ardisik_bloklari_incele(profil)
    kosul_gruplarini_incele(profil, KOSUL_SUTUNLARI, "Önerilen anahtar (pompa sızıntısı dahil)")
    kosul_gruplarini_incele(profil, CALISMA_KOSULU_SUTUNLARI, "Alternatif anahtar (pompa sızıntısı hariç)")

    baslik_yazdir("İNCELEME TAMAMLANDI")


if __name__ == "__main__":
    main()

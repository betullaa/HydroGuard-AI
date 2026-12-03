"""
HydroGuard AI - Aşama 2: Veri hazırlama ve öznitelik çıkarımı

Ham sensör dosyalarından her çalışma döngüsü için ortalama değer hesaplar,
hedef değişkeni ikili hale getirir, grup kimliğini ekler ve sonucu
veri/islenmis/ozellikler.csv dosyasına kaydeder.

Bu dosya model eğitmez ve veriyi eğitim/doğrulama/test olarak ayırmaz.

Çalıştırma:  .venv\\Scripts\\python.exe veri_hazirla.py
"""

import math
import sys
from itertools import islice
from pathlib import Path

import numpy as np
import pandas as pd

# Windows konsolunda Türkçe karakterlerin doğru görünmesi için
sys.stdout.reconfigure(encoding="utf-8")

PROJE_KLASORU = Path(__file__).resolve().parent
HAM_VERI_KLASORU = PROJE_KLASORU / "veri" / "ham"
CIKTI_DOSYASI = PROJE_KLASORU / "veri" / "islenmis" / "ozellikler.csv"
BEKLENEN_DONGU_SAYISI = 2205

# Sensör adı -> döngü başına beklenen ölçüm sayısı (örnekleme frekansı x 60 sn)
SENSORLER = {"PS1": 6000, "PS2": 6000, "FS1": 600, "EPS1": 6000, "TS1": 60, "VS1": 60}

# CSV sütunlarının rolleri
MODEL_GIRDILERI = [f"{sensor}_ortalama" for sensor in SENSORLER]
HEDEF = "sizinti"
METAVERI = ["dongu_no", "pompa_sizintisi_orijinal", "sogutucu", "valf", "akumulator",
            "kararlilik_bayragi", "grup_kimligi"]
GRUP_SUTUNLARI = ["sogutucu", "valf", "akumulator"]

PROFIL_SUTUNLARI = ["sogutucu", "valf", "pompa_sizintisi_orijinal", "akumulator", "kararlilik_bayragi"]
KONTROL_DONGULERI = [0, 500, 1102, 1750, 2204]


def baslik_yazdir(metin):
    print("\n" + "=" * 70)
    print(metin)
    print("=" * 70)


def sensor_ortalamasini_hesapla(sensor_adi, beklenen_olcum_sayisi):
    # Dosya okunur, her satırın (döngünün) ortalaması alınır; ham matris fonksiyon bitince bellekten silinir
    ham_veri = pd.read_csv(HAM_VERI_KLASORU / f"{sensor_adi}.txt", sep="\t", header=None)
    assert ham_veri.shape == (BEKLENEN_DONGU_SAYISI, beklenen_olcum_sayisi), \
        f"{sensor_adi} boyutu beklenmedik: {ham_veri.shape}"
    return ham_veri.mean(axis=1)


def profili_oku():
    profil = pd.read_csv(HAM_VERI_KLASORU / "profile.txt", sep="\t", header=None, names=PROFIL_SUTUNLARI)
    assert len(profil) == BEKLENEN_DONGU_SAYISI
    return profil


def hedefi_ikili_yap(pompa_sizintisi):
    # 0 -> 0 (sızıntı yok), 1 ve 2 -> 1 (sızıntı var)
    return (pompa_sizintisi > 0).astype(int)


def grup_kimligi_olustur(profil):
    # Grup yalnızca çalışma koşullarından oluşur; pompa sızıntısı ve kararlılık bayrağı dahil değildir
    return ("S" + profil["sogutucu"].astype(str)
            + "-V" + profil["valf"].astype(str)
            + "-A" + profil["akumulator"].astype(str))


def veriyi_hazirla():
    profil = profili_oku()
    tablo = pd.DataFrame({"dongu_no": profil.index})

    # Her sensör sırayla okunur; aynı satır numarası = aynı çalışma döngüsü
    for sensor_adi, olcum_sayisi in SENSORLER.items():
        tablo[f"{sensor_adi}_ortalama"] = sensor_ortalamasini_hesapla(sensor_adi, olcum_sayisi)
        print(f"{sensor_adi:<5} okundu ve döngü ortalamaları hesaplandı.")

    tablo[HEDEF] = hedefi_ikili_yap(profil["pompa_sizintisi_orijinal"])
    for sutun in PROFIL_SUTUNLARI:
        tablo[sutun] = profil[sutun]
    tablo["grup_kimligi"] = grup_kimligi_olustur(profil)

    return tablo[["dongu_no"] + MODEL_GIRDILERI + [HEDEF] + METAVERI[1:]]


def ham_satir_ortalamasi(sensor_adi, dongu_no):
    # pandas kullanmadan, ham dosyadan yalnızca istenen satırı okuyup ortalamasını bağımsız olarak hesaplar
    with open(HAM_VERI_KLASORU / f"{sensor_adi}.txt", encoding="utf-8") as dosya:
        satir = next(islice(dosya, dongu_no, None))
    degerler = [float(deger) for deger in satir.split()]
    return math.fsum(degerler) / len(degerler)


def ornek_ortalamalari_dogrula(tablo):
    baslik_yazdir("KONTROL: HAM DOSYADAN BAĞIMSIZ ORTALAMA HESABI")
    en_buyuk_fark = 0.0
    for sensor_adi in SENSORLER:
        for dongu_no in KONTROL_DONGULERI:
            ham_ortalama = ham_satir_ortalamasi(sensor_adi, dongu_no)
            islenmis_ortalama = tablo.loc[dongu_no, f"{sensor_adi}_ortalama"]
            fark = abs(ham_ortalama - islenmis_ortalama)
            en_buyuk_fark = max(en_buyuk_fark, fark)
            print(f"{sensor_adi:<5} döngü {dongu_no:>4}: ham = {ham_ortalama:.6f}   "
                  f"işlenmiş = {islenmis_ortalama:.6f}   fark = {fark:.2e}")
    assert en_buyuk_fark < 1e-9, "Ortalama hesabında tutarsızlık var!"
    print(f"En büyük fark: {en_buyuk_fark:.2e}  ->  tutarlı")


def tabloyu_dogrula(tablo, profil):
    baslik_yazdir("KONTROL: VERİ TABLOSU")
    assert len(tablo) == BEKLENEN_DONGU_SAYISI
    assert tablo["dongu_no"].tolist() == list(range(BEKLENEN_DONGU_SAYISI))
    print(f"Döngü sayısı: {len(tablo)} (beklenen {BEKLENEN_DONGU_SAYISI}), döngü numaraları 0..2204 sıralı")

    girdiler = tablo[MODEL_GIRDILERI]
    assert all(girdiler.dtypes == "float64")
    assert not girdiler.isna().any().any()
    assert np.isfinite(girdiler.to_numpy()).all()
    print("6 model girdisi float64; eksik değer: 0, sonsuz değer: 0")

    # Profil sütunları ham profile.txt ile birebir aynı mı (satır kayması olmadığının kanıtı)
    assert (tablo[PROFIL_SUTUNLARI].to_numpy() == profil[PROFIL_SUTUNLARI].to_numpy()).all()
    print("Metaveri sütunları profile.txt ile satır satır aynı")

    orijinal_sayilar = tablo["pompa_sizintisi_orijinal"].value_counts().sort_index().to_dict()
    ikili_sayilar = tablo[HEDEF].value_counts().sort_index().to_dict()
    assert orijinal_sayilar == {0: 1221, 1: 492, 2: 492}
    assert ikili_sayilar == {0: 1221, 1: 984}
    assert (tablo[HEDEF] == (tablo["pompa_sizintisi_orijinal"] > 0)).all()
    print(f"Orijinal sınıflar: {orijinal_sayilar}   ikili hedef: {ikili_sayilar}")


def gruplari_dogrula(tablo):
    baslik_yazdir("KONTROL: GRUP KİMLİKLERİ")
    assert tablo["grup_kimligi"].notna().all()
    print("Her döngünün tek bir grup kimliği var (boş değer yok)")

    # Grup kimliği ile (soğutucu, valf, akümülatör) üçlüsü birebir eşleşmeli
    kosul_sayisi = tablo.groupby("grup_kimligi")[GRUP_SUTUNLARI].nunique()
    grup_sayisi_kosul_basina = tablo.groupby(GRUP_SUTUNLARI)["grup_kimligi"].nunique()
    assert (kosul_sayisi == 1).all().all() and (grup_sayisi_kosul_basina == 1).all()
    assert tablo["grup_kimligi"].nunique() == 48
    print("Grup kimliği <-> (soğutucu, valf, akümülatör) birebir eşleşiyor; grup sayısı: 48")

    # Hedef ve bayrak anahtarda olmadığı için gruplar içinde değişebilmeli
    sizinti_cesidi = tablo.groupby("grup_kimligi")["pompa_sizintisi_orijinal"].nunique()
    print(f"Her grupta bulunan orijinal sızıntı seviyesi sayısı: {sorted(sizinti_cesidi.unique().tolist())}")


def ozet_raporu_yazdir(tablo):
    baslik_yazdir("ÖZET: MODEL GİRDİLERİ")
    print(tablo[MODEL_GIRDILERI].agg(["min", "max", "mean"]).T.round(3).to_string())

    baslik_yazdir("ÖZET: İKİLİ SINIF DAĞILIMI")
    print(pd.DataFrame({"kayit": tablo[HEDEF].value_counts().sort_index(),
                        "yuzde": (tablo[HEDEF].value_counts(normalize=True).sort_index() * 100).round(2)}).to_string())

    baslik_yazdir("ÖZET: GRUPLAR VE SINIF DAĞILIMLARI")
    gruplar = tablo.groupby("grup_kimligi").agg(
        dongu=(HEDEF, "size"), sizinti_yok=(HEDEF, lambda s: int((s == 0).sum())),
        sizinti_var=(HEDEF, "sum"), bayrak_1=("kararlilik_bayragi", "sum"))
    gruplar["sizinti_orani_yuzde"] = (gruplar["sizinti_var"] / gruplar["dongu"] * 100).round(1)
    print("Grup büyüklüğü ve sızıntı oranı istatistikleri:")
    print(gruplar[["dongu", "sizinti_orani_yuzde"]].describe().round(2).to_string())
    print("\nGrup büyüklüklerinin sıklığı (döngü sayısı -> grup adedi):")
    print(gruplar["dongu"].value_counts().sort_index().to_string())
    print("\nOrtalamadan büyük gruplar:")
    print(gruplar[gruplar["dongu"] > 30].sort_values("dongu", ascending=False).to_string())

    baslik_yazdir("ÖZET: KARARLILIK BAYRAĞI x SINIF")
    print(pd.crosstab(tablo["kararlilik_bayragi"], tablo["pompa_sizintisi_orijinal"], margins=True).to_string())
    print()
    print(pd.crosstab(tablo["kararlilik_bayragi"], tablo[HEDEF], margins=True).to_string())
    print("\nBayrağa göre öznitelik ortalamaları:")
    print(tablo.groupby("kararlilik_bayragi")[MODEL_GIRDILERI].mean().round(3).T.to_string())
    print("\nSınıfa göre öznitelik ortalamaları:")
    print(tablo.groupby(HEDEF)[MODEL_GIRDILERI].mean().round(3).T.to_string())


def main():
    print("HydroGuard AI - Aşama 2: Veri hazırlama")
    baslik_yazdir("ÖZNİTELİK ÇIKARIMI")
    tablo = veriyi_hazirla()

    tabloyu_dogrula(tablo, profili_oku())
    gruplari_dogrula(tablo)
    ornek_ortalamalari_dogrula(tablo)
    ozet_raporu_yazdir(tablo)

    CIKTI_DOSYASI.parent.mkdir(parents=True, exist_ok=True)
    tablo.to_csv(CIKTI_DOSYASI, index=False, encoding="utf-8")

    # Kaydedilen dosya geri okunarak diske doğru yazıldığı kontrol edilir
    geri_okunan = pd.read_csv(CIKTI_DOSYASI)
    pd.testing.assert_frame_equal(geri_okunan, tablo, check_exact=False, rtol=1e-12)

    baslik_yazdir("KAYIT")
    print(f"Dosya: {CIKTI_DOSYASI}")
    print(f"Boyut: {geri_okunan.shape[0]} satır x {geri_okunan.shape[1]} sütun")
    print(f"Model girdileri ({len(MODEL_GIRDILERI)}): {MODEL_GIRDILERI}")
    print(f"Hedef: {HEDEF}")
    print(f"Metaveri (modele verilmez): {METAVERI}")
    print("\nİlk 5 satır:")
    print(geri_okunan.head().to_string())


if __name__ == "__main__":
    main()

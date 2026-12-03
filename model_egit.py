"""
HydroGuard AI - Aşama 3B: Gaussian Naive Bayes modelinin eğitilmesi ve doğrulanması

Onaylanan B yöntemi (48 koşul grubu) ile veriyi Eğitim, Doğrulama ve Test olarak
ayırır; yalnızca Eğitim kümesiyle GaussianNB eğitir; yalnızca Doğrulama kümesiyle
performans ve kararlılık bayrağı analizi yapar; modeli ve küme ayrımını kaydeder.

Test kümesi bu aşamada tahmin ve değerlendirme için kullanılmaz (korunur).

Çalıştırma:  .venv\\Scripts\\python.exe model_egit.py
"""

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.naive_bayes import GaussianNB

# Windows konsolunda Türkçe karakterlerin doğru görünmesi için
sys.stdout.reconfigure(encoding="utf-8")

PROJE_KLASORU = Path(__file__).resolve().parent
VERI_DOSYASI = PROJE_KLASORU / "veri" / "islenmis" / "ozellikler.csv"
KUME_DOSYASI = PROJE_KLASORU / "veri" / "islenmis" / "kume_ayrimi.csv"
MODEL_DOSYASI = PROJE_KLASORU / "modeller" / "hydroguard_model.joblib"

# Modele yalnızca bu altı sayısal sensör ortalaması verilir
MODEL_GIRDILERI = [
    "PS1_ortalama",
    "PS2_ortalama",
    "FS1_ortalama",
    "EPS1_ortalama",
    "TS1_ortalama",
    "VS1_ortalama",
]
HEDEF = "sizinti"
VARSAYILAN_ESIK = 0.50
RASTGELE_TOHUM = 42

# Aşama 3A'da doğrulanan 1A ayrımının beklenen sayıları: (kayıt, grup, sızıntı_var)
BEKLENEN_AYRIM = {
    "egitim": (1148, 29, 592),
    "dogrulama": (518, 9, 186),
    "test": (539, 10, 206),
}


def baslik_yazdir(metin):
    print("\n" + "=" * 75)
    print(metin)
    print("=" * 75)


def veriyi_ayir_ve_dogrula(tablo):
    # 1. adım: 48 koşul grubunu bölmeden verinin yaklaşık %20'sini Test kümesi olarak ayır
    sgkf_test = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RASTGELE_TOHUM)
    gelistirme_indeks, test_indeks = next(
        sgkf_test.split(tablo[MODEL_GIRDILERI], tablo[HEDEF], tablo["grup_kimligi"])
    )

    # 2. adım: Kalan geliştirme verisinin yaklaşık %25'ini Doğrulama kümesi olarak ayır
    gelistirme_tablosu = tablo.iloc[gelistirme_indeks]
    sgkf_dogrulama = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=RASTGELE_TOHUM)
    egitim_alt, dogrulama_alt = next(
        sgkf_dogrulama.split(
            gelistirme_tablosu[MODEL_GIRDILERI],
            gelistirme_tablosu[HEDEF],
            gelistirme_tablosu["grup_kimligi"],
        )
    )

    egitim_indeks = gelistirme_indeks[egitim_alt]
    dogrulama_indeks = gelistirme_indeks[dogrulama_alt]

    # Veri sızıntısını önleme: Döngü ve grup kesişimi kesinlikle sıfır olmalı
    assert len(egitim_indeks) + len(dogrulama_indeks) + len(test_indeks) == len(tablo)
    assert len(set(egitim_indeks) & set(dogrulama_indeks)) == 0
    assert len(set(egitim_indeks) & set(test_indeks)) == 0
    assert len(set(dogrulama_indeks) & set(test_indeks)) == 0

    kumeler = {"egitim": egitim_indeks, "dogrulama": dogrulama_indeks, "test": test_indeks}
    grup_kumeleri = {ad: set(tablo.iloc[idx]["grup_kimligi"]) for ad, idx in kumeler.items()}
    assert len(grup_kumeleri["egitim"] & grup_kumeleri["dogrulama"]) == 0
    assert len(grup_kumeleri["egitim"] & grup_kumeleri["test"]) == 0
    assert len(grup_kumeleri["dogrulama"] & grup_kumeleri["test"]) == 0

    # Beklenen 1A ayrımı sayılarıyla uyuşmazlık varsa model eğitiminden önce dur
    baslik_yazdir("1. ONAYLANAN 1A VERİ AYRIMININ DOĞRULANMASI")
    for ad, indeksler in kumeler.items():
        alt = tablo.iloc[indeksler]
        gercek_sayilar = (len(alt), alt["grup_kimligi"].nunique(), int((alt[HEDEF] == 1).sum()))
        assert gercek_sayilar == BEKLENEN_AYRIM[ad], (
            f"{ad} kümesi beklenenle uyuşmuyor: gerçek={gercek_sayilar}, beklenen={BEKLENEN_AYRIM[ad]}"
        )
        yok = int((alt[HEDEF] == 0).sum())
        var = gercek_sayilar[2]
        print(
            f"{ad.capitalize():<10}: {gercek_sayilar[0]:>4} kayıt ({gercek_sayilar[0]/len(tablo)*100:5.2f}%) | "
            f"{gercek_sayilar[1]:>2} grup | Sızıntı yok: {yok:>3} ({yok/len(alt)*100:5.2f}%), "
            f"Sızıntı var: {var:>3} ({var/len(alt)*100:5.2f}%)"
        )

    # Küme üyeliklerini ozellikler.csv'ye dokunmadan ayrı dosyaya kaydet
    kume_etiketleri = pd.Series("", index=tablo.index)
    for ad, indeksler in kumeler.items():
        kume_etiketleri.iloc[indeksler] = ad

    kume_tablosu = tablo[["dongu_no", "grup_kimligi", HEDEF, "kararlilik_bayragi"]].copy()
    kume_tablosu["kume"] = kume_etiketleri
    kume_tablosu.to_csv(KUME_DOSYASI, index=False, encoding="utf-8")
    print(f"Küme üyelikleri kaydedildi: {KUME_DOSYASI}")

    return egitim_indeks, dogrulama_indeks, test_indeks


def modeli_egit(egitim_verisi, egitim_hedef):
    # Modele yalnızca 6 özniteliğin ve beklenen sırayla verildiğini doğrula
    assert egitim_verisi.shape == (1148, 6)
    assert list(egitim_verisi.columns) == MODEL_GIRDILERI

    # Varsayılan parametrelerle GaussianNB (priors=None, var_smoothing=1e-9)
    model = GaussianNB()
    model.fit(egitim_verisi, egitim_hedef)

    baslik_yazdir("2. GAUSSIANNB MODELİ VE EĞİTİM PARAMETRELERİ")
    print(f"Model parametreleri: {model.get_params()}")
    print(f"Öğrenilen sınıflar (classes_): {model.classes_.tolist()}")
    print(f"Sınıf kayıt sayıları (class_count_): {model.class_count_.astype(int).tolist()}")
    print(f"Önsel sınıf olasılıkları (class_prior_): {[round(p, 4) for p in model.class_prior_]}")

    ozet = pd.DataFrame(
        {
            "ort_yok(0)": model.theta_[0],
            "std_yok(0)": np.sqrt(model.var_[0]),
            "ort_var(1)": model.theta_[1],
            "std_var(1)": np.sqrt(model.var_[1]),
        },
        index=MODEL_GIRDILERI,
    )
    print("\nSınıflara göre öğrenilen öznitelik ortalamaları ve standart sapmaları:")
    print(ozet.round(4).to_string())

    # Naive Bayes bağımsızlık varsayımı açısından yalnızca eğitim kümesi korelasyonları incelenir
    korelasyon = egitim_verisi.corr()
    print(f"\nEğitim kümesinde PS1_ortalama - PS2_ortalama korelasyonu: {korelasyon.loc['PS1_ortalama', 'PS2_ortalama']:.4f}")
    return model


def performansi_hesapla(gercek_hedef, tahminler):
    # Pozitif sınıf = 1 (sızıntı var); sıfıra bölme durumları güvenli biçimde 0.0 döndürür
    dogruluk_orani = accuracy_score(gercek_hedef, tahminler)
    kesinlik = precision_score(gercek_hedef, tahminler, pos_label=1, zero_division=0)
    duyarlilik = recall_score(gercek_hedef, tahminler, pos_label=1, zero_division=0)
    f1_skoru = f1_score(gercek_hedef, tahminler, pos_label=1, zero_division=0)
    karmasiklik = confusion_matrix(gercek_hedef, tahminler, labels=[0, 1])
    tn, fp, fn, tp = karmasiklik.ravel()

    return {
        "kayit": len(gercek_hedef),
        "gercek_0": int((gercek_hedef == 0).sum()),
        "gercek_1": int((gercek_hedef == 1).sum()),
        "tahmin_0": int((tahminler == 0).sum()),
        "tahmin_1": int((tahminler == 1).sum()),
        "accuracy": float(dogruluk_orani),
        "precision": float(kesinlik),
        "recall": float(duyarlilik),
        "f1": float(f1_skoru),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def dogrulama_degerlendir(model, dogrulama_tablosu):
    dogrulama_verisi = dogrulama_tablosu[MODEL_GIRDILERI]
    dogrulama_hedef = dogrulama_tablosu[HEDEF].to_numpy()

    # Sınıf olasılık sütunlarının doğru etiketlerle eşleştiğini classes_ üzerinden doğrula
    assert list(model.classes_) == [0, 1], f"Beklenmeyen sınıf sırası: {model.classes_}"
    olasiliklar = model.predict_proba(dogrulama_verisi)
    tahminler = (olasiliklar[:, 1] >= VARSAYILAN_ESIK).astype(int)
    model_tahmin = model.predict(dogrulama_verisi)
    assert np.array_equal(tahminler, model_tahmin), "0.50 eşiği ile predict() çıktısı uyuşmadı!"

    sonuc = performansi_hesapla(dogrulama_hedef, tahminler)

    baslik_yazdir("3. DOĞRULAMA KÜMESİ PERFORMANSI (n = 518, Eşik = 0.50)")
    print(f"Accuracy  (Doğruluk)   : {sonuc['accuracy']:.4f}  (%{sonuc['accuracy']*100:.2f})")
    print(f"Precision (Kesinlik)   : {sonuc['precision']:.4f}  (%{sonuc['precision']*100:.2f})")
    print(f"Recall    (Duyarlılık) : {sonuc['recall']:.4f}  (%{sonuc['recall']*100:.2f})")
    print(f"F1-Score               : {sonuc['f1']:.4f}  (%{sonuc['f1']*100:.2f})")
    print("\nConfusion Matrix (Satır: Gerçek, Sütun: Tahmin):")
    print(f"  TN (Doğru Sızıntı Yok) : {sonuc['tn']:>4}")
    print(f"  FP (Yanlış Pozitif)    : {sonuc['fp']:>4}")
    print(f"  FN (Yanlış Negatif)    : {sonuc['fn']:>4}")
    print(f"  TP (Doğru Sızıntı Var) : {sonuc['tp']:>4}")

    return olasiliklar, tahminler, sonuc


def kararlilik_bayragi_analizi(dogrulama_tablosu, tahminler):
    baslik_yazdir("4. DOĞRULAMA KÜMESİNDE KARARLILIK BAYRAĞI ANALİZİ")
    satirlar = []
    for bayrak in [0, 1]:
        maske = (dogrulama_tablosu["kararlilik_bayragi"] == bayrak).to_numpy()
        alt_hedef = dogrulama_tablosu.loc[maske, HEDEF].to_numpy()
        alt_tahmin = tahminler[maske]
        metrik = performansi_hesapla(alt_hedef, alt_tahmin)
        metrik["bayrak"] = bayrak
        satirlar.append(metrik)

    rapor = pd.DataFrame(satirlar).set_index("bayrak")
    print(
        rapor[
            ["kayit", "gercek_0", "gercek_1", "tahmin_0", "tahmin_1", "tn", "fp", "fn", "tp", "accuracy", "precision", "recall", "f1"]
        ].round(4).to_string()
    )

    # Kararlılık bayrağı 1 grubunda pozitif örnek/tahmin azsa sıfıra bölme uyarısı yazdır
    for _, satir in rapor.iterrows():
        if satir["gercek_1"] == 0 or satir["tahmin_1"] == 0:
            print(
                f"Not (Bayrak={int(satir.name)}): Pozitif örnek={int(satir['gercek_1'])}, "
                f"pozitif tahmin={int(satir['tahmin_1'])}. Sıfıra bölme durumu zero_division=0 ile ele alındı; "
                "ilgili Precision/Recall/F1 değerleri tek başına yorumlanmamalıdır."
            )


def ornek_tahminleri_goster(dogrulama_tablosu, olasiliklar, tahminler):
    baslik_yazdir("5. DOĞRULAMA KÜMESİNDEN ÖRNEK TAHMİNLER VE SINIF OLASILIKLARI")
    inceleme = dogrulama_tablosu[["dongu_no", "grup_kimligi", "kararlilik_bayragi", HEDEF]].copy()
    inceleme["tahmin"] = tahminler
    inceleme["P_yok(0)"] = olasiliklar[:, 0]
    inceleme["P_var(1)"] = olasiliklar[:, 1]

    # Doğru ve yanlış tahmin kategorilerinden (TN, TP, FP, FN) ikişer örnek seç
    secilenler = []
    for gercek, tahmin, etiket in [(0, 0, "TN"), (1, 1, "TP"), (0, 1, "FP"), (1, 0, "FN")]:
        alt = inceleme[(inceleme[HEDEF] == gercek) & (inceleme["tahmin"] == tahmin)].head(2).copy()
        if not alt.empty:
            alt["durum"] = etiket
            secilenler.append(alt)

    ornek_tablo = pd.concat(secilenler)
    print(
        ornek_tablo[
            ["durum", "dongu_no", "grup_kimligi", "kararlilik_bayragi", HEDEF, "tahmin", "P_yok(0)", "P_var(1)"]
        ].round({"P_yok(0)": 4, "P_var(1)": 4}).to_string(index=False)
    )


def modeli_kaydet_ve_dogrula(model, egitim_tablosu, egitim_indeks, dogrulama_indeks, test_indeks, dogrulama_verisi, olasiliklar, tahminler):
    baslik_yazdir("6. MODELİN KAYDEDİLMESİ VE GERİ YÜKLEME DOĞRULAMASI")
    # İleride arayüz giriş sınırları için istatistikler yalnızca eğitim kümesinden hesaplanır
    egitim_istatistikleri = (
        egitim_tablosu[MODEL_GIRDILERI].agg(["min", "max", "median"]).to_dict()
    )

    paket = {
        "model": model,
        "ozellik_sirasi": MODEL_GIRDILERI,
        "sinif_etiketleri": model.classes_.tolist(),
        "varsayilan_esik": VARSAYILAN_ESIK,
        "rastgele_tohum": RASTGELE_TOHUM,
        "egitim_istatistikleri": egitim_istatistikleri,
        "kume_indeksleri": {
            "egitim": egitim_indeks.tolist(),
            "dogrulama": dogrulama_indeks.tolist(),
            "test": test_indeks.tolist(),
        },
    }

    MODEL_DOSYASI.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(paket, MODEL_DOSYASI)

    # Kaydedilen modeli geri yükle ve aynı doğrulama verisinde birebir aynı sonucu verdiğini doğrula
    yuklenen = joblib.load(MODEL_DOSYASI)
    assert yuklenen["ozellik_sirasi"] == MODEL_GIRDILERI
    assert yuklenen["sinif_etiketleri"] == [0, 1]

    yuklenen_olasilik = yuklenen["model"].predict_proba(dogrulama_verisi[yuklenen["ozellik_sirasi"]])
    yuklenen_tahmin = (yuklenen_olasilik[:, 1] >= yuklenen["varsayilan_esik"]).astype(int)

    assert np.allclose(olasiliklar, yuklenen_olasilik, atol=0.0, rtol=0.0)
    assert np.array_equal(tahminler, yuklenen_tahmin)

    boyut_kb = MODEL_DOSYASI.stat().st_size / 1024
    print(f"Model kaydedildi: {MODEL_DOSYASI} ({boyut_kb:.2f} KB)")
    print(f"Öznitelik sırası doğrulandı: {yuklenen['ozellik_sirasi']}")
    print("Geri yüklenen model ile tahmin ve olasılıklar birebir aynı (doğrulandı).")


def main():
    tablo = pd.read_csv(VERI_DOSYASI)
    egitim_indeks, dogrulama_indeks, test_indeks = veriyi_ayir_ve_dogrula(tablo)

    egitim_tablosu = tablo.iloc[egitim_indeks]
    dogrulama_tablosu = tablo.iloc[dogrulama_indeks]

    model = modeli_egit(egitim_tablosu[MODEL_GIRDILERI], egitim_tablosu[HEDEF])
    olasiliklar, tahminler, _ = dogrulama_degerlendir(model, dogrulama_tablosu)
    kararlilik_bayragi_analizi(dogrulama_tablosu, tahminler)
    ornek_tahminleri_goster(dogrulama_tablosu, olasiliklar, tahminler)
    modeli_kaydet_ve_dogrula(
        model,
        egitim_tablosu,
        egitim_indeks,
        dogrulama_indeks,
        test_indeks,
        dogrulama_tablosu[MODEL_GIRDILERI],
        olasiliklar,
        tahminler,
    )


if __name__ == "__main__":
    main()

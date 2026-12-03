"""
HydroGuard AI - Aşama 4: Karar eşiği ve performans analizi

Kaydedilmiş GaussianNB modelini yalnızca 518 kayıtlık Doğrulama kümesi üzerinde
değerlendirerek farklı karar eşiklerinin performans ölçütlerine, Confusion Matrix'e
ve kararlılık bayrağı alt gruplarına etkisini inceler.

Test kümesi bu aşamada kesinlikle değerlendirilmez. Model yeniden eğitilmez.
Bu modüldeki fonksiyonlar ileride Streamlit arayüzü tarafından da kullanılabilir.

Çalıştırma:  .venv\\Scripts\\python.exe esik_analizi.py
"""

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

PROJE_KLASORU = Path(__file__).resolve().parent
VERI_DOSYASI = PROJE_KLASORU / "veri" / "islenmis" / "ozellikler.csv"
KUME_DOSYASI = PROJE_KLASORU / "veri" / "islenmis" / "kume_ayrimi.csv"
MODEL_DOSYASI = PROJE_KLASORU / "modeller" / "hydroguard_model.joblib"

HEDEF = "sizinti"
VARSAYILAN_ESIK = 0.50
ESIK_LISTESI = [0.01, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 0.99]


def baslik_yazdir(metin):
    print("\n" + "=" * 78)
    print(metin)
    print("=" * 78)


def dogrulama_verisini_ve_modeli_yukle():
    paket = joblib.load(MODEL_DOSYASI)
    model = paket["model"]
    ozellik_sirasi = paket["ozellik_sirasi"]

    ozellikler = pd.read_csv(VERI_DOSYASI)
    kume_ayrimi = pd.read_csv(KUME_DOSYASI)
    assert (ozellikler["dongu_no"] == kume_ayrimi["dongu_no"]).all()

    # Yalnızca doğrulama kümesindeki 518 kayıt seçilir; test kümesi korunur
    dogrulama_maskesi = kume_ayrimi["kume"] == "dogrulama"
    dogrulama_tablosu = ozellikler.loc[dogrulama_maskesi].reset_index(drop=True)
    assert len(dogrulama_tablosu) == 518
    return model, ozellik_sirasi, dogrulama_tablosu


def sinif_olasiliklarini_hesapla(model, ozellik_tablosu):
    # Pozitif sınıfın (1 = sızıntı var) ikinci sütunda olduğu classes_ ile doğrulanır
    assert list(model.classes_) == [0, 1], f"Beklenmeyen sınıf sırası: {model.classes_}"
    olasiliklar = model.predict_proba(ozellik_tablosu)

    assert np.isfinite(olasiliklar).all(), "Olasılıklar arasında geçersiz/sonsuz değer var!"
    assert np.allclose(olasiliklar.sum(axis=1), 1.0), "Sınıf olasılıklarının toplamı 1.0 değil!"
    return olasiliklar


def esige_gore_performans_hesapla(gercek_hedef, sizinti_olasiligi, esik):
    # Sızıntı olasılığı eşikten büyük veya eşitse pozitif (1 = sızıntı var) tahmin edilir
    tahminler = (sizinti_olasiligi >= esik).astype(int)
    karmasiklik = confusion_matrix(gercek_hedef, tahminler, labels=[0, 1])
    tn, fp, fn, tp = (int(x) for x in karmasiklik.ravel())
    pozitif_tahmin_yok = (tp + fp) == 0

    # Pozitif tahmin yoksa Precision ve F1 tanımsız (0/0) olur; zero_division=0 ile 0.0 döndürülür
    return {
        "esik": float(esik),
        "accuracy": float(accuracy_score(gercek_hedef, tahminler)),
        "precision": float(precision_score(gercek_hedef, tahminler, pos_label=1, zero_division=0)),
        "recall": float(recall_score(gercek_hedef, tahminler, pos_label=1, zero_division=0)),
        "f1": float(f1_score(gercek_hedef, tahminler, pos_label=1, zero_division=0)),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "pozitif_tahmin": tp + fp,
        "pozitif_tahmin_yok": pozitif_tahmin_yok,
    }


def coklu_esik_tablosu_olustur(gercek_hedef, sizinti_olasiligi, esik_listesi):
    satirlar = [esige_gore_performans_hesapla(gercek_hedef, sizinti_olasiligi, e) for e in esik_listesi]
    return pd.DataFrame(satirlar)


def olasilik_dagilimini_incele(dogrulama_tablosu, olasiliklar):
    baslik_yazdir("1. SINIF OLASILIKLARININ DOĞRULANMASI VE DAĞILIMI (DOĞRULAMA n = 518)")
    sizinti_var_olasiligi = olasiliklar[:, 1]
    toplam_min = olasiliklar.sum(axis=1).min()
    toplam_maks = olasiliklar.sum(axis=1).max()
    print(f"Olasılık satır toplamı aralığı: [{toplam_min:.12f}, {toplam_maks:.12f}] | Sonlu: True")

    inceleme = dogrulama_tablosu[[HEDEF, "pompa_sizintisi_orijinal", "kararlilik_bayragi"]].copy()
    inceleme["p_var"] = sizinti_var_olasiligi

    # Gerçek sınıflara göre olasılık yüzdelik dilimleri
    dilimler = [0.05, 0.25, 0.50, 0.75, 0.95]
    print("\nGerçek sınıfa göre P(sızıntı=1) özet istatistikleri:")
    print(inceleme.groupby(HEDEF)["p_var"].describe(percentiles=dilimler).round(6).to_string())

    # Olasılıkların uç değerlerde yoğunlaşıp yoğunlaşmadığını aralık sayımlarıyla incele
    araliklar = [-0.01, 0.01, 0.10, 0.50, 0.90, 0.99, 1.01]
    etiketler = ["<0.01", "0.01-0.10", "0.10-0.50", "0.50-0.90", "0.90-0.99", ">=0.99"]
    inceleme["aralik"] = pd.cut(inceleme["p_var"], bins=araliklar, labels=etiketler, right=False)
    print("\nGerçek sınıfa göre P(sızıntı=1) aralık dağılımı:")
    print(pd.crosstab(inceleme[HEDEF], inceleme["aralik"], margins=True).to_string())

    print("\nOrijinal sızıntı seviyesine göre (0=yok, 1=zayıf, 2=ciddi) P(sızıntı=1) aralığı:")
    print(pd.crosstab(inceleme["pompa_sizintisi_orijinal"], inceleme["aralik"], margins=True).to_string())


def esik_tablosunu_yazdir(tablo, baslik):
    baslik_yazdir(baslik)
    gosterim = tablo[["esik", "accuracy", "precision", "recall", "f1", "tp", "tn", "fp", "fn", "pozitif_tahmin"]].copy()
    for sutun in ["accuracy", "precision", "recall", "f1"]:
        gosterim[sutun] = (gosterim[sutun] * 100).round(2)
    gosterim = gosterim.rename(
        columns={"accuracy": "acc(%)", "precision": "prec(%)", "recall": "rec(%)", "f1": "f1(%)"}
    )
    print(gosterim.to_string(index=False))

    sifir_tahmin = tablo[tablo["pozitif_tahmin_yok"]]
    if not sifir_tahmin.empty:
        esikler = sifir_tahmin["esik"].tolist()
        print(f"Uyarı: {esikler} eşiklerinde pozitif tahmin (TP+FP) = 0 olduğu için Precision tanımsızdır (0.00 kabul edildi).")


def ince_izgara_ozeti(gercek_hedef, sizinti_olasiligi):
    baslik_yazdir("3. İNCE EŞİK IZGARASI VE ÇOK KÜÇÜK EŞİK KONTROLÜ")
    ince_esikler = [round(e, 2) for e in np.arange(0.01, 1.00, 0.01)]
    ince_tablo = coklu_esik_tablosu_olustur(gercek_hedef, sizinti_olasiligi, ince_esikler)
    en_yuksek_f1 = ince_tablo["f1"].max()
    en_iyi_satirlar = ince_tablo[np.isclose(ince_tablo["f1"], en_yuksek_f1)]
    print(f"0.01–0.99 aralığında (0.01 adımla) en yüksek F1: %{en_yuksek_f1*100:.2f}")
    print(en_iyi_satirlar[["esik", "accuracy", "precision", "recall", "f1", "tp", "tn", "fp", "fn"]].round(4).to_string(index=False))

    print("\nÇok küçük eşik değerlerinde (1e-6 .. 0.01) davranış:")
    kucuk_tablo = coklu_esik_tablosu_olustur(gercek_hedef, sizinti_olasiligi, [1e-6, 1e-4, 1e-3, 0.005, 0.01])
    print(kucuk_tablo[["esik", "accuracy", "precision", "recall", "f1", "tp", "tn", "fp", "fn"]].round(4).to_string(index=False))


def kararlilik_bayragi_esik_analizi(dogrulama_tablosu, sizinti_olasiligi, esik_listesi):
    baslik_yazdir("4. KARARLILIK BAYRAĞINA GÖRE KARAR EŞİĞİ ANALİZİ")
    for bayrak in [0, 1]:
        maske = (dogrulama_tablosu["kararlilik_bayragi"] == bayrak).to_numpy()
        alt_hedef = dogrulama_tablosu.loc[maske, HEDEF].to_numpy()
        alt_olasilik = sizinti_olasiligi[maske]
        alt_tablo = coklu_esik_tablosu_olustur(alt_hedef, alt_olasilik, esik_listesi)
        gercek_var = int((alt_hedef == 1).sum())
        gercek_yok = int((alt_hedef == 0).sum())
        esik_tablosunu_yazdir(
            alt_tablo,
            f"4.{bayrak+1}) kararlilik_bayragi = {bayrak} (n = {len(alt_hedef)}: {gercek_yok} yok, {gercek_var} var)",
        )


def esik_metrik_grafigi_olustur(esik_tablosu, secili_esik=VARSAYILAN_ESIK):
    # Seçilen tüm eşikler için 4 temel performans metriğini tek grafikte çizer
    fig = go.Figure()
    seriler = [
        ("accuracy", "Accuracy", "#2563EB"),
        ("precision", "Precision", "#16A34A"),
        ("recall", "Recall", "#DC2626"),
        ("f1", "F1-Score", "#D97706"),
    ]
    for sutun, ad, renk in seriler:
        fig.add_trace(
            go.Scatter(
                x=esik_tablosu["esik"],
                y=esik_tablosu[sutun] * 100,
                mode="lines+markers",
                name=ad,
                line={"color": renk, "width": 2.5},
            )
        )
    fig.add_vline(
        x=secili_esik,
        line_dash="dash",
        line_color="#475569",
        annotation_text=f"Seçili Eşik ({secili_esik:.2f})",
    )
    fig.update_layout(
        title="Karar Eşiği – Performans Ölçütleri İlişkisi (Doğrulama Kümesi)",
        xaxis_title="Karar Eşiği",
        yaxis_title="Değer (%)",
        yaxis_range=[0, 105],
        hovermode="x unified",
    )
    return fig


def esik_karmasiklik_grafigi_olustur(esik_tablosu, secili_esik=VARSAYILAN_ESIK):
    # Karar eşiği değiştikçe TP, TN, FP, FN sayılarının nasıl değiştiğini gösterir
    fig = go.Figure()
    for sutun, ad, renk in [
        ("tp", "TP (Doğru Sızıntı Var)", "#16A34A"),
        ("tn", "TN (Doğru Sızıntı Yok)", "#2563EB"),
        ("fp", "FP (Yanlış Alarm)", "#D97706"),
        ("fn", "FN (Kaçırılan Sızıntı)", "#DC2626"),
    ]:
        fig.add_trace(
            go.Scatter(
                x=esik_tablosu["esik"],
                y=esik_tablosu[sutun],
                mode="lines+markers",
                name=ad,
                line={"color": renk, "width": 2.5},
            )
        )
    fig.add_vline(x=secili_esik, line_dash="dash", line_color="#475569")
    fig.update_layout(
        title="Karar Eşiği – Confusion Matrix Sayıları (Doğrulama Kümesi)",
        xaxis_title="Karar Eşiği",
        yaxis_title="Kayıt Sayısı",
        hovermode="x unified",
    )
    return fig


def karmasiklik_matrisi_grafigi_olustur(tn, fp, fn, tp, esik):
    # Seçili eşik için 2x2 Confusion Matrix ısı haritası üretir
    matris = [[tn, fp], [fn, tp]]
    etiketler = [[f"TN: {tn}", f"FP: {fp}"], [f"FN: {fn}", f"TP: {tp}"]]
    fig = go.Figure(
        data=go.Heatmap(
            z=matris,
            x=["Tahmin: Sızıntı Yok (0)", "Tahmin: Sızıntı Var (1)"],
            y=["Gerçek: Sızıntı Yok (0)", "Gerçek: Sızıntı Var (1)"],
            text=etiketler,
            texttemplate="%{text}",
            colorscale="Blues",
            showscale=False,
        )
    )
    fig.update_layout(
        title=f"Confusion Matrix (Eşik = {esik:.2f})",
        yaxis={"autorange": "reversed"},
    )
    return fig


def grafikleri_dogrula(esik_tablosu):
    baslik_yazdir("5. PLOTLY GRAFİK FONKSİYONLARININ DOĞRULANMASI")
    varsayilan_satir = esik_tablosu[np.isclose(esik_tablosu["esik"], VARSAYILAN_ESIK)].iloc[0]
    fig_metrik = esik_metrik_grafigi_olustur(esik_tablosu, VARSAYILAN_ESIK)
    fig_karmasiklik = esik_karmasiklik_grafigi_olustur(esik_tablosu, VARSAYILAN_ESIK)
    fig_matris = karmasiklik_matrisi_grafigi_olustur(
        int(varsayilan_satir["tn"]),
        int(varsayilan_satir["fp"]),
        int(varsayilan_satir["fn"]),
        int(varsayilan_satir["tp"]),
        VARSAYILAN_ESIK,
    )
    print(f"esik_metrik_grafigi_olustur      -> {len(fig_metrik.data)} çizgi izi doğrulandı.")
    print(f"esik_karmasiklik_grafigi_olustur -> {len(fig_karmasiklik.data)} çizgi izi doğrulandı.")
    print(f"karmasiklik_matrisi_grafigi      -> {len(fig_matris.data)} ısı haritası doğrulandı.")


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    model, ozellik_sirasi, dogrulama_tablosu = dogrulama_verisini_ve_modeli_yukle()
    olasiliklar = sinif_olasiliklarini_hesapla(model, dogrulama_tablosu[ozellik_sirasi])
    sizinti_olasiligi = olasiliklar[:, 1]
    gercek_hedef = dogrulama_tablosu[HEDEF].to_numpy()

    olasilik_dagilimini_incele(dogrulama_tablosu, olasiliklar)

    esik_tablosu = coklu_esik_tablosu_olustur(gercek_hedef, sizinti_olasiligi, ESIK_LISTESI)
    esik_tablosunu_yazdir(esik_tablosu, "2. DOĞRULAMA KÜMESİ KARAR EŞİĞİ ANALİZİ (n = 518)")
    ince_izgara_ozeti(gercek_hedef, sizinti_olasiligi)
    kararlilik_bayragi_esik_analizi(dogrulama_tablosu, sizinti_olasiligi, ESIK_LISTESI)
    grafikleri_dogrula(esik_tablosu)


if __name__ == "__main__":
    main()

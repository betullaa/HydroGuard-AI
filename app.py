"""
HydroGuard - Streamlit Web Arayüzü

Temel kurumsal tasarım, ortak karar eşiği kaydırıcısı ve dört aktif analiz bölümü:
- Bölüm A: Makine Sızıntı Tahmini
- Bölüm B: Nihai Model Performansı
- Bölüm C: İnteraktif Karar Eşiği Analizi
- Bölüm D: Örnek Kayıt Analizi

Çalıştırma:  .venv\\Scripts\\streamlit.exe run app.py
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from esik_analizi import (
    KUME_DOSYASI,
    VERI_DOSYASI,
    coklu_esik_tablosu_olustur,
    dogrulama_verisini_ve_modeli_yukle,
    esige_gore_performans_hesapla,
    esik_karmasiklik_grafigi_olustur,
    esik_metrik_grafigi_olustur,
    karmasiklik_matrisi_grafigi_olustur,
    sinif_olasiliklarini_hesapla,
)

PROJE_KLASORU = Path(__file__).resolve().parent
MODEL_DOSYASI = PROJE_KLASORU / "modeller" / "hydroguard_model.joblib"
SONUC_DOSYASI = PROJE_KLASORU / "sonuclar" / "nihai_test_sonuclari.json"

# Altı sensör için arayüz başlıkları, birimler, örnekleme bilgileri ve açıklamalar
SENSOR_BILGILERI = {
    "PS1_ortalama": {
        "ad": "PS1 — Ortalama Basınç",
        "kisa_ad": "PS1 — Basınç 1 (bar)",
        "birim": "bar",
        "ornekleme": "100 Hz (6.000 örnek/döngü)",
        "aciklama": "Ana pompa çıkış hattındaki ortalama hidrolik basınç ölçümü.",
        "adim": 0.1,
        "ondalik": 2,
    },
    "PS2_ortalama": {
        "ad": "PS2 — Ortalama Basınç",
        "kisa_ad": "PS2 — Basınç 2 (bar)",
        "birim": "bar",
        "ornekleme": "100 Hz (6.000 örnek/döngü)",
        "aciklama": "İkinci basınç sensör noktasındaki ortalama hidrolik basınç ölçümü.",
        "adim": 0.1,
        "ondalik": 2,
    },
    "FS1_ortalama": {
        "ad": "FS1 — Ortalama Hacimsel Akış",
        "kisa_ad": "FS1 — Hacimsel Akış (L/dk)",
        "birim": "L/dk",
        "ornekleme": "10 Hz (600 örnek/döngü)",
        "aciklama": "Hidrolik devredeki akışkanın 60 saniyelik ortalama hacimsel debisi.",
        "adim": 0.05,
        "ondalik": 2,
    },
    "EPS1_ortalama": {
        "ad": "EPS1 — Ortalama Motor Gücü",
        "kisa_ad": "EPS1 — Motor Gücü (W)",
        "birim": "W",
        "ornekleme": "100 Hz (6.000 örnek/döngü)",
        "aciklama": "Hidrolik pompayı tahrik eden elektrik motorunun ortalama güç tüketimi.",
        "adim": 1.0,
        "ondalik": 2,
    },
    "TS1_ortalama": {
        "ad": "TS1 — Ortalama Sıcaklık",
        "kisa_ad": "TS1 — Sıcaklık (°C)",
        "birim": "°C",
        "ornekleme": "1 Hz (60 örnek/döngü)",
        "aciklama": "Hidrolik akışkanın çalışma döngüsü boyunca ölçülen ortalama sıcaklığı.",
        "adim": 0.1,
        "ondalik": 2,
    },
    "VS1_ortalama": {
        "ad": "VS1 — Ortalama Titreşim",
        "kisa_ad": "VS1 — Titreşim (mm/sn)",
        "birim": "mm/sn",
        "ornekleme": "1 Hz (60 örnek/döngü)",
        "aciklama": "Sistem üzerinde ölçülen ortalama mekanik titreşim genliği.",
        "adim": 0.005,
        "ondalik": 3,
    },
}


def sayfa_tasarimini_uygula():
    # Koyu lacivert ve turkuaz/kehribar vurgulu, masaüstü ve mobilde taşmayan kart stilleri
    st.markdown(
        """
        <style>
        .hg-baslik-karti {
            background: linear-gradient(135deg, #0F172A 0%, #1E293B 100%);
            border-left: 6px solid #06B6D4;
            border-radius: 12px;
            padding: 1.4rem 1.6rem;
            color: #F8FAFC;
            margin-bottom: 1.2rem;
            box-sizing: border-box;
        }
        .hg-baslik-karti h1 {
            margin: 0;
            font-size: 2rem;
            color: #F8FAFC;
            letter-spacing: 0.3px;
        }
        .hg-baslik-karti p {
            margin: 0.4rem 0 0 0;
            color: #CBD5E1;
            font-size: 1rem;
        }
        .hg-rozet {
            display: inline-block;
            background-color: rgba(6, 182, 212, 0.18);
            color: #22D3EE;
            border: 1px solid rgba(34, 211, 238, 0.4);
            padding: 0.2rem 0.65rem;
            border-radius: 999px;
            font-size: 0.8rem;
            margin-top: 0.7rem;
            margin-right: 0.4rem;
        }
        .hg-metrik-karti {
            background-color: #0F172A;
            border: 1px solid #334155;
            border-top: 4px solid #06B6D4;
            border-radius: 10px;
            padding: 1rem 1.1rem;
            color: #F8FAFC;
            margin-bottom: 0.8rem;
            box-sizing: border-box;
        }
        .hg-metrik-adi {
            color: #94A3B8;
            font-size: 0.85rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.5px;
        }
        .hg-metrik-deger {
            color: #F8FAFC;
            font-size: 1.85rem;
            font-weight: 700;
            margin: 0.25rem 0;
        }
        .hg-metrik-aciklama {
            color: #CBD5E1;
            font-size: 0.85rem;
            line-height: 1.35;
        }
        .hg-sonuc-karti {
            border-radius: 12px;
            padding: 1.25rem 1.4rem;
            color: #F8FAFC;
            margin-top: 0.8rem;
            box-sizing: border-box;
        }
        .hg-sonuc-yok {
            background: linear-gradient(135deg, #0F172A 0%, #134E4A 100%);
            border-left: 6px solid #22D3EE;
        }
        .hg-sonuc-var {
            background: linear-gradient(135deg, #0F172A 0%, #451A03 100%);
            border-left: 6px solid #F59E0B;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def modeli_yukle(model_yolu_str):
    # Yalnızca projenin önceden eğitilmiş model dosyası tek sefer yüklenir
    model_yolu = Path(model_yolu_str)
    if not model_yolu.exists():
        return None
    return joblib.load(model_yolu)


@st.cache_data
def test_sonuclarini_yukle(sonuc_yolu_str):
    sonuc_yolu = Path(sonuc_yolu_str)
    if not sonuc_yolu.exists():
        return None
    with open(sonuc_yolu, encoding="utf-8") as dosya:
        return json.load(dosya)


@st.cache_data
def dogrulama_analiz_verisini_hazirla():
    # 518 doğrulama kaydının ham sınıf olasılıkları ve 0.01-0.99 eşik eğrisi tek sefer hesaplanır
    model, ozellik_sirasi, dogrulama_tablosu = dogrulama_verisini_ve_modeli_yukle()
    olasiliklar = sinif_olasiliklarini_hesapla(model, dogrulama_tablosu[ozellik_sirasi])
    sizinti_olasiligi = olasiliklar[:, 1]
    gercek_hedef = dogrulama_tablosu["sizinti"].to_numpy()

    ince_esikler = [round(float(e), 2) for e in np.arange(0.01, 1.00, 0.01)]
    esik_tablosu = coklu_esik_tablosu_olustur(gercek_hedef, sizinti_olasiligi, ince_esikler)
    return {
        "kayit_sayisi": int(len(dogrulama_tablosu)),
        "gercek_yok_sayisi": int((gercek_hedef == 0).sum()),
        "gercek_var_sayisi": int((gercek_hedef == 1).sum()),
        "gercek_hedef": gercek_hedef,
        "sizinti_olasiligi": sizinti_olasiligi,
        "esik_tablosu": esik_tablosu,
    }


@st.cache_data
def test_orneklerini_yukle():
    # Yalnızca bağımsız test kümesindeki 539 kayıt benzersiz dongu_no eşleştirmesiyle yüklenir
    ozellikler = pd.read_csv(VERI_DOSYASI)
    kume_ayrimi = pd.read_csv(KUME_DOSYASI)
    assert ozellikler["dongu_no"].is_unique and kume_ayrimi["dongu_no"].is_unique
    assert (ozellikler["dongu_no"] == kume_ayrimi["dongu_no"]).all()

    egitim_donguleri = set(kume_ayrimi.loc[kume_ayrimi["kume"] == "egitim", "dongu_no"])
    dogrulama_donguleri = set(kume_ayrimi.loc[kume_ayrimi["kume"] == "dogrulama", "dongu_no"])
    test_maskesi = kume_ayrimi["kume"] == "test"

    test_tablosu = (
        ozellikler.loc[test_maskesi]
        .sort_values("dongu_no", ascending=True)
        .reset_index(drop=True)
    )
    test_donguleri = set(test_tablosu["dongu_no"])

    assert len(test_tablosu) == 539
    assert int((test_tablosu["sizinti"] == 0).sum()) == 333
    assert int((test_tablosu["sizinti"] == 1).sum()) == 206
    assert len(test_donguleri & egitim_donguleri) == 0
    assert len(test_donguleri & dogrulama_donguleri) == 0

    return {
        "kayit_sayisi": 539,
        "sizinti_yok_sayisi": 333,
        "sizinti_var_sayisi": 206,
        "dongu_listesi": [int(d) for d in test_tablosu["dongu_no"].tolist()],
        "test_tablosu": test_tablosu,
    }


def yuzde_bicimle(oran):
    return f"%{oran * 100:.2f}".replace(".", ",")


def esik_bicimle(esik):
    return f"{esik:.2f}".replace(".", ",")


def kenar_cubugunu_olustur():
    with st.sidebar:
        st.markdown("## HydroGuard")
        st.caption("Gaussian Naive Bayes • 6 Sensör Ortalaması • 48 Koşul Grubu")
        st.divider()

        st.subheader("Ortak Karar Eşiği")
        secili_esik = st.slider(
            "Sızıntı Karar Eşiği",
            min_value=0.01,
            max_value=0.99,
            value=0.30,
            step=0.01,
            key="ortak_karar_esigi",
            help="Modelin 'Sızıntı var' sınıfını seçmesi için gereken en düşük P(Sızıntı Var) eşiği.",
        )
        st.info(
            f"**Seçili eşik: {esik_bicimle(secili_esik)}**\n\n"
            "• Bölüm A'daki sızıntı kararını ve Bölüm C'deki doğrulama analizini günceller.\n"
            "• Ham sınıf olasılıklarını, Bölüm B'deki nihai test metriklerini (0,30) ve Bölüm D'deki örnek test tahminini (0,30) değiştirmez."
        )
        st.divider()
        st.caption("Aktif analiz bölümleri: A, B, C ve D • Nihai Test Eşiği: 0,30")
    return secili_esik


def olasilik_grafigi_olustur(olasilik_yok, olasilik_var, secili_esik):
    fig = go.Figure(
        go.Bar(
            x=[olasilik_yok * 100, olasilik_var * 100],
            y=["Sızıntı Yok (0)", "Sızıntı Var (1)"],
            orientation="h",
            text=[yuzde_bicimle(olasilik_yok), yuzde_bicimle(olasilik_var)],
            textposition="auto",
            marker_color=["#06B6D4", "#F59E0B"],
        )
    )
    fig.add_vline(
        x=secili_esik * 100,
        line_dash="dash",
        line_color="#94A3B8",
        annotation_text=f"Eşik ({yuzde_bicimle(secili_esik)})",
    )
    fig.update_layout(
        title="Model Sınıf Olasılıkları ve Seçili Karar Eşiği",
        xaxis_title="Olasılık (%)",
        xaxis_range=[0, 105],
        height=230,
        margin={"l": 10, "r": 20, "t": 45, "b": 30},
    )
    return fig


def tahmin_yap(model, ozellik_sirasi, sensor_degerleri):
    # Girilen değerlerin sayısal ve sonlu olduğu doğrulanır; sütun sırası modele birebir uyar
    girdi_dizisi = [float(sensor_degerleri[ozellik]) for ozellik in ozellik_sirasi]
    if not np.isfinite(girdi_dizisi).all():
        raise ValueError("Sensör değerlerinin tamamı sonlu sayısal değer olmalıdır.")

    girdi_tablosu = pd.DataFrame([girdi_dizisi], columns=ozellik_sirasi)
    olasiliklar = sinif_olasiliklarini_hesapla(model, girdi_tablosu)
    return float(olasiliklar[0, 0]), float(olasiliklar[0, 1])


def bolum_a_tahmin_paneli(model_paketi, secili_esik):
    st.subheader("Bölüm A — Makine Sızıntı Tahmini")
    st.write(
        "Altı sensör için 60 saniyelik çalışma döngüsü ortalama değerlerini girin. "
        "Başlangıç değerleri **eğitim kümesi medyanlarıdır**."
    )

    model = model_paketi["model"]
    ozellik_sirasi = model_paketi["ozellik_sirasi"]
    egitim_istatistikleri = model_paketi["egitim_istatistikleri"]

    sensor_degerleri = {}
    aralik_disi_uyarilar = []
    # İki ayrı 3 sütunlu satır kullanımı masaüstü ve mobilde sensör sırasını (1..6) korur
    satir_1 = st.columns(3)
    satir_2 = st.columns(3)
    hucreler = satir_1 + satir_2

    for indeks, ozellik in enumerate(ozellik_sirasi):
        bilgi = SENSOR_BILGILERI[ozellik]
        istatistik = egitim_istatistikleri[ozellik]
        varsayilan = round(float(istatistik["median"]), bilgi["ondalik"])
        egitim_min = float(istatistik["min"])
        egitim_maks = float(istatistik["max"])

        with hucreler[indeks]:
            # min_value/max_value verilmez; böylece kullanıcının girdiği değer sessizce değiştirilmez
            girilen = st.number_input(
                f"{bilgi['ad']} ({bilgi['birim']})",
                value=varsayilan,
                step=float(bilgi["adim"]),
                format=f"%.{bilgi['ondalik']}f",
                key=f"girdi_{ozellik}",
                help=f"Eğitim kümesinde gözlenen aralık: {egitim_min:.2f} – {egitim_maks:.2f} {bilgi['birim']}",
            )
            st.caption(f"Eğitim aralığı: {egitim_min:.{bilgi['ondalik']}f} – {egitim_maks:.{bilgi['ondalik']}f} {bilgi['birim']}")
            sensor_degerleri[ozellik] = girilen

            if not np.isfinite(girilen):
                aralik_disi_uyarilar.append(f"{bilgi['ad']} geçersiz veya sonsuz bir değer içeriyor.")
            elif girilen < egitim_min or girilen > egitim_maks:
                aralik_disi_uyarilar.append(
                    f"{bilgi['ad']} ({girilen:.{bilgi['ondalik']}f} {bilgi['birim']}) "
                    f"eğitim aralığı ({egitim_min:.{bilgi['ondalik']}f} – {egitim_maks:.{bilgi['ondalik']}f}) dışındadır."
                )

    for uyari in aralik_disi_uyarilar:
        st.warning(uyari)

    if st.button("Sızıntı Tahmini Yap", type="primary", width="stretch"):
        try:
            olasilik_yok, olasilik_var = tahmin_yap(model, ozellik_sirasi, sensor_degerleri)
            st.session_state["son_tahmin"] = {
                "olasilik_yok": olasilik_yok,
                "olasilik_var": olasilik_var,
                "sensor_degerleri": dict(sensor_degerleri),
            }
        except ValueError as hata:
            st.error(str(hata))

    # Son hesaplanan ham olasılıklar eşik kaydırıcısı değiştiğinde yeniden kullanılabilir
    if "son_tahmin" not in st.session_state:
        st.info("Tahmin sonucunu ve sınıf olasılıklarını görmek için **Sızıntı Tahmini Yap** butonuna basın.")
        return

    son_tahmin = st.session_state["son_tahmin"]
    if son_tahmin["sensor_degerleri"] != sensor_degerleri:
        st.caption("Sensör girdileri değiştirildi. Güncel girdiler için tekrar **Sızıntı Tahmini Yap** butonuna tıklayın.")

    olasilik_yok = son_tahmin["olasilik_yok"]
    olasilik_var = son_tahmin["olasilik_var"]
    tahmin_sinifi = 1 if olasilik_var >= secili_esik else 0
    esik_metni = esik_bicimle(secili_esik)

    if tahmin_sinifi == 1:
        sinif_metni = "Sızıntı Var (Sınıf 1)"
        kart_sinifi = "hg-sonuc-var"
        aciklama = (
            f"P(Sızıntı Var) skoru ({yuzde_bicimle(olasilik_var)}), seçili karar eşiği "
            f"({esik_metni}) değerine eşit veya üzerinde olduğu için model bu döngüyü "
            "sızıntı sınıfına ayırmıştır."
        )
    else:
        sinif_metni = "Sızıntı Yok (Sınıf 0)"
        kart_sinifi = "hg-sonuc-yok"
        aciklama = (
            f"P(Sızıntı Var) skoru ({yuzde_bicimle(olasilik_var)}), seçili karar eşiği "
            f"({esik_metni}) altında kaldığı için model bu döngüyü sızıntısız sınıfa ayırmıştır."
        )

    st.markdown(
        f"""
        <div class="hg-sonuc-karti {kart_sinifi}">
            <div style="font-size:0.85rem; color:#CBD5E1; text-transform:uppercase;">Tahmin Sonucu (Eşik = {esik_metni})</div>
            <div style="font-size:1.7rem; font-weight:700; margin:0.25rem 0;">{sinif_metni}</div>
            <div style="font-size:0.95rem; color:#E2E8F0;">{aciklama}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_sol, col_sag = st.columns([1, 2])
    with col_sol:
        st.metric("P(Sızıntı Yok = 0)", yuzde_bicimle(olasilik_yok))
        st.metric("P(Sızıntı Var = 1)", yuzde_bicimle(olasilik_var))
        st.caption(f"Kullanılan karar eşiği: **{esik_metni}** (Ham olasılıklar eşikten bağımsızdır.)")
    with col_sag:
        st.plotly_chart(
            olasilik_grafigi_olustur(olasilik_yok, olasilik_var, secili_esik),
            width="stretch",
        )


def performans_kartlari(metrikler):
    f1_degeri = metrikler["f1_score"] if "f1_score" in metrikler else metrikler["f1"]
    kart_bilgileri = [
        (
            "Doğruluk (Accuracy)",
            yuzde_bicimle(metrikler["accuracy"]),
            "Tüm döngüler içinde doğru sınıflandırılanların oranı: (TP + TN) / Toplam.",
        ),
        (
            "Kesinlik (Precision)",
            yuzde_bicimle(metrikler["precision"]),
            "'Sızıntı var' tahminlerinin gerçekte sızıntılı çıkma oranı: TP / (TP + FP).",
        ),
        (
            "Duyarlılık (Recall)",
            yuzde_bicimle(metrikler["recall"]),
            "Gerçek sızıntılı döngülerin yakalanma oranı: TP / (TP + FN).",
        ),
        (
            "F1-Skoru (F1-Score)",
            yuzde_bicimle(f1_degeri),
            "Kesinlik ve duyarlılığın harmonik ortalaması: 2·P·R / (P + R).",
        ),
    ]

    sutunlar = st.columns(4)
    for sutun, (ad, deger, aciklama) in zip(sutunlar, kart_bilgileri):
        with sutun:
            st.markdown(
                f"""
                <div class="hg-metrik-karti">
                    <div class="hg-metrik-adi">{ad}</div>
                    <div class="hg-metrik-deger">{deger}</div>
                    <div class="hg-metrik-aciklama">{aciklama}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def bolum_b_nihai_performans(test_sonuclari):
    kayit_sayisi = int(test_sonuclari["test_kayit_sayisi"])
    sabit_esik = float(test_sonuclari["nihai_karar_esigi"])
    esik_metni = f"{sabit_esik:.2f}".replace(".", ",")

    st.subheader(f"Nihai Test Performansı — {kayit_sayisi} Kayıt — Sabit Eşik {esik_metni}")
    st.write(
        "Aşağıdaki ölçütler eğitimde hiç görülmemiş 10 çalışma koşulu grubundaki "
        f"**{kayit_sayisi} test kaydı** üzerinden önceden kaydedilmiş sabit sonuçlardır. "
        "Kenar çubuğundaki karar eşiği kaydırıcısı veya Bölüm A tahminleri bu sonuçları değiştirmez."
    )

    metrikler = test_sonuclari["test_metrikleri"]
    performans_kartlari(metrikler)

    tn = int(metrikler["tn"])
    fp = int(metrikler["fp"])
    fn = int(metrikler["fn"])
    tp = int(metrikler["tp"])

    sol, sag = st.columns([3, 2])
    with sol:
        fig_matris = karmasiklik_matrisi_grafigi_olustur(tn, fp, fn, tp, sabit_esik)
        fig_matris.update_layout(height=360, margin={"l": 20, "r": 20, "t": 50, "b": 30})
        st.plotly_chart(fig_matris, width="stretch")

    with sag:
        st.markdown("#### Confusion Matrix Özeti")
        ozet_tablo = pd.DataFrame(
            [
                {"Hücre": "TN (Doğru Sızıntı Yok)", "Kayıt": tn, "Açıklama": "Sızıntısız döngü doğru tanındı"},
                {"Hücre": "FP (Yanlış Pozitif)", "Kayıt": fp, "Açıklama": "Sızıntısız döngüde yanlış alarm"},
                {"Hücre": "FN (Yanlış Negatif)", "Kayıt": fn, "Açıklama": "Gerçek sızıntı kaçırıldı"},
                {"Hücre": "TP (Doğru Sızıntı Var)", "Kayıt": tp, "Açıklama": "Gerçek sızıntı doğru yakalandı"},
            ]
        )
        st.dataframe(ozet_tablo, hide_index=True, width="stretch")
        st.caption(
            f"Değerlendirme tarihi: {test_sonuclari['degerlendirme_tarihi']} • "
            f"Model: {test_sonuclari['model_adi']}"
        )


def bolum_c_esik_analizi(dogrulama_paketi, secili_esik):
    st.subheader("Bölüm C — İnteraktif Karar Eşiği Analizi")
    st.write(
        "Karar eşiğinin değiştirilmesi, Gaussian Naive Bayes modelinin sınıflandırma "
        "kararlarını ve değerlendirme ölçütlerini nasıl etkiler?"
    )

    kayit_sayisi = dogrulama_paketi["kayit_sayisi"]
    gercek_yok = dogrulama_paketi["gercek_yok_sayisi"]
    gercek_var = dogrulama_paketi["gercek_var_sayisi"]
    gercek_hedef = dogrulama_paketi["gercek_hedef"]
    sizinti_olasiligi = dogrulama_paketi["sizinti_olasiligi"]
    esik_tablosu = dogrulama_paketi["esik_tablosu"]

    secili_sonuc = esige_gore_performans_hesapla(gercek_hedef, sizinti_olasiligi, secili_esik)
    esik_metni = f"{secili_esik:.2f}".replace(".", ",")

    st.markdown(f"#### Doğrulama Kümesi — {kayit_sayisi} Kayıt — Seçili Eşik {esik_metni}")
    st.caption(
        f"Bu bölüm yalnızca **{kayit_sayisi} kayıtlık doğrulama kümesini** ({gercek_yok} sızıntı yok, "
        f"{gercek_var} sızıntı var) kullanır. Bölüm B'deki 539 kayıtlık nihai test sonuçlarından bağımsızdır."
    )

    performans_kartlari(secili_sonuc)

    # Ortada büyük interaktif karar eşiği - performans grafiği
    fig_metrik = esik_metrik_grafigi_olustur(esik_tablosu, secili_esik)
    fig_metrik.update_traces(hovertemplate="%{y:.2f}%")
    fig_metrik.update_layout(
        yaxis_title="Performans (%)",
        height=420,
        margin={"l": 20, "r": 20, "t": 55, "b": 40},
    )
    st.plotly_chart(fig_metrik, width="stretch")

    # Alt kısımda dinamik Confusion Matrix ve yanında sayısal açıklama tablosu
    tn = int(secili_sonuc["tn"])
    fp = int(secili_sonuc["fp"])
    fn = int(secili_sonuc["fn"])
    tp = int(secili_sonuc["tp"])

    sol_cm, sag_cm = st.columns([3, 2])
    with sol_cm:
        fig_cm = karmasiklik_matrisi_grafigi_olustur(tn, fp, fn, tp, secili_esik)
        fig_cm.update_layout(height=360, margin={"l": 20, "r": 20, "t": 50, "b": 30})
        st.plotly_chart(fig_cm, width="stretch")

    with sag_cm:
        st.markdown(f"#### Doğrulama Confusion Matrix Özeti (Eşik = {esik_metni})")
        cm_tablo = pd.DataFrame(
            [
                {"Hücre": "TN (Doğru Sızıntı Yok)", "Kayıt": tn, "Açıklama": "Sızıntısız döngü doğru tanındı"},
                {"Hücre": "FP (Yanlış Pozitif)", "Kayıt": fp, "Açıklama": "Sızıntısız döngüde yanlış alarm"},
                {"Hücre": "FN (Yanlış Negatif)", "Kayıt": fn, "Açıklama": "Gerçek sızıntı kaçırıldı"},
                {"Hücre": "TP (Doğru Sızıntı Var)", "Kayıt": tp, "Açıklama": "Gerçek sızıntı doğru yakalandı"},
            ]
        )
        st.dataframe(cm_tablo, hide_index=True, width="stretch")
        st.caption(
            f"Toplam pozitif tahmin (TP + FP): **{tp + fp}** • "
            f"Gerçek sızıntılı kayıt (TP + FN): **{gercek_var}**"
        )

    # Karar eşiğine göre hata dağılımı (TP, TN, FP, FN) grafiği
    fig_hata = esik_karmasiklik_grafigi_olustur(esik_tablosu, secili_esik)
    fig_hata.update_traces(hovertemplate="%{y} kayıt")
    fig_hata.update_layout(height=390, margin={"l": 20, "r": 20, "t": 55, "b": 40})
    st.plotly_chart(fig_hata, width="stretch")


ORIJINAL_SIZINTI_ETIKETLERI = {
    0: "0 — Sızıntı Yok",
    1: "1 — Zayıf Sızıntı",
    2: "2 — Ciddi Sızıntı",
}


def tahmin_turunu_belirle(gercek_durum, tahmin_edilen_durum):
    if gercek_durum == 0 and tahmin_edilen_durum == 0:
        return {
            "kod": "TN",
            "baslik": "Doğru Tahmin — TN (Doğru Negatif)",
            "dogru_mu": True,
            "aciklama": "Model, gerçekte sızıntı bulunmayan bu çalışma döngüsünü doğru biçimde sızıntısız olarak sınıflandırmıştır.",
        }
    if gercek_durum == 1 and tahmin_edilen_durum == 1:
        return {
            "kod": "TP",
            "baslik": "Doğru Tahmin — TP (Doğru Pozitif)",
            "dogru_mu": True,
            "aciklama": "Model, gerçekte sızıntı bulunan bu çalışma döngüsünü doğru biçimde sızıntılı olarak tespit etmiştir.",
        }
    if gercek_durum == 0 and tahmin_edilen_durum == 1:
        return {
            "kod": "FP",
            "baslik": "Yanlış Tahmin — FP (Yanlış Pozitif / Yanlış Alarm)",
            "dogru_mu": False,
            "aciklama": "Model, gerçekte sızıntı bulunmayan bu çalışma döngüsünde yanlış alarm üreterek sızıntı var tahmininde bulunmuştur.",
        }
    return {
        "kod": "FN",
        "baslik": "Yanlış Tahmin — FN (Yanlış Negatif / Kaçırılan Sızıntı)",
        "dogru_mu": False,
        "aciklama": "Model, gerçekte sızıntı bulunan bu çalışma döngüsünü sızıntısız olarak sınıflandırmıştır.",
    }


def ornek_kayit_analizi(model, ozellik_sirasi, satir_serisi, sabit_esik=0.30):
    # Modele yalnızca 6 sayısal sensör özniteliği beklenen sırayla verilir; metaveriler dahil edilmez
    beklenen_sira = [
        "PS1_ortalama",
        "PS2_ortalama",
        "FS1_ortalama",
        "EPS1_ortalama",
        "TS1_ortalama",
        "VS1_ortalama",
    ]
    assert list(ozellik_sirasi) == beklenen_sira
    assert list(model.classes_) == [0, 1]

    sensor_degerleri = {oz: float(satir_serisi[oz]) for oz in ozellik_sirasi}
    olasilik_yok, olasilik_var = tahmin_yap(model, ozellik_sirasi, sensor_degerleri)

    gercek_durum = int(satir_serisi["sizinti"])
    tahmin_edilen_durum = 1 if olasilik_var >= sabit_esik else 0
    karsilastirma = tahmin_turunu_belirle(gercek_durum, tahmin_edilen_durum)

    return {
        "dongu_no": int(satir_serisi["dongu_no"]),
        "sensor_degerleri": sensor_degerleri,
        "gercek_durum": gercek_durum,
        "tahmin_edilen_durum": tahmin_edilen_durum,
        "olasilik_yok": olasilik_yok,
        "olasilik_var": olasilik_var,
        "sabit_esik": float(sabit_esik),
        "pompa_sizintisi_orijinal": int(satir_serisi["pompa_sizintisi_orijinal"]),
        "kararlilik_bayragi": int(satir_serisi["kararlilik_bayragi"]),
        "grup_kimligi": str(satir_serisi["grup_kimligi"]),
        **karsilastirma,
    }


def bolum_e_ornek_analizi(model_paketi, test_ornek_paketi, sabit_esik=0.30):
    st.subheader("Bölüm D — Örnek Kayıt Analizi")
    st.markdown("#### Örnek Test Tahmini — Sabit Eşik: 0,30")
    st.write(
        "Eğitimde hiç görülmemiş **539 kayıtlık bağımsız test kümesinden** (`333` sızıntı yok, `206` sızıntı var) "
        "bir çalışma döngüsü seçerek altı sensör değerini, gerçek sızıntı etiketini ve kilitlenmiş `GaussianNB` "
        "modelinin **sabit 0,30 karar eşiğindeki** tahminini karşılaştırın."
    )

    test_tablosu = test_ornek_paketi["test_tablosu"]
    dongu_listesi = test_ornek_paketi["dongu_listesi"]
    model = model_paketi["model"]
    ozellik_sirasi = model_paketi["ozellik_sirasi"]

    dongu_satir_sozlugu = {int(satir["dongu_no"]): satir for _, satir in test_tablosu.iterrows()}

    def dongu_etiketi_bicimle(dongu_no):
        satir = dongu_satir_sozlugu[int(dongu_no)]
        gercek_metin = "Sızıntı Var (1)" if int(satir["sizinti"]) == 1 else "Sızıntı Yok (0)"
        return f"Döngü No: {int(dongu_no)} — Gerçek: {gercek_metin} • Grup: {satir['grup_kimligi']}"

    secili_dongu = st.selectbox(
        "İncelenecek Çalışma Döngüsünü Seçin",
        options=dongu_listesi,
        index=0,
        format_func=dongu_etiketi_bicimle,
        key="bolum_e_dongu_secimi",
    )
    st.caption(
        "Önceden tamamlanan nihai test değerlendirmesinden seçilmiş sunum örnekleri: "
        "**TN — Döngü 466** • **TP — Döngü 476** • **FP — Döngü 469** • **FN — Döngü 527**"
    )

    secili_satir = dongu_satir_sozlugu[int(secili_dongu)]
    analiz = ornek_kayit_analizi(model, ozellik_sirasi, secili_satir, sabit_esik=sabit_esik)

    # 1. Seçilen döngünün altı sensör değeri (salt-okunur kartlar)
    st.markdown(f"#### 1. Döngü No: {analiz['dongu_no']} — Altı Sensör Ölçüm Ortalaması")
    satir_1 = st.columns(3)
    satir_2 = st.columns(3)
    hucreler = satir_1 + satir_2

    for indeks, ozellik in enumerate(ozellik_sirasi):
        bilgi = SENSOR_BILGILERI[ozellik]
        deger = analiz["sensor_degerleri"][ozellik]
        ondalik = bilgi["ondalik"]
        with hucreler[indeks]:
            st.markdown(
                f"""
                <div class="hg-metrik-karti">
                    <div class="hg-metrik-adi">{bilgi['ad']}</div>
                    <div class="hg-metrik-deger">{deger:.{ondalik}f} {bilgi['birim']}</div>
                    <div class="hg-metrik-aciklama">{bilgi['aciklama']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # 2. Gerçek durum ve model tahmini karşılaştırma kartları
    st.markdown("#### 2. Gerçek Durum ve Model Tahmini Karşılaştırması (Sabit Eşik: 0,30)")
    gercek_sinif_metni = "Sızıntı Var (Sınıf 1)" if analiz["gercek_durum"] == 1 else "Sızıntı Yok (Sınıf 0)"
    gercek_kart_sinifi = "hg-sonuc-var" if analiz["gercek_durum"] == 1 else "hg-sonuc-yok"
    orijinal_etiket = ORIJINAL_SIZINTI_ETIKETLERI[analiz["pompa_sizintisi_orijinal"]]

    tahmin_sinif_metni = "Sızıntı Var (Sınıf 1)" if analiz["tahmin_edilen_durum"] == 1 else "Sızıntı Yok (Sınıf 0)"
    tahmin_kart_sinifi = "hg-sonuc-var" if analiz["tahmin_edilen_durum"] == 1 else "hg-sonuc-yok"

    col_gercek, col_tahmin = st.columns(2)
    with col_gercek:
        st.markdown(
            f"""
            <div class="hg-sonuc-karti {gercek_kart_sinifi}">
                <div style="font-size:0.85rem; color:#CBD5E1; text-transform:uppercase;">Gerçek Durum (Veri Seti Etiketi)</div>
                <div style="font-size:1.7rem; font-weight:700; margin:0.25rem 0;">{gercek_sinif_metni}</div>
                <div style="font-size:0.95rem; color:#E2E8F0;">
                    İkili hedef etiket: <b>{analiz['gercek_durum']}</b> • Orijinal sızıntı seviyesi: <b>{orijinal_etiket}</b>
                    (Modelin temel hedefi ikili sınıflandırmadır.)
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_tahmin:
        st.markdown(
            f"""
            <div class="hg-sonuc-karti {tahmin_kart_sinifi}">
                <div style="font-size:0.85rem; color:#CBD5E1; text-transform:uppercase;">Modelin Tahmini (Sabit Eşik = 0,30)</div>
                <div style="font-size:1.7rem; font-weight:700; margin:0.25rem 0;">{tahmin_sinif_metni}</div>
                <div style="font-size:0.95rem; color:#E2E8F0;">
                    P(Sızıntı Var = 1): <b>{yuzde_bicimle(analiz['olasilik_var'])}</b> •
                    P(Sızıntı Yok = 0): <b>{yuzde_bicimle(analiz['olasilik_yok'])}</b> (Sabit karar eşiği: <b>0,30</b>)
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if analiz["dogru_mu"]:
        st.success(f"**{analiz['baslik']}:** {analiz['aciklama']}")
    else:
        st.warning(f"**{analiz['baslik']}:** {analiz['aciklama']}")

    # 3. Sınıf skorlarının görselleştirilmesi
    st.markdown("#### 3. Sınıf Skorları ve Olasılık Grafiği")
    col_skor, col_grafik = st.columns([1, 2])
    with col_skor:
        st.metric("P(Sızıntı Yok = 0)", yuzde_bicimle(analiz["olasilik_yok"]))
        st.metric("P(Sızıntı Var = 1)", yuzde_bicimle(analiz["olasilik_var"]))
        st.caption("Bu bölümde kenar çubuğu kaydırıcısı kullanılmaz; nihai test eşiği olan **0,30** sabittir.")
    with col_grafik:
        st.plotly_chart(
            olasilik_grafigi_olustur(analiz["olasilik_yok"], analiz["olasilik_var"], sabit_esik),
            width="stretch",
        )


def main():
    st.set_page_config(
        page_title="HydroGuard — Hidrolik Pompa Sızıntı Tahmin Sistemi",
        page_icon="💧",
        layout="wide",
    )
    sayfa_tasarimini_uygula()

    st.markdown(
        """
        <div class="hg-baslik-karti">
            <h1>HydroGuard</h1>
            <p>Naive Bayes Tabanlı Hidrolik Pompa Sızıntı Tahmin Sistemi</p>
            <span class="hg-rozet">Gaussian Naive Bayes</span>
            <span class="hg-rozet">6 Sensör Ortalaması</span>
            <span class="hg-rozet">UCI Hydraulic Systems (n = 2.205)</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    model_paketi = modeli_yukle(str(MODEL_DOSYASI))
    if model_paketi is None:
        st.error(
            f"Eğitilmiş model dosyası bulunamadı: `{MODEL_DOSYASI}`. "
            "Uygulama kendi kendine model eğitmez; lütfen önce `model_egit.py` betiğinin çıktısını kontrol edin."
        )
        st.stop()

    test_sonuclari = test_sonuclarini_yukle(str(SONUC_DOSYASI))
    if test_sonuclari is None:
        st.error(
            f"Nihai test sonuç dosyası bulunamadı: `{SONUC_DOSYASI}`. "
            "Lütfen önce `nihai_test.py` betiğinin çıktısını kontrol edin."
        )
        st.stop()

    secili_esik = kenar_cubugunu_olustur()
    dogrulama_paketi = dogrulama_analiz_verisini_hazirla()
    test_ornek_paketi = test_orneklerini_yukle()

    sekme_a, sekme_b, sekme_c, sekme_d = st.tabs(
        [
            "A. Makine Sızıntı Tahmini",
            "B. Nihai Model Performansı",
            "C. İnteraktif Karar Eşiği Analizi",
            "D. Örnek Kayıt Analizi",
        ]
    )

    with sekme_a:
        bolum_a_tahmin_paneli(model_paketi, secili_esik)
    with sekme_b:
        bolum_b_nihai_performans(test_sonuclari)
    with sekme_c:
        bolum_c_esik_analizi(dogrulama_paketi, secili_esik)
    with sekme_d:
        bolum_e_ornek_analizi(model_paketi, test_ornek_paketi, sabit_esik=0.30)


if __name__ == "__main__":
    main()

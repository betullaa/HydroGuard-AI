# HYDROGUARD AI — HOCANIN SORABİLECEĞİ TEKNİK SORULAR VE CEVAPLARI (28 SORU & CEVAP)

Bu belge, proje sunumu sırasında ders hocasının sorabileceği **28 temel ve ileri düzey teknik soruyu** ve projenin gerçek kodlarına/sonuçlarına dayanan net cevaplarını içerir.

---

### Soru 1: Bu projede neden Naive Bayes algoritmasını tercih ettiniz?
**Cevap:** Naive Bayes; az sayıda parametreyle çok hızlı eğitilebilen, matematiksel temeli (Bayes teoremi) tamamen şeffaf ve yorumlanabilir olan olasılıksal bir sınıflandırma algoritmasıdır. Her çalışma döngüsünü temsil eden 6 sensör ortalaması üzerinde sınıf bazlı ortalama ve standart sapmaları doğrudan öğrendiği için, hangi sensörün hangi sınıfta nasıl değiştiğini ders kapsamında açıkça incelememize ve açıklamamıza olanak tanımıştır.

### Soru 2: Naive Bayes türleri arasından neden `GaussianNB` seçildi? (`MultinomialNB` veya `BernoulliNB` neden kullanılmadı?)
**Cevap:** `MultinomialNB` kelime frekansları gibi kesikli sayım verileri, `BernoulliNB` ise ikili (`0/1`) var-yok öznitelikleri için tasarlanmıştır. Bizim 6 özniteliğimiz basınç (`bar`), debi (`L/dk`), güç (`W`), sıcaklık (`°C`) ve titreşim (`mm/sn`) gibi **sürekli (`float64`) fiziksel ölçümlerdir**. Sürekli sayısal değişkenlerin sınıf içi olasılık yoğunluğunu Normal (Gaussian) dağılımla modelleyen varyant `GaussianNB` olduğu için bu algoritma seçilmiştir.

### Soru 3: Veri setinde başka sensörler de varken neden yalnızca bu 6 özniteliği kullandınız?
**Cevap:** Seçtiğimiz 6 sensör (`PS1`, `PS2`, `FS1`, `EPS1`, `TS1`, `VS1`), hidrolik pompanın durumunu beş farklı fiziksel boyutta (hat basıncı, hacimsel debi, motor elektrik gücü, yağ sıcaklığı ve mekanik titreşim) temsil etmektedir. Tüm basınç ve sıcaklık sensörlerini (`PS1..PS6`, `TS1..TS4`) aynı anda eklemek, zaten çok yüksek olan çoklu doğrusal bağlantıyı (korelasyonu) daha da artırarak Naive Bayes'in koşullu bağımsızlık varsayımını aşırı derecede bozacaktır. Ayrıca 6 temel sensör, kullanıcının web arayüzünde (Bölüm A) kolayca veri girip tahmin alabilmesini sağlamıştır.

### Soru 4: Ham sensör dosyalarında 6.000 sütun varken neden her döngü için tek bir ortalama değer çıkardınız?
**Cevap:** 60 saniyelik bir çalışma döngüsünde `100 Hz` sensörlerde 6.000, `10 Hz` sensörde 600, `1 Hz` sensörlerde 60 sütun (toplam 18.720 zaman adımı) bulunmaktadır. Farklı frekanslardaki bu zaman serilerini döngü düzeyinde ortak bir tabloda hizalamak, gürültüyü azaltmak ve her döngüyü 6 fiziksel büyüklükle temsil etmek için `veri_hazirla.py` içinde satır bazlı aritmetik ortalama (`mean(axis=1)`) alınmıştır.

### Soru 5: Orijinal veri setinde pompa sızıntısı 3 sınıflı (`0, 1, 2`) iken neden ikili sınıflandırmaya (`0, 1`) dönüştürdünüz?
**Cevap:** `profile.txt` içindeki 3. sütunda `0` sızıntı yok (`1.221` kayıt), `1` zayıf sızıntı (`492` kayıt) ve `2` ciddi sızıntı (`492` kayıt) anlamına gelir. Temel mühendislik problemimiz *"Pompa sağlıklı mı, yoksa iç sızıntı başladı mı?"* sorusuna yanıt vermektir. Bu nedenle `(pompa_sizintisi > 0).astype(int)` dönüşümüyle `1` ve `2` seviyeleri `1 = Sızıntı Var` (`984` kayıt) sınıfında birleştirilmiş, `0 = Sızıntı Yok` (`1.221` kayıt) korunmuştur.

### Soru 6: Veriyi neden ikiye (Eğitim/Test) değil de üçe (Eğitim / Doğrulama / Test) böldünüz?
**Cevap:** Modelimizde varsayılan `0,50` karar eşiği yerine farklı karar eşiklerini (`0,01–0,99`) denedik ve `0,30` eşiğini seçtik. Eğer karar eşiğini Test kümesi üzerindeki sonuçlara bakarak seçseydik, test kümesini model/eşik seçiminde kullanmış olurduk ve test başarısı yanlı (iyimser) çıkardı. Bu yüzden **1.148 eğitim kaydını** `fit()` için, **518 doğrulama kaydını** karar eşiği analizi (Bölüm C) için, **539 test kaydını** ise sabitlenen `0,30` eşiğiyle tek seferlik nihai değerlendirme (Bölüm B ve E) için ayırdık.

### Soru 7: Standart `train_test_split` yerine neden `StratifiedGroupKFold` kullandınız?
**Cevap:** Deney sırasında aynı soğutucu, valf ve akümülatör çalışma koşulları ardışık onlarca döngü boyunca sabit tutulmuştur. Rastgele `train_test_split` kullanıldığında aynı çalışma koşulundaki birbirine çok benzeyen ardışık döngüler hem eğitim hem test kümesine düşer. `StratifiedGroupKFold` ise hem aynı çalışma koşulu grubunun (`grup_kimligi`) tek bir kümede kalmasını sağlar hem de kümelerdeki sızıntı sınıfı oranını dengeler.

### Soru 8: Veri sızıntısı (data leakage) nedir ve projenizde bunu nasıl engellediniz?
**Cevap:** Veri sızıntısı, test aşamasında bilinmemesi gereken bilginin veya test örneklerine aşırı benzeyen ikiz kayıtların eğitim sürecine karışmasıdır. Projemizde üç önlemle engellenmiştir:
1. 48 çalışma koşulu grubu (`S<sogutucu>-V<valf>-A<akumulator>`) hiçbir zaman iki küme arasında bölünmemiştir (`Eğitim ∩ Doğrulama = 0`, `Eğitim ∩ Test = 0`, `Doğrulama ∩ Test = 0`).
2. `profile.txt` içindeki metaveriler (`sogutucu, valf, akumulator, kararlilik_bayragi, grup_kimligi`) modele girdi olarak verilmemiştir.
3. Arayüzdeki eğitim referans aralıkları ve medyanlar yalnızca 1.148 eğitim kaydından hesaplanmıştır.

### Soru 9: Grup kimliğini oluştururken neden pompa sızıntısı etiketini grup anahtarına dahil etmediniz?
**Cevap:** Eğer pompa sızıntısı etiketini grup anahtarına dahil etseydik (`soğutucu + valf + sızıntı + akümülatör`), oluşan her grup hedef sınıf açısından `%100` saf (tek sınıflı) olurdu ve aynı çalışma koşulunun sızıntısız döngüleri eğitime, sızıntılı döngüleri teste düşebilirdi. Sızıntıyı anahtardan çıkararak (`soğutucu + valf + akümülatör` = 48 grup), her çalışma koşulu grubunun içinde hem sağlam hem sızıntılı döngülerin birlikte kalmasını sağladık.

### Soru 10: Hedefiniz %60 / %20 / %20 ayrımı iken neden gerçek sayılar 1.148 (%52,06) / 518 (%23,49) / 539 (%24,44) çıktı?
**Cevap:** 48 çalışma koşulu grubunun büyüklükleri eşit değildir. Çoğu grup 30 döngü içerirken, üç büyük grup (`S3-V100-A130`: 312 döngü, `S20-V100-A90`: 288 döngü, `S100-V100-A90`: 285 döngü) toplam verinin yaklaşık `%40`'ını oluşturmaktadır. Grupları bölmeme kısıtı altında `StratifiedGroupKFold` bu büyük grupları katmanlara tam blok halinde yerleştirdiği için küme oranları `%52,06 / %23,49 / %24,44` olarak gerçekleşmiştir.

### Soru 11: `profile.txt` dosyasındaki `kararlilik_bayragi` (stable flag) nedir? Bu kayıtları neden silmediniz ve modele girdi olarak vermediniz?
**Cevap:** `kararlilik_bayragi`, ilgili döngüde hidrolik sistemin ısıl/statik dengeye ulaşıp ulaşmadığını (`0`: kararlı, `1`: henüz kararlı olmayabilir) gösteren bir deney metaverisidir. Gerçek çalışma ortamında da makineler ısınma ve geçiş rejimlerinden geçtiği için bu 756 kaydı silmedik. Ancak bu bayrak gerçek bir sensör ölçümü olmadığı (etiketleyici tarafından sonradan eklendiği) için modele girdi özniteliği olarak vermedik; yalnızca modelin kararlı ve geçiş rejimlerindeki başarısını ayrı ayrı analiz etmek için kullandık.

### Soru 12: `GaussianNB` eğitim sırasında (`model.fit()`) tam olarak hangi matematiksel değerleri öğrenir?
**Cevap:** 1.148 eğitim kaydı üzerinden:
1. İki sınıfın kayıt sayılarını (`class_count_ = [556, 592]`) ve önsel olasılıklarını (`class_prior_ = [0.4843, 0.5157]`),
2. Her sınıf (`0` ve `1`) için 6 sensör özniteliğinin örneklem ortalamasını (`model.theta_`, `2 × 6` matris) ve örneklem varyansını (`model.var_`, `2 × 6` matris) hesaplar. Toplamda 26 sayısal parametre öğrenir.

### Soru 13: `GaussianNB` için öznitelik ölçeklendirme (`StandardScaler` veya `MinMaxScaler`) yapmanız gerekir miydi?
**Cevap:** Hayır. Uzaklık tabanlı algoritmaların (`KNN`, `SVM`) aksine `GaussianNB`, her özniteliğin olasılık yoğunluğunu kendi sınıf ortalaması ($\mu_{i,y}$) ve kendi standart sapması ($\sigma_{i,y}$) üzerinden bağımsız olarak normalize eder: $\frac{(x_i - \mu_{i,y})^2}{2\sigma^2_{i,y}}$. Bu nedenle doğrusal ölçeklendirme Gaussian olasılık oranlarını değiştirmez, üstelik ölçeklendirme yapmamak sensör değerlerinin gerçek fiziksel birimlerinde (`bar`, `W`, `L/dk`) doğrudan yorumlanabilmesini sağlar.

### Soru 14: Sınıf olasılıkları (`predict_proba`) nasıl hesaplanıyor?
**Cevap:** `model.predict_proba(X)` fonksiyonu her sınıf $c \in \{0, 1\}$ için önce log-olabilirlik toplamını hesaplar:
$$\log P(y=c) + \sum_{i=1}^{6} \log \mathcal{N}(x_i \mid \mu_{i,c}, \sigma^2_{i,c})$$
Ardından `log-sum-exp` yöntemiyle bu değerleri üstel uzaya çevirip iki sınıfın toplamına bölerek toplamı `1,0` olan $[P(y=0 \mid X),\, P(y=1 \mid X)]$ olasılıklarını döndürür. `esik_analizi.sinif_olasiliklarini_hesapla()` fonksiyonumuz her çağrıda `model.classes_ == [0, 1]` sırasını, değerlerin sonlu olduğunu ve satır toplamlarının `1,0` olduğunu `assert` ile doğrular.

### Soru 15: Modelin Recall (Duyarlılık) değeri neden düşük çıktı (Doğrulamada %44,09, Testte %41,26)?
**Cevap:** Üç temel bilimsel nedeni vardır:
1. **Döngü Ortalaması Kaybı:** 60 saniyelik `100 Hz` (6.000 noktalı) basınç ve güç sinyallerini tek bir ortalamaya indirgemek, özellikle zayıf sızıntılarda (`1`) döngü içindeki kısa süreli basınç düşümlerini gizlemektedir.
2. **Yüksek Korelasyon (`PS1–PS2 r = 0,9948`):** `GaussianNB` bağımsızlık varsayımı nedeniyle korelasyonlu basınç sensörlerini çift ağırlıklandırmakta ve ortalama basıncı normal görünen sızıntılı döngülere aşırı düşük `P(1)` skoru vermektedir.
3. **Görülmemiş Koşul Grupları:** Test kümesindeki 10 çalışma koşulu grubu eğitimde hiç görülmemiştir.

### Soru 16: `PS1` ve `PS2` arasındaki `0,9948` korelasyon `GaussianNB` modelini nasıl etkiliyor?
**Cevap:** `GaussianNB`, $P(X \mid y) = \prod_{i=1}^6 P(x_i \mid y)$ formülünde `PS1` ve `PS2`'yi birbirinden bağımsız iki ayrı kanıt gibi çarpar. Oysa `PS1` ve `PS2` neredeyse aynı basınç bilgisini taşır (`r = 0,9948`). Bu durum basınç özniteliğinin model kararında iki kat ağırlık kazanmasına ve olasılık dağılımının orta bölgeden (`0,50` civarından) uçlara (`< 0,10` veya `> 0,99`) itilmesine yol açar.

### Soru 17: Karar eşiğini neden varsayılan `0,50` yerine `0,30` olarak seçtiniz?
**Cevap:** Doğrulama kümesinde (`n = 518`) `0,50` eşiğinde model 186 gerçek sızıntının yalnızca 37'sini yakalayabiliyordu (`Recall = %19,89`, `F1 = %33,18`). Eşiği `0,30`'a indirdiğimizde yakalanan sızıntı sayısı iki katından fazla artarak **82'ye** (`Recall = %44,09`) ve F1-Skoru **`%49,55`'e** yükseldi. Eşiği `0,20` ve altına indirdiğimizde ise yanlış alarmlar `63`'ten `244`–`302`'ye fırladığı için en dengeli eşik olarak `0,30` seçildi.

### Soru 18: Doğrulama kümesinde en yüksek F1-Skoru `0,01` eşiğinde (`%54,55`) çıkmasına rağmen neden `0,01` eşiğini seçmediniz?
**Cevap:** Çünkü `0,01` eşiğinde model 518 doğrulama kaydının 485 tanesine *"Sızıntı Var"* demekte ve sızıntısız 332 döngünün **302 tanesinde yanlış alarm (`FP = 302`, `Precision = %37,73`, `Accuracy = %41,12`)** üretmektedir. Hemen her döngüde alarm veren bir sistem pratikte kullanılamaz. Bu bulgu, sınıf dengesizliği ve eşik seçiminde yalnızca F1-Skoruna bakmanın yanıltıcı olabileceğini, yanlış alarm yükünün (`FP` ve `Precision`) birlikte değerlendirilmesi gerektiğini göstermektedir.

### Soru 19: Accuracy (Doğruluk) ile F1-Skoru arasındaki fark nedir? Hangisi bu problemde daha önemlidir?
**Cevap:** **Accuracy**, hem sağlam (`TN`) hem sızıntılı (`TP`) tüm doğru tahminlerin toplam kayıt sayısına oranıdır; sızıntısız kayıtların çoğunlukta olduğu durumlarda model sızıntıların çoğunu kaçırsa bile (`FN` yüksek olsa bile) `TN` yüksek olduğu için Accuracy yüksek görünebilir. Örneğin `kararlilik_bayragi = 1` test alt grubunda 239 kaydın 233'ü sağlam olduğu için model 6 sızıntının 4'ünü kaçırdığı halde Accuracy `%97,49` çıkmaktadır. **F1-Skoru** ise pozitif sınıfa (`1: Sızıntı Var`) odaklanarak Precision ve Recall'un harmonik ortalamasını alır; bu nedenle arıza tespitinde F1-Skoru, Precision ve Recall ile birlikte Accuracy'den daha bilgilendiricidir.

### Soru 20: Doğrulama kümesinde `0,30` eşiğinde Precision `%56,55` iken Nihai Test kümesinde neden `%85,86` çıktı?
**Cevap:** Gruplu ayrım (`StratifiedGroupKFold`) nedeniyle Doğrulama kümesinde 9 çalışma koşulu grubu, Test kümesinde ise tamamen farklı 10 çalışma koşulu grubu yer almaktadır. Doğrulama kümesindeki bazı geçiş koşulu gruplarında sızıntısız döngüler `0,30–0,38` bandında olasılık alarak `63` yanlış pozitif (`FP`) üretirken, Test kümesindeki 10 koşul grubunda sızıntısız döngüler daha düşük olasılık almış ve yalnızca `14` yanlış pozitif (`FP = 14`, `TN = 319`) oluşmuştur. Buna karşılık her iki kümede de Recall değerleri birbirine yakın (`%44,09` ve `%41,26`) gerçekleşmiştir.

### Soru 21: Model nasıl kaydedildi ve web uygulamasında nasıl yükleniyor?
**Cevap:** Model yalnızca `model_egit.py` içinde eğitilmiş ve `joblib.dump(paket, "modeller/hydroguard_model.joblib")` ile bir sözlük paketi olarak diske kaydedilmiştir. Bu pakette eğitilmiş `GaussianNB` nesnesi (`model`), `ozellik_sirasi`, `sinif_etiketleri`, `varsayilan_esik`, `egitim_istatistikleri` (`min, max, median`) ve `kume_indeksleri` bulunur. `app.py` içinde `@st.cache_resource` dekoratörlü `modeli_yukle()` fonksiyonu bu dosyayı uygulama başlangıcında belleğe tek sefer yükler.

### Soru 22: Streamlit uygulaması (`app.py`) nasıl çalışıyor? Her etkileşimde model yeniden mi eğitiliyor?
**Cevap:** Hayır, `app.py` içinde hiçbir model eğitimi (`fit()`) kodu yoktur. Streamlit, kullanıcı bir bileşenle (kaydırıcı, buton, seçim kutusu) etkileşime girdiğinde `app.py` betiğini yukarıdan aşağıya yeniden çalıştırır; ancak:
- `@st.cache_resource` sayesinde `hydroguard_model.joblib` bellekte tek sefer tutulur,
- `@st.cache_data` sayesinde `nihai_test_sonuclari.json`, 518 doğrulama kaydının olasılıkları (`dogrulama_analiz_verisini_hazirla`), 1.148 eğitim kaydının istatistik/korelasyonları (`egitim_sensor_verisini_yukle`) ve 539 test örneği (`test_orneklerini_yukle`) önbellekten anında okunur.

### Soru 23: Kullanıcı Bölüm A'da bir sensör değeri girip "Sızıntı Tahmini Yap" butonuna bastığında arka planda hangi fonksiyonlar çalışıyor?
**Cevap:**
1. `bolum_a_tahmin_paneli()` içinde 6 `st.number_input` alanından girilen değerler `sensor_degerleri` sözlüğünde toplanır ve eğitim kümesi `[min, max]` aralığı dışındaysa `st.warning` ile uyarı üretilir.
2. Butona basıldığında `tahmin_yap(model, ozellik_sirasi, sensor_degerleri)` çağrılır.
3. `tahmin_yap()`, değerlerin sonlu (`np.isfinite`) olduğunu kontrol eder, `ozellik_sirasi` sütun adlarıyla 1 satırlık bir `pd.DataFrame` oluşturur ve `esik_analizi.sinif_olasiliklarini_hesapla(model, girdi_tablosu)` fonksiyonunu çağırır.
4. `model.predict_proba()` ile hesaplanan `P(0)` ve `P(1)` değerleri `st.session_state["son_tahmin"]` içine kaydedilir, kenar çubuğundaki `secili_esik` ile karşılaştırılarak sınıf kararı (`1 if olasilik_var >= secili_esik else 0`) ve `olasilik_grafigi_olustur()` ile Plotly grafiği ekrana çizilir.

### Soru 24: Kenar çubuğundaki karar eşiği kaydırıcısı değiştirildiğinde Bölüm A'daki ham olasılıklar neden değişmiyor?
**Cevap:** Çünkü `GaussianNB` modelinin ürettiği ham sonsal olasılıklar ($P(y=0 \mid X)$ ve $P(y=1 \mid X)$) yalnızca girilen 6 sensör değerine ve modelin eğitimde öğrendiği $\mu, \sigma^2$ parametrelerine bağlıdır; karar eşiğinden bağımsızdır. Karar eşiği yalnızca bu olasılığın hangi sınırın üzerinde Sınıf `1` olarak etiketleneceğini belirler. `app.py` son hesaplanan ham olasılıkları `st.session_state["son_tahmin"]` içinde sakladığı için kaydırıcı hareket ettiğinde olasılıklar sabit kalır, yalnızca eşik çizgisi ve tahmin edilen sınıf güncellenir.

### Soru 25: Kenar çubuğundaki karar eşiği kaydırıcısı değiştirildiğinde Bölüm B'deki nihai test sonuçları ve Bölüm E'deki örnek test tahmini neden değişmiyor?
**Cevap:** Akademik metodoloji gereği karar eşiği doğrulama kümesinde (Bölüm C) incelenir ve seçilir; **test kümesi üzerinde eşik ayarlaması yapılamaz**. Eğer test kümesi sonuçları kaydırıcıyla değişseydi kullanıcı test verisi üzerinde en iyi eşiği aramış olurdu. Bu nedenle Bölüm B ve Bölüm E, doğrulama aşamasında kilitlenen **`0,30` sabit karar eşiğini** kullanır.

### Soru 26: Bölüm D'deki sensör dağılım grafiklerinde ve korelasyon matrisinde neden 2.205 kaydın tamamı yerine yalnızca 1.148 eğitim kaydını kullandınız?
**Cevap:** Keşifsel veri analizi (EDA), öznitelik dağılımlarının incelenmesi ve korelasyon analizi model geliştirme sürecinin bir parçasıdır. Doğrulama (`518`) ve Test (`539`) kümelerinin tam bağımsızlığını korumak için Bölüm D'deki tüm histogramlar, kutu grafikleri, özet istatistikler ve korelasyon ısı haritası yalnızca `kume == "egitim"` olan **1.148 eğitim kaydı** üzerinden hesaplanmıştır.

### Soru 27: Modelin ürettiği `%100,00` veya `%0,61` gibi olasılık değerleri gerçek fiziksel arıza olasılığı mıdır?
**Cevap:** Hayır. `GaussianNB`'nin koşullu bağımsızlık varsayımı, `PS1–PS2` arasındaki yüksek korelasyon (`r = 0,9948`) nedeniyle ihlal edildiği için model olasılıkları aşırı güvenle `0` veya `1` uçlarına itmektedir (kalibre edilmemiştir). Bu nedenle arayüzümüzde ve raporumuzda bu değerlerin kesin fiziksel arıza olasılığı değil, karar eşiğiyle karşılaştırılan **sınıflandırma güven skoru** olduğu açıkça belirtilmiştir.

### Soru 28: Bu projeyi geliştirmeye devam etseydiniz Recall değerini artırmak için ilk ne yapardınız?
**Cevap:** İlk olarak `veri_hazirla.py` aşamasında her sensörün yalnızca 60 saniyelik ortalamasını almak yerine, döngü içindeki basınç düşümlerini yakalayan **standart sapma, minimum, maksimum ve çeyrekler arası genişlik (IQR)** özniteliklerini eklerdim. İkinci olarak `PS1` ve `PS2` arasındaki `0,9948` korelasyon nedeniyle ikisinden birini çıkararak veya basınç farkını (`PS1 - PS2`) kullanarak bağımsızlık varsayımı ihlalini azaltırdım. Nitekim Aşama 8'de (`Bölüm F`) tam olarak bu iki adımı deneysel olarak gerçekleştirdik.

---

### Soru 29: Aşama 8'de (`Bölüm F`) ANOVA F-Skoru (`SelectKBest`) hangi öznitelikleri öne çıkardı? `VS1_ortalama` ile `VS1_std` arasında neden büyük fark oluştu?
**Cevap:** `deneyler/oznitelik_secimi.py` ve `oznitelik_cikarimi.py` içinde yalnızca 1.148 eğitim kaydı üzerinde `f_classif` uyguladığımızda, en yüksek F-Skorunu `EPS1_ortalama` ($F = 380,04$) ve `FS1_ortalama` ($F = 218,00$) aldı. En çarpıcı fark titreşim sensöründe görüldü: 60 saniyelik ortalama titreşim olan **`VS1_ortalama` ($F = 0,11, p = 0,7454$)** sağlam (`0,6207 mm/sn`) ve sızıntılı (`0,6219 mm/sn`) sınıflarda neredeyse birebir aynı ortalamaya sahip olduğu için sınıfları hiç ayıramadı. Buna karşılık ham `VS1.txt` dosyasından `ddof=1` ile çıkardığımız döngü içi titreşim standart sapması **`VS1_std` ($F = 185,67, p = 2,70 \times 10^{-39}$)** 12 öznitelik içinde en ayırt edici 3. öznitelik oldu. Yani titreşimin ortalama seviyesi değil, döngü içindeki dalgalanması sızıntı durumuyla ilişkili bilgi taşımaktadır.

### Soru 30: Aşama 8'de 6 ortalamaya 6 standart sapma ekleyip 12 özniteliğin tamamını kullandığınızda (`Deney 4.1`) F1-Skoru neden `%49,55`'ten `%33,18`'e düştü, ama `PS2` çıkarılıp 10 öznitelik (`5 Ort + 5 Std`) kullanıldığında (`Deney 4.3`) `%54,12`'ye yükseldi?
**Cevap:** Çünkü 6 yeni standart sapma özniteliği eklendiğinde öznitelikler arasındaki yüksek korelasyonlu (`|r| >= 0,70`) çift sayısı 27'ye çıktı (örneğin `PS1_std – EPS1_std r = 0,9990`, `PS2_ortalama – PS2_std r = 0,9882`, `PS1_ortalama – PS2_ortalama r = 0,9948`). 12 özniteliğin tamamı `GaussianNB` modeline verildiğinde, model basınç ve güç bilgisini 4–6 kez çarparak Sınıf `0`'ın dar varyansını aşırı ağırlıklandırdı ve yalnızca en uçtaki 37 döngüye pozitif tahmin verdi (`TP = 37, F1 = %33,18`). Yedekli `PS2_ortalama` ve `PS2_std` çıkarılıp **10 öznitelik (`5 Ortalama + 5 Std`)** kullanıldığında ise bu çift sayma baskısı azaldı; doğrulama kümesinde hiç yanlış alarm vermeden (`FP = 0, Precision = %100,00`) yakalanan sızıntı sayısı `37`'den **`69`'a** (`Accuracy = %77,41, F1 = %54,12`) yükseldi.

### Soru 31: Yalnızca 6 standart sapma kullanan model (`Deney 4.2`) ile 12 öznitelikli modelin (`Deney 4.1`) doğrulama metrikleri (`TP=37, TN=332, FP=0, FN=149`) neden birebir aynı çıktı?
**Cevap:** Kayıt bazında yaptığımız doğrulamada bu iki modelin ürettiği sürekli `P(Sızıntı Var = 1)` olasılık skorlarının birebir aynı **olmadığını** (ortalama mutlak fark `0,0487`, maksimum fark `0,0977`), ancak her iki modelde de `[0,16 – 0,99]` olasılık aralığında hiçbir doğrulama kaydı bulunmadığını gördük. Her iki modelde de yalnız `S3-V100-A90` (`20` kayıt) ve `S3-V80-A115` (`17` kayıt) koşul gruplarındaki aynı **37 uç sızıntılı döngü** `P(1) ≈ 1,00` almakta, kalan 481 kaydın tamamı `P(1) <= 0,16` altında kalmaktadır. Bu nedenle `0,30` karar eşiği uygulandığında iki model 518 kaydın tamamında birebir aynı ikili sınıf etiketlerini üretmektedir.

### Soru 32: Genel korelasyon ile sınıf içi (class-conditional) korelasyon arasındaki fark nedir ve `GaussianNB` için hangisi önemlidir?
**Cevap:** Genel korelasyon tüm eğitim verisi (`n = 1.148`) bir arada incelendiğinde iki özniteliğin birlikte değişimidir; sınıf içi korelasyon ise sınıf sabit tutulduğunda (`Sınıf 0` içinde `n = 556` veya `Sınıf 1` içinde `n = 592`) özniteliklerin birlikte değişimidir. `GaussianNB` algoritması $P(X \mid y) = \prod_{i=1}^d P(x_i \mid y)$ formülünü kullandığı için **sınıf içi koşullu bağımsızlık** varsayımına dayanır. Eğitim kümemizde `PS1_ortalama` ile `PS2_ortalama` hem genel veride (`r = 0,9948`) hem de her iki sınıfın kendi içinde (`Sınıf 0: 0,9825`, `Sınıf 1: 0,9970`) çok yüksek korelasyon gösterdiği için `GaussianNB`'nin koşullu bağımsızlık varsayımını doğrudan ihlal etmektedir.

### Soru 33: Aşama 9'daki (`Bölüm G`) eğitim verisi miktarı analizini nasıl tasarladınız? Tüm veri setini yeniden mi böldünüz?
**Cevap:** Hayır, 2.205 kaydın eğitim/doğrulama/test ayrımını hiç değiştirmedik ve 539 kayıtlık Test kümesine hiç dokunmadık. `deneyler/egitim_miktari_analizi.py` betiğinde yalnızca **mevcut 1.148 kayıtlık eğitim kümesindeki 29 çalışma koşulu grubunu** kullanarak, hiçbir koşul grubunu ikiye bölmeden yaklaşık `%40`, `%60`, `%80` ve `%100` oranlarında iç içe büyüyen ($G_{40} \subset G_{60} \subset G_{80} \subset G_{100}$) alt kümeler oluşturduk. `%40`, `%60` ve `%80` oranlarını kayıtlı 10 rastgele tohumla (`4201..4210`) tekrarlayarak toplam **31 deney** yaptık ve hepsini sabit 518 doğrulama kaydında (`Eşik = 0,30`) değerlendirdik.

### Soru 34: Eğitim miktarı analizinde `%40` alt kümelerindeki ortalama sızıntı oranı neden `%62,32` çıktı ve `%80` oranında neden 10 tekrarda 9 benzersiz alt küme oluştu?
**Cevap:** Tam eğitim kümesindeki 29 gruptan 28'i toplam `905` kayıtta `%62,98` sızıntı oranına sahiptir; genel oranı `%51,57`'ye düşüren tek grup, `243` kaydının `221`'i sızıntısız olan (`%9,05` sızıntılı) büyük `S3-V100-A130` grubudur. `%40` (`~459` kayıt) seviyesinde bu 243 kayıtlık tek blok seçilmediği için `%40` alt kümelerinin sızıntı oranı doğal olarak ortalama `%62,32` çıkmıştır (`10/10` benzersiz alt küme). `%80` oranında ise 8 tekrar `S3-V100-A130` grubunu dahil ederek 22–23 gruplu farklı alt kümeler üretirken, `Tekrar 3 (Tohum 4203)` ve `Tekrar 9 (Tohum 4209)` `S3-V100-A130` dışındaki kalan **28 grubun tamamını (`905` kayıt)** seçtiği için aynı 28 grupluk alt kümeyi paylaşmıştır (`9/10` benzersiz alt küme).

### Soru 35: `%40` eğitim oranındaki 9. tekrarda (`Tohum 4209`) neden `%93,05` Accuracy ve `%89,29` F1-Skoru çıktı? Bu modeli en iyi model olarak seçebilir miyiz?
**Cevap:** Hayır, kesinlikle seçemeyiz. `Tekrar 9` (`%40`, `446` kayıt, `14` grup) incelendiğinde, eğitimdeki altı `S20` grubundan beşinin ve `S3-V100` gruplarının bu küçük alt kümede dışarıda kaldığı görülmüştür. Seçilen 14 gruptaki sağlam (`Sınıf 0`) döngülerde debi (`FS1_ortalama`) neredeyse sabit olduğu için, modelin öğrendiği **Sınıf `0` `FS1_ortalama` standart sapması `0,4289 L/dk`'dan `0,0572 L/dk`'ya (7,5 kat daha dar) çökmüştür**. Bu yapay daralma doğrulama kümesindeki 150 sızıntılı döngüyü Sınıf `0` dışına iterek şans eseri `TP = 150, FP = 0` üretmiştir. Nitekim aynı `Tohum 4209` alt kümesine `%60` ve `%80` oranlarında kalan normal eğitim grupları eklendiğinde `FS1` standart sapması gerçek fiziksel değerine dönmüş ve F1-Skoru hemen `%33,18`'e düşmüştür. Bu durum, söz konusu sonucun gerçek bir genelleme başarısı değil, **eksik grup örnekleminden kaynaklanan şans eseri bir alt küme uyumu** olduğunu kanıtlar.

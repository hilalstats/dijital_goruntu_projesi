# Morfolojik Analiz ve Watershed Segmentasyonu ile Madeni Para Sayma

**Dijital Görüntü Çözümleme** dersi için geliştirilmiş, tek komutla çalışan ve birbirine temas eden madeni paraları otomatik olarak ayıran Python / OpenCV projesidir.

## 1. Yöntem ve İşlem Hattı

| Adım | Algoritma / Yöntem | Amaç |
| :--- | :--- | :--- |
| 1 | Yeniden Boyutlandırma + Gri Tonlama + Gauss Filtresi | İşlem hızını koruma ve yüksek frekanslı gürültüyü azaltma |
| 2 | Otsu Otomatik Eşikleme | Histograma göre optimum eşik değerini bulup açık/koyu arka planı otomatik algılama |
| 3 | Morfolojik Opening & Closing | Küçük gürültü lekelerini temizleme ve nesne içi boşlukları doldurma |
| 4 | Distance Transform (Öklid Mesafesi) | Her nesnenin merkez çekirdek bölgelerini belirleme |
| 5 | Watershed Segmentasyonu | Birbirine değen madeni paraları ayrı bileşenlere bölme |
| 6 | Kontur Analizi ve Özellik Çıkarımı | Sayım, merkez `(x, y)`, yarıçap (`px`), alan (`px²`), çevre ve dairesellik hesabı |

## 2. Kurulum

```bash
pip install -r requirements.txt
```

## 3. Çalıştırma

Örnek sentetik test görüntüsü ile doğrudan çalıştırmak için:

```bash
python madeni_para_sayma.py
```

Kendi fotoğrafınızla çalıştırmak için:

```bash
python madeni_para_sayma.py paralarim.jpg
```

Çıktıları özel bir klasöre kaydetmek veya eşik oranını ayarlamak için:

```bash
python madeni_para_sayma.py paralarim.jpg --cikti sonuclar --mesafe-orani 0.50
```

## 4. Üretilen Çıktılar

Program çalıştığında `cikti/` klasöründe üç dosya oluşur:
- `sonuc_adimlar.png`: Tüm görüntü işleme adımlarını gösteren 2×3 karşılaştırma paneli
- `tespit_sonucu.png`: Konturları ve numaraları çizilmiş nihai sonuç görseli
- `sonuclar.csv`: Her nesnenin geometrik ölçümlerini içeren UTF-8 CSV tablosu

## 5. Kendi Fotoğrafınız İçin İpuçları
- Madeni paraları düz ve zıt renkli bir yüzeye yerleştirin (koyu masa veya beyaz A4 kağıt).
- Kamerayı mümkün olduğunca dik (kuş bakışı) konumlandırın ve sert gölgeden kaçının.

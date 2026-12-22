# -*- coding: utf-8 -*-
"""
Dijital Görüntü Çözümleme Dersi Projesi
Konu: Morfolojik Analiz ve Watershed Segmentasyonu ile Otomatik Madeni Para Sayma

Özellikler:
- Ön işleme (otomatik yeniden boyutlandırma, gri tonlama, Gauss gürültü azaltma)
- Otsu otomatik eşikleme (koyu ve açık arka planı otomatik algılar)
- Morfolojik Opening + Closing temizleme
- Distance Transform (Öklid mesafe dönüşümü) ile çekirdek tespiti
- Watershed segmentasyonu ile birbirine değen nesneleri ayırma
- Türkçe karakter ve boşluk içeren dosya yollarıyla tam uyumluluk (Windows/Linux/macOS)
- Headless (ekransız) ortamlarda sorunsuz grafik kaydı (Agg backend)
- Görsel özet (6 panel), işaretlenmiş sonuç görseli ve CSV raporu üretimi

Kullanım:
    python madeni_para_sayma.py                       # Örnek görüntü üretir ve analiz eder
    python madeni_para_sayma.py paralarim.jpg         # Kendi fotoğrafınızı analiz eder
    python madeni_para_sayma.py foto.jpg --cikti out  # Çıktıları özel klasöre kaydeder
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from typing import Dict, List, Tuple

import cv2
import matplotlib

# GUI olmayan terminallerde çökme yaşanmaması için Agg backend kullanılır.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def goruntu_oku(dosya_yolu: str) -> np.ndarray:
    """Türkçe karakter veya boşluk içeren yollarda cv2.imread hatasını önler."""
    if not os.path.isfile(dosya_yolu):
        raise FileNotFoundError(f"Görüntü dosyası bulunamadı: {dosya_yolu}")
    ham = np.fromfile(dosya_yolu, dtype=np.uint8)
    goruntu = cv2.imdecode(ham, cv2.IMREAD_COLOR)
    if goruntu is None:
        raise ValueError(f"Görüntü dosyası okunamadı veya desteklenmeyen format: {dosya_yolu}")
    return goruntu


def goruntu_kaydet(dosya_yolu: str, goruntu: np.ndarray) -> None:
    """Türkçe karakter veya boşluk içeren yollarda cv2.imwrite hatasını önler."""
    uzanti = os.path.splitext(dosya_yolu)[1].lower() or ".png"
    basarili, tampon = cv2.imencode(uzanti, goruntu)
    if not basarili:
        raise RuntimeError(f"Görüntü kodlanamadı: {dosya_yolu}")
    tampon.tofile(dosya_yolu)


def boyut_normalize_et(goruntu: np.ndarray, max_kenar: int = 1200) -> Tuple[np.ndarray, float]:
    """Çok yüksek çözünürlüklü telefon fotoğraflarını işlem hızı ve kararlılık için ölçekler."""
    h, w = goruntu.shape[:2]
    en_buyuk = max(h, w)
    if en_buyuk <= max_kenar:
        return goruntu.copy(), 1.0
    olcek = max_kenar / float(en_buyuk)
    yeni_w = int(round(w * olcek))
    yeni_h = int(round(h * olcek))
    return cv2.resize(goruntu, (yeni_w, yeni_h), interpolation=cv2.INTER_AREA), olcek


def ornek_goruntu_olustur(dosya_yolu: str = "ornek_paralar.png") -> str:
    """Birbirine temas eden madeni paralar içeren gerçekçi bir sentetik test görseli üretir."""
    h, w = 600, 800
    rng = np.random.default_rng(42)

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    grad = 18.0 * (1.0 - (xx / w * 0.55 + yy / h * 0.45))
    arkaplan = np.stack([
        np.clip(38 + grad, 0, 255),
        np.clip(44 + grad, 0, 255),
        np.clip(52 + grad, 0, 255),
    ], axis=-1).astype(np.uint8)

    # (merkez_x, merkez_y, yarıçap_px, tip)
    paralar = [
        (165, 165, 62, "altin_halka"),
        (285, 195, 55, "gumus"),
        (485, 160, 48, "gumus"),
        (640, 190, 62, "altin_halka"),
        (210, 395, 48, "gumus"),
        (300, 425, 42, "bronz"),
        (445, 360, 55, "gumus"),
        (548, 398, 55, "gumus"),
        (670, 410, 42, "bronz"),
        (405, 255, 42, "bronz"),
    ]

    goruntu = arkaplan.copy()

    golge_katman = np.zeros_like(goruntu)
    for cx, cy, r, _ in paralar:
        cv2.circle(golge_katman, (cx + 6, cy + 7), r + 2, (16, 16, 16), -1, cv2.LINE_AA)
    golge_katman = cv2.GaussianBlur(golge_katman, (19, 19), 0)
    goruntu = cv2.subtract(goruntu, golge_katman)

    for cx, cy, r, tip in paralar:
        if tip == "altin_halka":
            dis_renk, ic_renk = (95, 182, 222), (182, 190, 196)
            ic_cizgi, dis_cizgi = (135, 175, 195), (68, 130, 165)
        elif tip == "gumus":
            dis_renk, ic_renk = (178, 186, 194), (196, 204, 210)
            ic_cizgi, dis_cizgi = (160, 168, 176), (128, 136, 144)
        else:
            dis_renk, ic_renk = (86, 142, 192), (102, 158, 208)
            ic_cizgi, dis_cizgi = (80, 126, 170), (58, 98, 138)

        cv2.circle(goruntu, (cx, cy), r, dis_renk, -1, cv2.LINE_AA)
        ic_oran = 0.66 if tip == "altin_halka" else 0.84
        cv2.circle(goruntu, (cx, cy), int(r * ic_oran), ic_renk, -1, cv2.LINE_AA)
        cv2.circle(goruntu, (cx, cy), int(r * ic_oran), ic_cizgi, 1, cv2.LINE_AA)
        cv2.circle(goruntu, (cx, cy), r, dis_cizgi, 2, cv2.LINE_AA)

        maske = np.zeros((h, w), dtype=np.uint8)
        cv2.circle(maske, (cx, cy), r, 255, -1)
        parlama = np.clip(
            1.0 - np.hypot(xx - (cx - r * 0.35), yy - (cy - r * 0.35)) / (r * 1.45),
            0.0, 1.0,
        ) * 28.0
        goruntu[maske == 255] = np.clip(
            goruntu[maske == 255].astype(np.float32) + parlama[maske == 255, None],
            0, 255,
        ).astype(np.uint8)

    gurultu = rng.normal(0, 2.5, goruntu.shape).astype(np.float32)
    goruntu = np.clip(goruntu.astype(np.float32) + gurultu, 0, 255).astype(np.uint8)

    hedef_klasor = os.path.dirname(dosya_yolu)
    if hedef_klasor:
        os.makedirs(hedef_klasor, exist_ok=True)
    goruntu_kaydet(dosya_yolu, goruntu)
    return dosya_yolu


def csv_kaydet(dosya_yolu: str, tespitler: List[Dict]) -> None:
    """Tespit edilen madeni paraların geometrik özelliklerini UTF-8 CSV olarak kaydeder."""
    alanlar = ["no", "merkez_x", "merkez_y", "yaricap_px", "alan_px2", "cevre_px", "dairesellik"]
    with open(dosya_yolu, "w", newline="", encoding="utf-8-sig") as f:
        yazici = csv.DictWriter(f, fieldnames=alanlar)
        yazici.writeheader()
        for t in tespitler:
            yazici.writerow(t)


def analiz_et(
    goruntu_yolu: str,
    cikti_klasoru: str = "cikti",
    mesafe_orani: float = 0.50,
) -> Tuple[List[Dict], Dict[str, str]]:
    """
    6 adımlı klasik dijital görüntü çözümleme hattını çalıştırır ve
    görsel + CSV çıktılarını üretir.
    """
    os.makedirs(cikti_klasoru, exist_ok=True)

    ham_bgr = goruntu_oku(goruntu_yolu)
    bgr, olcek = boyut_normalize_et(ham_bgr, max_kenar=1200)

    # 1. Ön işleme: Gri tonlama ve Gauss gürültü azaltma
    gri = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    bulanik = cv2.GaussianBlur(gri, (7, 7), 0)

    # 2. Otsu otomatik eşikleme
    otsu_esik, ikili = cv2.threshold(
        bulanik, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    # Görüntünün kenar piksellerine bakarak açık/koyu arka planı otomatik belirle
    kenar_pikselleri = np.concatenate([ikili[0, :], ikili[-1, :], ikili[:, 0], ikili[:, -1]])
    if float(np.mean(kenar_pikselleri)) > 127.0:
        ikili = cv2.bitwise_not(ikili)

    # 3. Morfolojik temizleme (Opening gürültüyü siler, Closing boşlukları kapatır)
    cekirdek = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    temiz = cv2.morphologyEx(ikili, cv2.MORPH_OPEN, cekirdek, iterations=2)
    temiz = cv2.morphologyEx(temiz, cv2.MORPH_CLOSE, cekirdek, iterations=2)

    # 4. Mesafe dönüşümü ve Watershed işaretçileri
    kesin_arkaplan = cv2.dilate(temiz, cekirdek, iterations=3)
    mesafe = cv2.distanceTransform(temiz, cv2.DIST_L2, 5)
    maks_mesafe = float(mesafe.max())

    sonuc = bgr.copy()
    tespitler: List[Dict] = []

    if maks_mesafe > 0.0:
        _, kesin_onplan = cv2.threshold(
            mesafe, mesafe_orani * maks_mesafe, 255, cv2.THRESH_BINARY
        )
        kesin_onplan = np.uint8(kesin_onplan)
        bilinmeyen = cv2.subtract(kesin_arkaplan, kesin_onplan)

        _, isaretciler = cv2.connectedComponents(kesin_onplan)
        isaretciler = isaretciler + 1
        isaretciler[bilinmeyen == 255] = 0

        # İç doku/yazı kenarlarında erken durmayı önlemek için yumuşak mesafe gradyanı
        mesafe_norm = cv2.normalize(mesafe, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        watershed_giris = cv2.cvtColor(255 - mesafe_norm, cv2.COLOR_GRAY2BGR)
        isaretciler = cv2.watershed(watershed_giris, isaretciler)

        min_alan = max(120, int(bgr.shape[0] * bgr.shape[1] * 0.004))
        etiketler = [int(lbl) for lbl in np.unique(isaretciler) if lbl > 1]

        sayac = 0
        for lbl in etiketler:
            maske = np.uint8((isaretciler == lbl) & (temiz == 255)) * 255
            konturlar, _ = cv2.findContours(maske, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not konturlar:
                continue

            kontur = max(konturlar, key=cv2.contourArea)
            alan = float(cv2.contourArea(kontur))
            if alan < min_alan:
                continue

            cevre = float(cv2.arcLength(kontur, True))
            dairesellik = (4.0 * np.pi * alan / (cevre ** 2)) if cevre > 0 else 0.0
            (cx, cy), yaricap = cv2.minEnclosingCircle(kontur)

            sayac += 1
            cv2.drawContours(sonuc, [kontur], -1, (0, 235, 110), 3, cv2.LINE_AA)

            etiket_yazi = f"#{sayac}"
            (tw, th), _ = cv2.getTextSize(etiket_yazi, cv2.FONT_HERSHEY_SIMPLEX, 0.85, 2)
            tx, ty = int(cx - tw / 2), int(cy + th / 2)
            cv2.putText(
                sonuc, etiket_yazi, (tx, ty),
                cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 5, cv2.LINE_AA,
            )
            cv2.putText(
                sonuc, etiket_yazi, (tx, ty),
                cv2.FONT_HERSHEY_SIMPLEX, 0.85, (15, 23, 42), 2, cv2.LINE_AA,
            )

            tespitler.append({
                "no": sayac,
                "merkez_x": int(round(cx)),
                "merkez_y": int(round(cy)),
                "yaricap_px": round(float(yaricap), 1),
                "alan_px2": int(round(alan)),
                "cevre_px": round(cevre, 1),
                "dairesellik": round(float(min(dairesellik, 1.0)), 3),
            })

    # Çıktı yolları
    adimlar_yolu = os.path.join(cikti_klasoru, "sonuc_adimlar.png")
    sonuc_yolu = os.path.join(cikti_klasoru, "tespit_sonucu.png")
    csv_yolu = os.path.join(cikti_klasoru, "sonuclar.csv")

    goruntu_kaydet(sonuc_yolu, sonuc)
    csv_kaydet(csv_yolu, tespitler)

    # 2x3 özet figürü
    fig, eksenler = plt.subplots(2, 3, figsize=(15, 9.6), facecolor="#F8FAFC")
    fig.subplots_adjust(left=0.02, right=0.98, top=0.89, bottom=0.03, wspace=0.06, hspace=0.22)
    fig.suptitle(
        f"Madeni Para Sayma ve Watershed Segmentasyonu — Tespit Edilen: {len(tespitler)} Adet",
        fontsize=15.5, fontweight="bold", color="#0F172A", y=0.96,
    )

    paneller = [
        (cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), "1. Orijinal Görüntü", None),
        (bulanik, "2. Gri Tonlama + Gauss Filtresi", "gray"),
        (ikili, f"3. Otsu Eşikleme (T = {otsu_esik:.0f})", "gray"),
        (temiz, "4. Morfolojik Temizleme (Open + Close)", "gray"),
        (mesafe, "5. Distance Transform (Mesafe Haritası)", "magma"),
        (cv2.cvtColor(sonuc, cv2.COLOR_BGR2RGB), f"6. Watershed Sonucu ({len(tespitler)} Para)", None),
    ]

    for ax, (img, baslik, cmap) in zip(eksenler.flat, paneller):
        ax.imshow(img, cmap=cmap)
        ax.set_title(baslik, fontsize=11.5, fontweight="bold", color="#1E293B", pad=10)
        ax.axis("off")

    fig.savefig(adimlar_yolu, dpi=160, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)

    # Konsol özeti
    print("=" * 68)
    print("MADENİ PARA SAYMA VE WATERSHED SEGMENTASYONU — ANALİZ RAPORU")
    print("=" * 68)
    print(f"Giriş dosyası  : {goruntu_yolu}")
    print(f"Ölçek katsayısı: {olcek:.3f} (işlenen boyut: {bgr.shape[1]}x{bgr.shape[0]} px)")
    print(f"Otsu eşiği     : {otsu_esik:.1f}")
    print(f"Tespit sayısı  : {len(tespitler)} adet")
    print(f"Özet görsel    : {os.path.abspath(adimlar_yolu)}")
    print(f"Sonuç görseli  : {os.path.abspath(sonuc_yolu)}")
    print(f"CSV raporu     : {os.path.abspath(csv_yolu)}")
    print("-" * 68)
    if tespitler:
        print(f"{'No':<5}{'Merkez (x,y)':<15}{'Yarıçap':<11}{'Alan (px²)':<13}{'Çevre':<10}{'Dairesellik'}")
        print("-" * 68)
        for t in tespitler:
            merkez_str = f"({t['merkez_x']}, {t['merkez_y']})"
            print(
                f"#{t['no']:<4}{merkez_str:<15}{t['yaricap_px']:<11.1f}"
                f"{t['alan_px2']:<13}{t['cevre_px']:<10.1f}{t['dairesellik']:.3f}"
            )
    else:
        print("Uyarı: Görüntüde eşik kriterlerini sağlayan nesne bulunamadı.")
    print("=" * 68)

    return tespitler, {
        "adimlar": adimlar_yolu,
        "sonuc": sonuc_yolu,
        "csv": csv_yolu,
    }


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Morfolojik Analiz ve Watershed Segmentasyonu ile Madeni Para Sayma"
    )
    parser.add_argument(
        "goruntu",
        nargs="?",
        default=None,
        help="Analiz edilecek görüntü yolu. Boş bırakılırsa örnek görüntü otomatik üretilir.",
    )
    parser.add_argument(
        "--cikti",
        default="cikti",
        help="Çıktı dosyalarının kaydedileceği klasör (varsayılan: cikti).",
    )
    parser.add_argument(
        "--mesafe-orani",
        type=float,
        default=0.50,
        help="Distance Transform eşik oranı (0.1–0.9 arası, varsayılan: 0.50).",
    )
    args = parser.parse_args(argv)

    if not (0.1 <= args.mesafe_orani <= 0.9):
        print("Hata: --mesafe-orani değeri 0.1 ile 0.9 arasında olmalıdır.", file=sys.stderr)
        return 2

    try:
        giris_yolu = args.goruntu if args.goruntu else ornek_goruntu_olustur("ornek_paralar.png")
        analiz_et(giris_yolu, cikti_klasoru=args.cikti, mesafe_orani=args.mesafe_orani)
        return 0
    except Exception as exc:
        print(f"Hata: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

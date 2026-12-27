# -*- coding: utf-8 -*-
"""
PROJE C - Su altı optik haberleşme: link bütçesi (1. Gün)
=========================================================
Görev : Deniz tabanındaki ölçüm istasyonu, üstünde duran bir su altı robotuna
        (ROV) topladığı veriyi kablosuz, yeşil ışıkla aktarır.
Soru  : 10 Mbit/s hızla, hangi suda kaç metreden, ne kadar güvenlik payıyla?

Zincir: LED gücü -> hüzmenin yayılması -> suyun yuttuğu ışık -> alıcı merceği
        -> fotodiyot akımı -> gürültü -> Q -> bit hata oranı (BER) -> menzil

Bu model saçılmayı tam çözmez, iki sınırla kuşatır:
  KÖTÜMSER  üs = c = a + b : saçılan her foton kayıp sayılır
  İYİMSER   üs = a         : saçılan her foton yine alıcıya ulaşır sayılır
Gerçek ikisinin arasındadır. Nerede olduğunu monte_carlo_sacilma.py bulur.
Gereksinimler Monte Carlo sonucuyla değerlendirilir (monte_carlo_sacilma.py).

Çalıştırma: python su_alti_optik_link.py     Çıktılar: sonuclar_C/ klasörü
"""
import csv
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# ---------------------------------------------------------------------------
# 1. GİRDİLER   [K] = kaynaktan   [V] = varsayım   [T] = tasarım seçimi
# ---------------------------------------------------------------------------
q, k_B, T_K = 1.602e-19, 1.381e-23, 300.0      # elektron yükü, Boltzmann, sıcaklık
h_c = 1239.84                                  # foton enerjisi [eV] = 1239.84 / lambda[nm]
N_SU = 1.34                                    # deniz suyunun kırılma indisi

# [K] Petzold (1972) / Mobley (1994) ölçümleri, yeşil ışık. a: soğurma, b: saçılma [1/m]
SU = {
    "Berrak okyanus": dict(a=0.114, b=0.037),
    "Kıyı suyu":      dict(a=0.179, b=0.219),
    "Bulanık liman":  dict(a=0.366, b=1.824),
}

# [K] Morel & Maritorena (2001), Tablo 2: Kd = Kw + chi * Chl^e
KD_TABLO = np.array([  # lambda[nm], Kw[1/m], e, chi
    (440, .00885, .67175, .10963), (450, .01148, .67692, .10165), (460, .01188, .68134, .09393),
    (470, .01251, .68501, .08649), (480, .01444, .68794, .07932), (490, .01660, .68955, .07242),
    (500, .02188, .68880, .06579), (510, .03385, .68567, .05943), (520, .04214, .68015, .05341),
    (525, .04287, .67649, .05072), (530, .04454, .67224, .04829), (540, .04846, .66195, .04419),
    (550, .05746, .64927, .04111), (560, .06280, .64000, .03900), (570, .07034, .62300, .03600),
    (580, .09038, .61000, .03300), (590, .13584, .61800, .03250)])

# --- Verici ---
LAMBDA = 525.0          # [T] TK-C01: yeşil LED
P_ORT = 0.5             # [T] TK-C06: ortalama optik güç [W], 3. Gün kararı
SONME = 0.05            # [V] "0" bitinde kalan ışık / "1" bitindeki ışık
ETA_T = 0.96            # [V] verici merceği ve penceresinin kaplama kaybı
MONTAJ_T = 0.82         # [K] 4. Gün tolerans analizi: 1000 vericinin %95'i en az bu oranda ışık veriyor
HUZME_TABLO = [         # [K] 4. Gün: (sudaki açı [derece], şiddet [W/sr]), LED'in saçtığı 1 W için
    (0, 5.94), (1, 5.96), (1.5, 6.04), (2, 6.16), (2.5, 6.33), (3, 6.55), (3.5, 6.83), (4, 7.14),
    (4.5, 7.46), (5, 7.72), (5.5, 7.78), (6, 7.64), (6.5, 7.41), (7, 7.11), (7.5, 6.78), (8, 6.41),
    (8.5, 6.01), (9, 5.58), (9.5, 5.12), (10, 4.63), (10.5, 4.11), (11, 3.56), (11.5, 2.99), (12, 2.39),
    (12.5, 1.76), (13, 1.1), (13.5, 0.53), (14, 0.19), (14.5, 0.04), (15, 0.0)]
CIKAN_PAY = 0.827       # [K] 4. Gün: LED ışığının mercekten çıkan bölümü
LED_FWHM = 30.0         # [V] LED tayf genişliği [nm]
# --- Hizalama ---
HATA_DER = 10.0         # C-SYS-030: her iki uçta en büyük yönelme hatası [derece]
FOV_DER = 12.0          # [T] alıcının yarı görüş açısı: 10 derece + 2 derece pay
# --- Alıcı ---
ETA_R = 0.80            # [V] alıcı penceresi ve merceği
FILTRE_NM, FILTRE_T = 50.0, 0.90   # [T]/[V] optik filtre genişliği ve geçirgenliği
ETENDUE_VERIM = 0.692   # [K] 3. Gün Zemax tasarımı: 25,0 mm açıklık, %99,9 toplama
# --- Haberleşme ---
R_BIT = 10e6            # C-SYS-010 [bit/s], OOK-NRZ
VERIM_PROTOKOL = 0.75   # [V] hata düzeltme ve paket başlıklarından sonra kalan net hız
VERIM_LED = 0.23        # [K] 4 LED ortalama 1,7 W (verici_mercegi.py), sürücü %80 [V]: optik güç / elektrik gücü
BER_HEDEF = 1e-6        # C-SYS-011..013
MARJ_HEDEF = 6.0        # C-SYS-014 [dB optik]: 3 dB cam kirlenmesi + 3 dB yaşlanma/türbülans
# --- Güneş ---
E_GUNES = 1.5           # [V] yüzeyde, öğlen, 525 nm civarı [W/m2/nm]
R_DENIZ = 0.05          # [V] aşağıdan geri gelen ışık oranı (temkinli)
V_DOYMA = 2.0           # [V] yükselteç çıkışında izin verilen DC gerilim [V]

# Dedektör adayları. d: kenar [mm], C: kapasite [F], M: kazanç, F: aşırı gürültü çarpanı,
# Id: çıkıştaki karanlık akım [A]. [K] Hamamatsu S8664 veri sayfası (en kötü Id), F = M^0.2
DEDEKTOR = {
    "PIN 10x10 mm": dict(d=10.0, C=270e-12, M=1.0, F=1.0, Id=10e-9),    # [V] aynı boy, kazançsız
    "APD 5x5 mm":   dict(d=5.0, C=80e-12, M=50.0, F=50 ** 0.2, Id=50e-9),
    "APD 10x10 mm": dict(d=10.0, C=270e-12, M=50.0, F=50 ** 0.2, Id=100e-9),
}
SECILEN = "APD 10x10 mm"
QE = 0.70               # [K] 420 nm'de %70; 525 nm'de daha yüksek beklenir, temkinli alındı
C_EK = 10e-12           # [V] yükselteç girişi + kart kapasitesi
EN, GBW = 4.8e-9, 1.6e9 # [K] TI OPA657: gerilim gürültüsü [V/kök Hz], kazanç-bant çarpımı [Hz]

GEREKSINIM = {          # su tipi: (ID, istenen menzil [m])
    "Berrak okyanus": ("C-SYS-011", 15.0),     # v0.1'de 25 m idi; bkz. çıktı 4b ve Excel sürüm geçmişi
    "Kıyı suyu":      ("C-SYS-012", 10.0),
    "Bulanık liman":  ("C-SYS-013", 3.0),
}

# ---------------------------------------------------------------------------
# 2. KANAL: su + geometri
# ---------------------------------------------------------------------------
def kd(lam, chl):
    """Yayınık zayıflama katsayısı [1/m]; chl: klorofil [mg/m3]."""
    t = KD_TABLO.T
    Kw, e, chi = (np.interp(lam, t[0], t[i]) for i in (1, 2, 3))
    return Kw + chi * chl ** e


def b_parcacik(lam, chl):
    """Parçacık saçılması [1/m]: 0.30 Chl^0.62 (550/lambda)."""
    return 0.30 * chl ** 0.62 * 550.0 / lam


def lambert_m(yari_aci_der):
    """Hüzme sivriliği: gücün yarıya düştüğü açı -> Lambert derecesi m."""
    return -math.log(2) / math.log(math.cos(math.radians(yari_aci_der)))


def en_iyi_yari_aci(hata_der):
    """Hata açısındaki şiddeti, (m+1)cos^m(hata), en büyük yapan yarı açı."""
    m = -1.0 / math.log(math.cos(math.radians(hata_der))) - 1.0
    return math.degrees(math.acos(2 ** (-1.0 / m)))


HUZME_DER = round(en_iyi_yari_aci(HATA_DER), 1)   # TK-C02: merceğe verilen ilk hedef


def mercek_capi_mm(det, fov_der=FOV_DER):
    """Etendue sınırı: n*sin(FOV)*D <= d. Geniş görüş açısı küçük mercek demektir."""
    return ETENDUE_VERIM * DEDEKTOR[det]["d"] / (N_SU * math.sin(math.radians(fov_der)))


def alan_m2(det, fov_der=FOV_DER):
    return math.pi / 4 * (mercek_capi_mm(det, fov_der) * 1e-3) ** 2


def tayf_payi():
    """LED ışığının filtreden geçen bölümü (Gauss tayf) x filtre geçirgenliği."""
    sigma = LED_FWHM / 2.3548
    return FILTRE_T * math.erf(FILTRE_NM / 2 / (sigma * math.sqrt(2)))


def siddet(aci_der, huzme=None):
    """Suda o yöndeki şiddet [W/sr], LED'in saçtığı 1 W için. 4. Gün'den beri gerçek mercek;
    huzme verilirse 1. Gün'ün Lambert modeli kullanılır."""
    if huzme is None:
        return MONTAJ_T * float(np.interp(aci_der, *zip(*HUZME_TABLO)))
    m = lambert_m(huzme)
    return (m + 1) / (2 * math.pi) * math.cos(math.radians(aci_der)) ** m


def geo_kazanc(R, det=SECILEN, huzme=None, hata=HATA_DER):
    """Suyu hesaba katmadan, çıkan gücün merceğe düşen bölümü."""
    return siddet(hata, huzme) / R ** 2 * alan_m2(det) * math.cos(math.radians(hata))


def alinan_guc(R, su, sinir="kotumser", P=P_ORT, det=SECILEN, huzme=None, hata=HATA_DER):
    s = SU[su]
    K = s["a"] + s["b"] if sinir == "kotumser" else s["a"]
    return P * ETA_T * ETA_R * tayf_payi() * geo_kazanc(R, det, huzme, hata) * math.exp(-K * R)


# ---------------------------------------------------------------------------
# 3. ALICI: gürültü, BER, duyarlılık
# ---------------------------------------------------------------------------
def duyarlik_AW():
    return QE * LAMBDA / h_c


def yukseltec(det, Rb=R_BIT):
    """Bant genişliği, geri besleme direnci ve giriş gürültü akımı [A]."""
    B = 0.75 * Rb
    C = DEDEKTOR[det]["C"] + C_EK
    Rf = GBW / (2 * math.pi * C * B ** 2)          # bu bandı sağlayan en büyük direnç
    S = 4 * k_B * T_K / Rf + (EN / Rf) ** 2 + (2 * math.pi * EN * C * B) ** 2 / 3
    return B, Rf, math.sqrt(S * B)


def ber(P_ort, det=SECILEN, P_arka=0.0, Rb=R_BIT):
    """OOK için bit hata oranı. Akımlar APD kazancından ÖNCEKİ değerlerdir."""
    D = DEDEKTOR[det]
    B, _, i_amp = yukseltec(det, Rb)
    P1 = 2 * P_ort / (1 + SONME)
    I1, I0 = duyarlik_AW() * P1, duyarlik_AW() * P1 * SONME
    I_sabit = duyarlik_AW() * P_arka + D["Id"] / D["M"]
    def sigma(I):
        return math.sqrt(2 * q * D["F"] * (I + I_sabit) * B + (i_amp / D["M"]) ** 2)
    Q = (I1 - I0) / (sigma(I1) + sigma(I0))
    return 0.5 * math.erfc(Q / math.sqrt(2))


def duyarlilik_W(det=SECILEN, P_arka=0.0, Rb=R_BIT):
    """BER hedefini tutturan en küçük ortalama güç."""
    lo, hi = 1e-13, 1.0
    for _ in range(100):
        mid = math.sqrt(lo * hi)
        lo, hi = (mid, hi) if ber(mid, det, P_arka, Rb) > BER_HEDEF else (lo, mid)
    return hi


def marj_dB(R, su, sinir="kotumser", P_arka=0.0, det=SECILEN, Rb=R_BIT, **kw):
    return 10 * math.log10(alinan_guc(R, su, sinir, det=det, **kw) / duyarlilik_W(det, P_arka, Rb))


def menzil(su, sinir="kotumser", marj=0.0, **kw):
    """Marjın istenen değere indiği uzaklık (marj R ile hep azalır, ikiye bölme güvenli)."""
    lo, hi = 0.05, 500.0
    for _ in range(70):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if marj_dB(mid, su, sinir, **kw) >= marj else (lo, mid)
    return lo


# ---------------------------------------------------------------------------
# 4. GÜNEŞ IŞIĞI
# ---------------------------------------------------------------------------
def arka_plan_W(derinlik, su, bakis, det=SECILEN):
    """Mercekten giren güneş ışığı. Sönüm için a kullanılır (a <= Kd, yani temkinli)."""
    L = E_GUNES * math.exp(-SU[su]["a"] * derinlik) / math.pi
    if bakis == "asagi":
        L *= R_DENIZ
    omega = 2 * math.pi * (1 - math.cos(math.radians(FOV_DER)))
    return L * FILTRE_NM * FILTRE_T * ETA_R * alan_m2(det) * omega


def dc_gerilim(P, det=SECILEN):
    return duyarlik_AW() * P * DEDEKTOR[det]["M"] * yukseltec(det)[1]


def en_sig_derinlik(su, bakis):
    """Gündüz iki koşul: gereken menzilde marj >= 6 dB ve yükselteç doymuyor."""
    R = GEREKSINIM[su][1]
    for z in np.arange(0, 150.1, 0.5):
        Pb = arka_plan_W(z, su, bakis)
        if marj_dB(R, su, P_arka=Pb) >= MARJ_HEDEF and dc_gerilim(Pb) <= V_DOYMA:
            return z
    return float("nan")


# ---------------------------------------------------------------------------
# 5. GRAFİKLER
# ---------------------------------------------------------------------------
RENK = {"Berrak okyanus": "#0072B2", "Kıyı suyu": "#007A5E", "Bulanık liman": "#A6530A"}
CIZGI = {"Berrak okyanus": "-", "Kıyı suyu": "--", "Bulanık liman": "-."}
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.titlelocation": "left",
                     "axes.labelsize": 9, "legend.fontsize": 8, "legend.frameon": False,
                     "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 200})


def grafik_dalga_boyu():
    lam = np.arange(440, 591, 1.0)
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.1), layout="constrained")
    for chl, r, ls, ad in [(0.1, "#0072B2", "-", "Berrak (0,1 mg/m³)"), (1.0, "#007A5E", "--", "Kıyı (1 mg/m³)"), (3.0, "#A6530A", "-.", "Verimli kıyı (3 mg/m³)")]:
        ax[0].plot(lam, kd(lam, chl) + b_parcacik(lam, chl), ls, color=r, label=ad)
    ax[0].axvline(LAMBDA, color="#6B6B6B", lw=1, ls=":")
    ax[0].text(LAMBDA + 2, 0.55, "525 nm", color="#555555", fontsize=8)
    ax[0].set(xlabel="Dalga boyu (nm)", ylabel="Kötümser kayıp katsayısı (1/m)", ylim=(0, 1.45),
              title="Kıyı suyunda yeşil daha az kayıplı")
    ax[0].legend(loc="upper left")
    C = np.logspace(-1.3, 1, 80)
    eniyi = [lam[np.argmin(kd(lam, c) + b_parcacik(lam, c))] for c in C]
    ax[1].semilogx(C, eniyi, color="black")
    ax[1].set_xticks([0.1, 1, 10], ["0,1", "1", "10"])
    ax[1].set(xlabel="Klorofil (mg/m³)", ylabel="En az kayıplı dalga boyu (nm)", ylim=(435, 595),
              title="Su bulandıkça en iyi renk yeşile kayıyor")
    return fig


def grafik_marj():
    fig, ax = plt.subplots(figsize=(7.2, 3.9), layout="constrained")
    for su, r in RENK.items():
        R = np.linspace(1, 55, 400)
        kot = np.array([marj_dB(x, su) for x in R])
        iyi = np.array([marj_dB(x, su, "iyimser") for x in R])
        ax.fill_between(R, kot, iyi, color=r, alpha=0.15, lw=0)
        ax.plot(R, kot, CIZGI[su], color=r, lw=1.8, label=su)
        rid, Ri = GEREKSINIM[su]
        ax.plot(Ri, marj_dB(Ri, su), "o", color=r, ms=6)
    ax.axhline(MARJ_HEDEF, color="black", lw=1)
    ax.text(54.5, MARJ_HEDEF + 1, "istenen pay: 6 dB", ha="right", fontsize=8)
    ax.axhline(0, color="#6B6B6B", lw=1, ls=":")
    ax.text(54.5, -4, "bağlantı kopar: 0 dB", ha="right", fontsize=8, color="#555555")
    ax.set(xlabel="Menzil (m)", ylabel="Link marjı (dB, optik)", xlim=(0, 55), ylim=(-15, 50),
           title="Üç gereksinim noktası da (●) 6 dB çizgisinin üstünde")
    ax.legend(title="Çizgi: kötümser sınır\nTaralı alan: iyimser sınıra kadar", loc="upper right",
              alignment="left", title_fontsize=8)
    return fig


def grafik_hizalama():
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.1), layout="constrained")
    aci = np.linspace(2, 40, 200)
    for h, ls, r in [(5, ":", "#6B6B6B"), (10, "-", "black"), (15, "--", "#6B6B6B")]:
        g = [10 * math.log10((lambert_m(a) + 1) * math.cos(math.radians(h)) ** lambert_m(a)) for a in aci]
        ax[0].plot(aci, g, ls, color=r, label=f"±{h}°")
    ax[0].axvline(HUZME_DER, color="#007A5E", lw=1)
    ax[0].text(HUZME_DER + 0.8, 1, f"{HUZME_DER:.1f}°".replace(".", ","), color="#007A5E", fontsize=8)
    ax[0].set(xlabel="Hüzmenin yarı güç açısı (°)", ylabel="Hata açısındaki şiddet (dB)", ylim=(0, 25),
              title="Çok dar hüzme hatayı affetmiyor")
    ax[0].legend(title="Yönelme hatası", loc="upper right", title_fontsize=8, alignment="left")
    fov = np.linspace(3, 40, 200)
    ax[1].plot(fov, [mercek_capi_mm(SECILEN, f) for f in fov], color="black")
    ax[1].plot(FOV_DER, mercek_capi_mm(SECILEN), "o", color="#007A5E", ms=6)
    ax[1].annotate(f"12°, {mercek_capi_mm(SECILEN):.0f} mm", (FOV_DER, mercek_capi_mm(SECILEN)),
                   xytext=(8, 5), textcoords="offset points", fontsize=8)
    ax[1].set(xlabel="Alıcının yarı görüş açısı (°)", ylabel="En büyük mercek çapı (mm)", ylim=(0, 110),
              title="Geniş görüş açısı merceği küçültüyor")
    return fig


def grafik_gunes():
    fig, ax = plt.subplots(figsize=(7.2, 3.3), layout="constrained")
    su, z = "Kıyı suyu", np.linspace(0, 60, 200)
    R = GEREKSINIM[su][1]
    for bakis, ls, ad in [("asagi", "-", "Alıcı aşağı bakıyor (ROV'da)"), ("yukari", "--", "Alıcı yukarı bakıyor (istasyonda)")]:
        ax.plot(z, [marj_dB(R, su, P_arka=arka_plan_W(x, su, bakis)) for x in z], ls,
                color="#007A5E" if bakis == "asagi" else "#A6530A", lw=1.8, label=ad)
    ax.axhline(MARJ_HEDEF, color="black", lw=1)
    ax.text(59.5, MARJ_HEDEF - 1.6, "istenen pay: 6 dB", ha="right", fontsize=8)
    ax.set(xlabel="Derinlik (m)", ylabel="10 m'de link marjı (dB, optik)", xlim=(0, 60),
           title="Kıyı suyu, öğle güneşi: aşağı bakan alıcı çok daha az etkileniyor")
    ax.legend(loc="lower right", bbox_to_anchor=(1, 0.12))
    return fig


def duyarlilik_analizi():
    """Kıyı suyunda, 6 dB payla menzil: her girdiyi tek tek değiştir."""
    g = globals()
    su, taban = "Kıyı suyu", menzil("Kıyı suyu", marj=MARJ_HEDEF)
    satir = []
    def dene(ad, isim, dusuk, yuksek):
        eski, son = g[isim], []
        for v in (dusuk, yuksek):
            g[isim] = v
            son.append(menzil(su, marj=MARJ_HEDEF))
        g[isim] = eski
        satir.append((ad, *son))
    a, b = SU[su]["a"], SU[su]["b"]
    kay = []
    for f in (1.3, 0.7):
        SU[su] = dict(a=a * f, b=b * f)
        kay.append(menzil(su, marj=MARJ_HEDEF))
    SU[su] = dict(a=a, b=b)
    satir.append(("Su kaybı c (+%30 / −%30)", *kay))
    satir.append(("Veri hızı (20 / 5 Mbit/s)", *[menzil(su, marj=MARJ_HEDEF, Rb=r) for r in (20e6, 5e6)]))
    satir.append(("Optik güç (0,5 / 2 W)", *[menzil(su, marj=MARJ_HEDEF, P=p) for p in (0.5, 2.0)]))
    satir.append(("Yönelme hatası (12° / 5°)", *[menzil(su, marj=MARJ_HEDEF, hata=x) for x in (12.0, 5.0)]))
    dene("Mercek verimi (0,5 / 0,9)", "ETENDUE_VERIM", 0.5, 0.9)
    dene("Kuantum verimi (0,6 / 0,8)", "QE", 0.6, 0.8)
    satir.sort(key=lambda s: abs(s[2] - s[1]))
    return taban, satir


def grafik_duyarlilik(taban, satir):
    fig, ax = plt.subplots(figsize=(7.2, 3.1), layout="constrained")
    for i, (ad, kotu, iyi) in enumerate(satir):
        ax.plot([kotu, iyi], [i, i], color="#8A8A8A", lw=5, solid_capstyle="butt", zorder=1)
        ax.plot(kotu, i, "s", color="#A6530A", ms=6, label="kötü değer" if i == 0 else None)
        ax.plot(iyi, i, "o", color="#0072B2", ms=6, label="iyi değer" if i == 0 else None)
    ax.axvline(taban, color="black", lw=1)
    ax.axvline(GEREKSINIM["Kıyı suyu"][1], color="black", lw=1, ls=":")
    ax.set_yticks(range(len(satir)), [s[0] for s in satir])
    ax.set(xlabel="Kıyı suyunda 6 dB payla menzil (m)   [düz çizgi: tasarım, noktalı: gereksinim]",
           title="Menzili en çok suyun kendisi belirliyor", ylim=(-0.6, len(satir) - 0.4))
    ax.legend(loc="lower right")
    return fig


# ---------------------------------------------------------------------------
# 6. ANA BÖLÜM
# ---------------------------------------------------------------------------
def dB(x):
    return 10 * math.log10(x)


def link_butcesi(su):
    """Tek satır tek kazanç/kayıp: toplamları alınan gücü verir [dBm, dB]."""
    R, s = GEREKSINIM[su][1], SU[su]
    c = math.cos(math.radians(HATA_DER))
    satir = [("Ortalama optik güç (dBm)", dB(P_ORT * 1e3)),
             ("Verici kaplama ve montaj kaybı", dB(ETA_T * MONTAJ_T)),
             ("10°'deki şiddet ve mercek alanı", dB(siddet(HATA_DER) / MONTAJ_T / R ** 2 * alan_m2(SECILEN))),
             ("Alıcının eğikliği", dB(c)),
             ("Suda soğurma", dB(math.exp(-s["a"] * R))),
             ("Suda saçılma (kötümser)", dB(math.exp(-s["b"] * R))),
             ("Filtre ve LED tayfı", dB(tayf_payi())),
             ("Alıcı optiği", dB(ETA_R))]
    alinan = sum(x[1] for x in satir)
    duy = dB(duyarlilik_W() * 1e3)
    return satir + [("ALINAN GÜÇ (dBm)", alinan), ("Alıcı duyarlılığı (dBm)", duy), ("LİNK MARJI (dB)", alinan - duy)]


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    klasor = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sonuclar_C")
    os.makedirs(klasor, exist_ok=True)
    cizgi = "-" * 74

    print("1) DALGA BOYU: gereken menzilde toplam kayıp [dB], kötümser sınır")
    print(f"   {'':<22}{'450 nm':>9}{'490 nm':>9}{'525 nm':>9}{'550 nm':>9}")
    for ad, chl, R in [("Berrak, 15 m", 0.1, 15), ("Kıyı, 10 m", 1.0, 10), ("Verimli kıyı, 10 m", 3.0, 10)]:
        print(f"   {ad:<22}" + "".join(f"{4.343 * R * (kd(l, chl) + b_parcacik(l, chl)):>9.1f}" for l in (450, 490, 525, 550)))

    print(cizgi + "\n2) DEDEKTÖR SEÇİMİ (hepsi 12° görüş açısıyla)")
    for det in DEDEKTOR:
        B, Rf, i = yukseltec(det)
        print(f"   {det:<14} mercek {mercek_capi_mm(det):4.1f} mm | duyarlılık {dB(duyarlilik_W(det) * 1e3):6.1f} dBm | "
              f"Rf {Rf / 1e3:4.1f} kΩ | kıyıda marj {marj_dB(10, 'Kıyı suyu', det=det):5.1f} dB")

    B, Rf, i = yukseltec(SECILEN)
    print(cizgi + "\n3) SEÇİLEN TASARIM")
    print(f"   {LAMBDA:.0f} nm, {P_ORT:.1f} W, 10°'de şiddet {siddet(HATA_DER) * ETA_T:.2f} W/sr/W, {SECILEN}")
    print(f"   Bant {B / 1e6:.1f} MHz, yükselteç gürültüsü {i * 1e9:.0f} nA (APD öncesine indirgenmiş {i / 50 * 1e9:.2f} nA)")
    print(f"   Duyarlılık: {duyarlilik_W() * 1e9:.1f} nW = {dB(duyarlilik_W() * 1e3):.1f} dBm")

    print(cizgi + "\n4) MENZİL TABLOSU (karanlık su)")
    print(f"   {'ID':<11}{'Su':<16}{'İstenen':>8}{'Marj':>9}{'6 dB payla menzil':>20}{'Kopma: kötümser-iyimser':>26}")
    tablo = []
    for su, (rid, Ri) in GEREKSINIM.items():
        m0, r6, r0, ri = marj_dB(Ri, su), menzil(su, marj=MARJ_HEDEF), menzil(su), menzil(su, "iyimser")
        ok = "6 dB VAR" if m0 >= MARJ_HEDEF else "6 dB YOK, bkz. Monte Carlo"
        print(f"   {rid:<11}{su:<16}{Ri:>6.0f} m{m0:>7.1f}dB{r6:>17.1f} m{r0:>14.1f} - {ri:.1f} m   {ok}")
        tablo.append([rid, su, Ri, m0, r6, r0, ri, ok])
    with open(os.path.join(klasor, "C_menzil_tablosu.csv"), "w", newline="", encoding="utf-8-sig") as f:
        y = csv.writer(f, delimiter=";")
        y.writerow(["ID", "Su", "Istenen_m", "Marj_dB", "Menzil_6dB_m", "Kopma_kotumser_m", "Kopma_iyimser_m", "Sonuc"])
        y.writerows([[f"{x:.2f}".replace(".", ",") if isinstance(x, float) else x for x in r] for r in tablo])

    m25 = marj_dB(25.0, "Berrak okyanus")
    print(cizgi + "\n4b) İLK İSTEK: berrak suda 25 m")
    print(f"   Marj {m25:.1f} dB. 6 dB için optik gücün {P_ORT * 10 ** ((MARJ_HEDEF - m25) / 10):.1f} W olması gerekirdi.")

    print(cizgi + "\n4c) GÖREV: 1 GB verinin aktarımı")
    sure = 8e9 / (R_BIT * VERIM_PROTOKOL)
    print(f"   Süre {sure / 60:.1f} dakika, verici elektrik gücü {P_ORT / VERIM_LED:.1f} W, enerji {P_ORT / VERIM_LED * sure / 3600:.1f} Wh")

    print(cizgi + "\n5) LİNK BÜTÇESİ [dB]")
    b = {su: link_butcesi(su) for su in SU}
    print(f"   {'':<34}" + "".join(f"{su:>16}" for su in SU))
    for k in range(len(b["Kıyı suyu"])):
        print(f"   {b['Kıyı suyu'][k][0]:<34}" + "".join(f"{b[su][k][1]:>16.1f}" for su in SU))

    print(cizgi + "\n6) GÜNEŞ: gündüz çalışılabilen en sığ derinlik")
    for su in SU:
        a, y = (en_sig_derinlik(su, b) for b in ("asagi", "yukari"))
        if math.isnan(a):
            print(f"   {su:<16} bu modelde karanlıkta da 6 dB yok, bkz. Monte Carlo")
        else:
            print(f"   {su:<16} alıcı aşağı bakarsa {a:5.1f} m | yukarı bakarsa {y:5.1f} m")

    P1 = alinan_guc(1.0, "Berrak okyanus", "iyimser", hata=0)
    P2 = alinan_guc(10.0, "Kıyı suyu")
    print(cizgi + "\n7) DİNAMİK ARALIK")
    print(f"   1 m'de, tam hizalı: {P1 * 1e6:.0f} µW -> yükselteç çıkışı {dc_gerilim(P1):.0f} V olurdu (sınır {V_DOYMA:.0f} V)")
    print(f"   Gereken güç/kazanç kısma: en az {dB(dc_gerilim(P1) / V_DOYMA):.0f} dB; 10 m kıyıdaki sinyalden {dB(P1 / P2):.0f} dB güçlü")

    taban, satir = duyarlilik_analizi()
    print(cizgi + f"\n8) DUYARLILIK (kıyı, 6 dB payla taban menzil {taban:.1f} m)")
    for ad, kotu, iyi in reversed(satir):
        print(f"   {ad:<30} {kotu:5.1f} m ... {iyi:5.1f} m")

    for ad, fig in [("C01_Dalga_Boyu", grafik_dalga_boyu()), ("C02_Link_Marji", grafik_marj()),
                    ("C03_Hizalama", grafik_hizalama()), ("C04_Gunes", grafik_gunes()),
                    ("C05_Duyarlilik", grafik_duyarlilik(taban, satir))]:
        fig.savefig(os.path.join(klasor, ad + ".png"))
        plt.close(fig)
    print("=" * 74 + f"\nSonuçlar: {klasor}")


if __name__ == "__main__":
    main()

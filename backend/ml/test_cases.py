"""Hand-crafted edge cases used by training reports, the API, and QR samples."""

TEST_CASES = [
    {
        "code": "TC-01",
        "file": "TC01_aman_blog.png",
        "url": "https://www.bacaanringan.com/artikel/tentang-qr-code",
        "expected": 0,
        "purpose": "True Negative pada blog kecil yang tampak wajar",
    },
    {
        "code": "TC-02",
        "file": "TC02_aman_perpustakaan.png",
        "url": "https://www.perpustakaankota.org/pengumuman",
        "expected": 0,
        "purpose": "Kestabilan pada domain organisasi yang jarang dikenal",
    },
    {
        "code": "TC-03",
        "file": "TC03_phishing_ip_dana.png",
        "url": "http://198.51.100.7/dana-kaget/verifikasi-akun",
        "expected": 1,
        "purpose": "True Positive: IP mentah dan umpan e-wallet",
    },
    {
        "code": "TC-04",
        "file": "TC04_phishing_typosquat.png",
        "url": "http://login-mobile-update.xyz/auth?id=99",
        "expected": 1,
        "purpose": "Domain tiruan dengan banyak tanda hubung dan query",
    },
    {
        "code": "TC-05",
        "file": "TC05_jebakan_FP_shortlink.png",
        "url": "https://shorturl.at/kelas-belajar",
        "expected": 0,
        "purpose": "Potensi False Positive akibat URL shortener",
    },
    {
        "code": "TC-06",
        "file": "TC06_jebakan_FN_cloud.png",
        "url": "https://sso-akademik-cloud.com/login",
        "expected": 1,
        "purpose": "Potensi False Negative: subdomain cloud bersih",
    },
    {
        "code": "TC-07",
        "file": "TC07_malware_download.png",
        "url": "http://update-driver-free.xyz/setup.exe",
        "expected": 1,
        "purpose": "Uji cakupan kelas malware: umpan unduhan dan eksekusi",
    },
    {
        "code": "TC-08",
        "file": "TC08_aman_download.png",
        "url": "https://docs.halamanweb.com/download/panduan",
        "expected": 0,
        "purpose": "Uji False Positive: kata 'download' pada domain kecil",
    },
]

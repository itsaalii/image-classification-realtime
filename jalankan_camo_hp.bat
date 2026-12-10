@echo off
title Klasifikasi Camo Studio (Kamera HP) - Weighted Soft Voting + Notifikasi Audio
color 0A
echo ==============================================================================
echo    KLASIFIKASI CITRA PENATAAN SEPATU DENGAN KAMERA HP (CAMO STUDIO)
echo    METODE: REGULARIZED WEIGHTED SOFT VOTING (SVM:2, ET:2, GB:1.5, LR:1)
echo    FITUR : 43 FITUR DOMAIN-INVARIANT (AKURASI GROUP-CV 89.31%%)
echo    FITUR BARU: NOTIFIKASI AUDIO ALARM OTOMATIS SAAT SEPATU TIDAK RAPI
echo ==============================================================================
echo.
echo Pastikan aplikasi Camo Studio di laptop ^& HP Anda sudah aktif dan terhubung.
echo.
echo Kontrol Pintas Keyboard pada Jendela Kamera:
echo   - [+/-]   : Tambah / Kurangi durasi pemicu alarm (Default: 5 detik)
echo   - [M]     : Mute / Unmute notifikasi suara alarm
echo   - [T]     : Tes bunyikan audio notifikasi sekarang
echo   - [SPACE] : Kunci frame (Snapshot) ^& simpan foto
echo   - [TAB]   : Beralih antara Camo Studio dan Webcam
echo   - [Q/ESC] : Keluar dari aplikasi
echo.
echo Menjalankan aplikasi kamera Camo Studio...
py -3.14 camo_kamera_hp.py %* || py -3.13 camo_kamera_hp.py %* || python camo_kamera_hp.py %*
pause

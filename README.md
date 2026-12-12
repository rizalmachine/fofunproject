# Chakra Lab

Demo web camera yang mengenali kedua tangan, lalu menggambar efek Rasengan saat telapak didekatkan dan ditahan.

## Jalankan

Butuh Node.js 22.12 atau lebih baru dan koneksi internet saat pertama kali dipakai.

```bash
npm install
npm run dev
```

Buka alamat localhost yang ditampilkan Vite, biasanya `http://localhost:5173`, lalu tekan **Nyalakan kamera** dan izinkan akses kamera. Kalau izinnya pernah ditolak, ubah izin kamera dari ikon di address bar browser.

Tekan **Demo efek** untuk melihat orb tanpa kamera. Untuk memicu dengan gesture, tampilkan dua tangan ke kamera, dekatkan telapak seperti menyangga bola, lalu tahan sekitar satu detik.

## Cara kerja

- MediaPipe Hand Landmarker mendeteksi 21 titik pada tiap tangan di browser.
- Gesture dikenali secara lokal saat kedua telapak berada berdekatan dan stabil selama sekitar 0.9 detik.
- Bola chakra, pusaran, dan partikel digambar lewat Canvas 2D dan mengikuti titik tengah kedua telapak.
- Aplikasi mencoba akselerasi GPU terlebih dahulu, lalu berpindah ke CPU bila GPU browser tidak tersedia.

Kamera dan inferensi video berjalan di perangkat. Model dan WebAssembly diunduh saat aplikasi pertama kali dijalankan. Dokumentasi MediaPipe menyatakan input media diproses di perangkat dan tidak dikirim ke server, tetapi SDK mengirim metrik penggunaan dan performa. [Dokumentasi setup web MediaPipe](https://ai.google.dev/edge/mediapipe/solutions/setup_web).

## Catatan gesture

Versi ini memakai aturan jarak telapak, bukan model yang sudah dilatih khusus untuk segel tangan Naruto. Pencahayaan cukup dan kedua tangan terlihat penuh akan membantu deteksi. Tidak ada audio atau video yang disimpan.

# Chakra Lab

Demo kamera web yang mengenali sign jari silang, lalu menggambar Rasengan saat satu tangan menadah dan tangan lain menggosok udara di atasnya.

## Jalankan

Butuh Node.js 22.12 atau lebih baru dan koneksi internet saat pertama kali dipakai.

```bash
npm install
npm run dev
```

Buka alamat localhost yang ditampilkan Vite, biasanya `http://localhost:5173`, lalu tekan **Nyalakan kamera** dan izinkan akses kamera. Kalau izinnya pernah ditolak, ubah izin kamera dari ikon di address bar browser.

Tekan **Demo efek** untuk melihat tampilan orb. Untuk memicunya lewat gesture:

1. Tampilkan kedua tangan dan silangkan telunjuk seperti sign pada gambar. Tahan sampai aplikasi menerima sign.
2. Posisikan satu tangan menadah di bawah. Gerakkan tangan satunya melingkar atau menggosok udara di atas telapak, dengan jarak kira-kira setengah lebar wajah.
3. Lanjutkan gerakan sampai chakra penuh. Rasengan akan melayang sekitar 10 cm di atas telapak, membesar hingga hampir selebar wajah, dan dikelilingi pusaran angin.

## Cara kerja

- MediaPipe Hand Landmarker mendeteksi 21 titik pada tiap tangan di browser.
- Sign silang dikenali dari orientasi telunjuk kedua tangan yang saling bersilang, lalu harus ditahan sekitar 0.65 detik.
- Tahap berikutnya mengukur putaran dan perpindahan tangan atas di atas telapak bawah. Jarak tangan menjadi ruang bola kira-kira setengah lebar wajah.
- MediaPipe Face Detector mengukur lebar wajah agar ukuran awal dan ukuran akhir Rasengan tetap proporsional. Setelah gerakan cukup, orb terkunci pada posisi di atas telapak bawah, melayang dengan jarak visual sekitar 10 cm, membesar hingga hampir selebar wajah, dan dikelilingi pusaran angin Canvas 2D.
- Serat energi, inti putih-biru, spill cahaya di telapak, dan pusaran angin digambar langsung di Canvas. Suara angin chakra dibuat lokal dengan Web Audio; saat Rasengan pertama kali stabil, browser menyuarakan “Rasengan!” satu kali memakai suara sintetis yang tersedia.
- Aplikasi mencoba akselerasi GPU terlebih dahulu, lalu berpindah ke CPU bila GPU browser tidak tersedia.

Kamera dan inferensi video berjalan di perangkat. Model dan WebAssembly diunduh saat aplikasi pertama kali dijalankan. Dokumentasi MediaPipe menyatakan input media diproses di perangkat dan tidak dikirim ke server, tetapi SDK mengirim metrik penggunaan dan performa. [Dokumentasi setup web MediaPipe](https://ai.google.dev/edge/mediapipe/solutions/setup_web).

## Catatan gesture

Versi ini memakai landmark dan aturan gesture, bukan model yang dilatih khusus untuk segel tangan Naruto. Sign memerlukan dua telunjuk yang tampak bersilang; setelah itu satu telapak harus berada di bawah dan tangan lainnya bergerak di atasnya. Jika wajah tidak terdeteksi, aplikasi memperkirakan ukurannya dari telapak tangan. Pencahayaan cukup dan kedua tangan terlihat penuh akan membantu deteksi. Tidak ada audio atau video yang disimpan.

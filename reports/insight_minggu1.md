# Insight Analisis SQL (Minggu 1)

Sumber: hasil query di reports/hasil_sql.txt, data UCI Default of Credit Card Clients.

1. Default rate keseluruhan 22,12% dari 30.000 nasabah. Sebanyak 27,93% nasabah
   masuk watchlist (pernah telat 2 bulan atau lebih dalam 6 bulan terakhir).
2. Limit kredit lebih tinggi berasosiasi dengan risiko lebih rendah: default rate
   turun dari 36,07% (limit di bawah 50 rb) menjadi 11,95% (limit 400 rb ke atas).
3. Keterlambatan bulan terakhir adalah sinyal terkuat: telat 1 bulan 33,95%,
   telat 2 bulan 69,14%, sedangkan yang tepat waktu atau revolving sekitar 13-17%.
4. Usia berpola huruf U: tertinggi di bawah 25 tahun (27,19%) dan 55 tahun ke atas
   (26,69%), terendah di usia 25-34 tahun (20,30%).
5. Pendidikan universitas menyumbang 50,18% dari total gagal bayar, tetapi itu
   karena kelompoknya terbesar, bukan karena paling berisiko.

Catatan: pay_1 antara 4 dan 8 hanya berisi 9-76 nasabah, sehingga persentasenya
tidak stabil dan tidak dijadikan kesimpulan.
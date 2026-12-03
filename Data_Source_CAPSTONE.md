# Sumber Data

## Identitas Dataset
- **Nama dataset:** Online Furniture Orders : Delivery & Assembly 2025
- **Penulis di Kaggle:** Pratyush Puri (pratyushpuri)
- **Tautan:** https://www.kaggle.com/datasets/pratyushpuri/online-furniture-orders-delivery-and-assembly-2025
- **Berkas yang dipakai:** online_furniture_retailer.csv (204,47 kB, format CSV)
- **Lisensi:** MIT
- **Versi dan pembaruan:** Version 1, frekuensi pembaruan "Never" (tidak diperbarui lagi)
- **Tanggal akses halaman:** 15 November 2026
- **Jumlah baris dan kolom (menurut Kaggle):** 1.938 baris dan 14 kolom
- **Jumlah baris dan kolom (hasil df.shape):** [isi setelah menjalankan kode]

## Cara Pembuatan Data
Menurut deskripsi di halaman Kaggle, dataset ini adalah **dataset sintetis** untuk analisis ritel furnitur online. Data tidak berasal dari transaksi operasional nyata, termasuk bukan dari Aneka Furniture.

## Isi Dataset
Dataset mencakup harga produk, jendela pengiriman (1 sampai 14 hari), biaya kirim, layanan perakitan, status pengiriman, metode pembayaran, dan rating pelanggan. Dataset berisi 4 berkas pada Version 1, dan yang dipakai hanya online_furniture_retailer.csv.

## Kamus Kolom Menurut Kaggle
| Kolom | Tipe | Keterangan |
|---|---|---|
| order_id | Numerik | Pengenal unik pesanan |
| customer_id | Numerik | Pengenal unik pelanggan |
| product_category | Kategorikal | Kategori umum (Living Room, Bedroom, Dining Room, Office, Kitchen, Outdoor) |
| product_subcategory | Kategorikal | Jenis barang (mis. Sofa, Bed Frame, Desk, Patio Set) |
| brand | Kategorikal | Merek furnitur (mis. IKEA, West Elm, Pottery Barn), dapat berisi nilai kosong |
| product_price | Numerik | Harga dasar produk dalam USD |
| shipping_cost | Numerik | Biaya kirim, gratis atau lebih murah untuk harga tinggi, dapat berisi nilai kosong |
| assembly_service_requested | Kategorikal | Penanda True/False apakah perakitan diminta |
| assembly_cost | Numerik | Biaya perakitan, nol jika tidak diminta, dapat berisi nilai kosong |
| total_amount | Numerik | Nilai total pesanan = product_price + shipping_cost + assembly_cost |
| delivery_window_days | Numerik | Jendela pengiriman yang dijanjikan (1 sampai 14 hari) |
| delivery_status | Kategorikal | Pending, In Transit, Delivered, Failed Delivery, Rescheduled, Cancelled |
| payment_method | Kategorikal | Credit/Debit Card, PayPal, Apple/Google Pay, Bank Transfer, COD |
| customer_rating | Numerik | Rating setelah pengiriman (1,0 sampai 5,0) dengan nilai kosong alami |

## Catatan Kualitas Data dari Penulis
- Nilai kosong sengaja dibuat pada kolom brand, shipping_cost, assembly_cost, dan customer_rating.
- Terdapat keterkaitan logis antara assembly_service_requested dan assembly_cost.

## Keterbatasan untuk Konteks Capstone
- Data sintetis dan tidak dapat disajikan sebagai data operasional Aneka Furniture.
- Berfokus pada ritel online furnitur merek jadi, bukan pesanan custom.
- Tidak ada kolom spesifikasi pesanan custom (ukuran, bahan), uang muka, target tanggal kirim, maupun retur.
- Nilai uang dalam USD dan merek berasal dari ritel luar negeri, sehingga tidak mewakili pasar Indonesia.
- Dataset tidak diperbarui lagi, sehingga hanya dipakai untuk mendemonstrasikan metode analisis dan pemodelan.

## Hal yang Diperiksa pada Tahap Assessing
Nilai kosong, duplikasi order_id, kesesuaian total_amount dengan komponen biaya, kesesuaian assembly_service_requested dengan assembly_cost, kewajaran rating terhadap status pengiriman, dan konsistensi penulisan kategori.
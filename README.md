# Autoencoder Fashion-MNIST dengan PyTorch

## Nama dan NIM

* Nama : Dinda Aliya Nabilah
* NIM : 452024618082

## Versi Python dan Library yang Digunakan

### Python

* Python 3.12

### Library

* torch
* torchvision
* pandas
* numpy
* matplotlib

## Cara Menjalankan Training di Kaggle

1. Buka notebook pada Kaggle.
2. Pastikan dataset Fashion-MNIST telah ditambahkan ke notebook.
3. Jalankan seluruh sel secara berurutan mulai dari proses import library, preprocessing data, pembuatan model, hingga training.
4. Setelah proses training selesai, model akan disimpan dalam format `.pth`.

## Cara Menjalankan Rekonstruksi dari Terminal

Setelah model berhasil dilatih dan disimpan, proses rekonstruksi dapat dilakukan melalui terminal Kaggle menggunakan file `reconstruct.py`.

Perintah umum:

```bash
python reconstruct.py --model <nama_model> --index <nomor_index>
```

## Contoh Perintah Terminal

Melakukan rekonstruksi gambar menggunakan model dengan latent dimension 32:

```bash
python reconstruct.py --model autoencoder_latent_32.pth --index 10
```

Menghasilkan gambar baru menggunakan decoder:

```bash
python generate_from_decoder.py --model autoencoder_latent_32.pth
```

## Daftar File Output yang Dihasilkan

* `autoencoder_latent_2.pth` : model autoencoder dengan latent dimension 2.
* `autoencoder_latent_8.pth` : model autoencoder dengan latent dimension 8.
* `autoencoder_latent_32.pth` : model autoencoder dengan latent dimension 32.
* `original.png` : gambar asli dari dataset Fashion-MNIST.
* `reconstructed.png` : gambar hasil rekonstruksi oleh autoencoder.
* `generated_image.png` : gambar yang dihasilkan dari decoder menggunakan latent vector acak.
* `reconstruct.py` : program untuk melakukan rekonstruksi gambar.
* `generate_from_decoder.py` : program untuk menghasilkan gambar menggunakan decoder.

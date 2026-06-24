
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import pandas as pd
import argparse

# Argument terminal
parser = argparse.ArgumentParser()
parser.add_argument('--model', type=str, required=True)
parser.add_argument('--index', type=int, default=0)

args = parser.parse_args()

# Tentukan latent dimension dari nama model
# Tentukan latent dimension dari nama file
if "latent_32" in args.model:
    latent_dim = 32
elif "latent_8" in args.model:
    latent_dim = 8
elif "latent_2" in args.model:
    latent_dim = 2
else:
    raise ValueError("Nama model tidak dikenali")

# Arsitektur Autoencoder
class Autoencoder(nn.Module):
    def __init__(self, latent_dim):
        super(Autoencoder, self).__init__()

        self.encoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28*28, 128),
            nn.ReLU(),
            nn.Linear(128, latent_dim)
        )

        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 28*28),
            nn.Sigmoid()
        )

    def forward(self, x):
        z = self.encoder(x)
        x = self.decoder(z)
        return x.view(-1,1,28,28)

# Load model
model = Autoencoder(latent_dim)
model.load_state_dict(torch.load(args.model))
model.eval()

# Load dataset
test_df = pd.read_csv('/kaggle/input/datasets/organizations/zalando-research/fashionmnist/fashion-mnist_test.csv')

x_test = test_df.iloc[:,1:].values / 255.0
x_test = torch.tensor(x_test, dtype=torch.float32)
x_test = x_test.view(-1,1,28,28)

# Ambil gambar
image = x_test[args.index].unsqueeze(0)

with torch.no_grad():
    reconstructed = model(image)

# Simpan gambar
plt.imsave('original.png', image.squeeze(), cmap='gray')
plt.imsave('reconstructed.png',
           reconstructed.squeeze(),
           cmap='gray')

print("Gambar berhasil disimpan!")

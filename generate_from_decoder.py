
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import argparse

parser = argparse.ArgumentParser()
parser.add_argument('--model', type=str, required=True)

args = parser.parse_args()

# Menentukan latent dimension
if "latent_32" in args.model:
    latent_dim = 32
elif "latent_8" in args.model:
    latent_dim = 8
elif "latent_2" in args.model:
    latent_dim = 2
else:
    raise ValueError("Nama model tidak dikenali")

class Autoencoder(nn.Module):
    def __init__(self, latent_dim):
        super().__init__()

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
        return self.decoder(z).view(-1,1,28,28)

model = Autoencoder(latent_dim)
model.load_state_dict(torch.load(args.model))
model.eval()

# Membuat latent vector acak
z = torch.randn(1, latent_dim)

with torch.no_grad():
    generated = model.decoder(z)
    generated = generated.view(28,28)

plt.imshow(generated, cmap='gray')
plt.axis('off')
plt.savefig('generated_image.png')
print("Gambar berhasil dibuat!")

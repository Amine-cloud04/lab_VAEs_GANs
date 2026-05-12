#!/usr/bin/env python3
"""Complete implementation for the AE, VAE, and GAN lab on MNIST."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from torchvision.utils import make_grid, save_image


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"
FIG_DIR = OUTPUT_DIR / "figures"
CKPT_DIR = OUTPUT_DIR / "checkpoints"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LATENT_DIM_GAN = 100


def seed_everything(seed: int = 42) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ensure_dirs() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)


def make_loaders(batch_size: int = 128, subset_size: int | None = None) -> tuple[DataLoader, DataLoader, DataLoader]:
    transform = transforms.Compose([transforms.ToTensor()])
    transform_gan = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
    ])

    train_dataset = datasets.MNIST(DATA_DIR, train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST(DATA_DIR, train=False, download=True, transform=transform)
    train_dataset_gan = datasets.MNIST(DATA_DIR, train=True, download=True, transform=transform_gan)

    if subset_size is not None:
        train_dataset = Subset(train_dataset, range(min(subset_size, len(train_dataset))))
        train_dataset_gan = Subset(train_dataset_gan, range(min(subset_size, len(train_dataset_gan))))
        test_dataset = Subset(test_dataset, range(min(max(1000, subset_size // 5), len(test_dataset))))

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=2)
    train_loader_gan = DataLoader(train_dataset_gan, batch_size=batch_size, shuffle=True, num_workers=2)
    return train_loader, test_loader, train_loader_gan


class Encoder(nn.Module):
    def __init__(self, latent_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(784, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, latent_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(x.size(0), -1)
        return self.net(x)


class Decoder(nn.Module):
    def __init__(self, latent_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 512),
            nn.ReLU(),
            nn.Linear(512, 784),
            nn.Sigmoid(),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z).view(-1, 1, 28, 28)


class Autoencoder(nn.Module):
    def __init__(self, latent_dim: int = 16):
        super().__init__()
        self.encoder = Encoder(latent_dim)
        self.decoder = Decoder(latent_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


class ConvAutoencoder(nn.Module):
    def __init__(self, latent_dim: int = 16):
        super().__init__()
        self.encoder_conv = nn.Sequential(
            nn.Conv2d(1, 32, 4, 2, 1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 4, 2, 1),
            nn.ReLU(),
            nn.Flatten(),
        )
        self.fc_z = nn.Linear(64 * 7 * 7, latent_dim)
        self.fc_decode = nn.Linear(latent_dim, 64 * 7 * 7)
        self.decoder_conv = nn.Sequential(
            nn.ConvTranspose2d(64, 32, 4, 2, 1),
            nn.ReLU(),
            nn.ConvTranspose2d(32, 1, 4, 2, 1),
            nn.Sigmoid(),
        )

    def encoder(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc_z(self.encoder_conv(x))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encoder(x)
        h = self.fc_decode(z).view(-1, 64, 7, 7)
        return self.decoder_conv(h)


def train_ae(model: nn.Module, loader: DataLoader, optimizer: optim.Optimizer, epochs: int = 20) -> list[float]:
    model.train()
    losses = []
    for epoch in range(1, epochs + 1):
        epoch_loss = 0.0
        for x, _ in loader:
            x = x.to(DEVICE)
            optimizer.zero_grad()
            x_hat = model(x)
            loss = F.mse_loss(x_hat, x)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * x.size(0)
        avg = epoch_loss / len(loader.dataset)
        losses.append(avg)
        print(f"AE epoch {epoch:3d} | loss {avg:.5f}")
    return losses


def show_reconstructions(model: nn.Module, loader: DataLoader, name: str, n: int = 10) -> None:
    model.eval()
    x, _ = next(iter(loader))
    x = x[:n].to(DEVICE)
    with torch.no_grad():
        out = model(x)
        x_hat = out[0] if isinstance(out, tuple) else out
    comparison = torch.cat([x.cpu(), x_hat.cpu()])
    grid = make_grid(comparison, nrow=n)
    save_image(grid, FIG_DIR / f"{name}.png")


def plot_latent_space_2d(model: nn.Module, loader: DataLoader, name: str) -> None:
    model.eval()
    zs, labels = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(DEVICE)
            if isinstance(model, VAE):
                z, _ = model.encoder(x)
            else:
                z = model.encoder(x)
            zs.append(z.cpu().numpy())
            labels.append(y.numpy())
    z_arr = np.concatenate(zs)
    y_arr = np.concatenate(labels)
    plt.figure(figsize=(8, 6))
    sc = plt.scatter(z_arr[:, 0], z_arr[:, 1], c=y_arr, cmap="tab10", alpha=0.5, s=5)
    plt.colorbar(sc)
    plt.title(name.replace("_", " "))
    plt.xlabel("$z_1$")
    plt.ylabel("$z_2$")
    plt.tight_layout()
    plt.savefig(FIG_DIR / f"{name}.png", dpi=160)
    plt.close()


class VAEEncoder(nn.Module):
    def __init__(self, latent_dim: int):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(784, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
        )
        self.fc_mu = nn.Linear(256, latent_dim)
        self.fc_logvar = nn.Linear(256, latent_dim)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = x.view(x.size(0), -1)
        h = self.shared(x)
        return self.fc_mu(h), self.fc_logvar(h)


class VAEDecoder(nn.Module):
    def __init__(self, latent_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 512),
            nn.ReLU(),
            nn.Linear(512, 784),
            nn.Sigmoid(),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z).view(-1, 1, 28, 28)


class VAE(nn.Module):
    def __init__(self, latent_dim: int = 16):
        super().__init__()
        self.encoder = VAEEncoder(latent_dim)
        self.decoder = VAEDecoder(latent_dim)
        self.latent_dim = latent_dim

    def reparameterize(self, mu: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
        if self.training:
            std = torch.exp(0.5 * log_var)
            eps = torch.randn_like(std)
            return mu + std * eps
        return mu

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, log_var = self.encoder(x)
        z = self.reparameterize(mu, log_var)
        return self.decoder(z), mu, log_var


def vae_loss(
    x: torch.Tensor,
    x_hat: torch.Tensor,
    mu: torch.Tensor,
    log_var: torch.Tensor,
    beta: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    recon = F.binary_cross_entropy(x_hat, x, reduction="sum") / x.size(0)
    kl = -0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp()) / x.size(0)
    return recon + beta * kl, recon, kl


def train_vae(
    model: VAE,
    loader: DataLoader,
    optimizer: optim.Optimizer,
    epochs: int = 20,
    beta: float = 1.0,
) -> dict[str, list[float]]:
    model.train()
    history = {"total": [], "recon": [], "kl": []}
    for epoch in range(1, epochs + 1):
        tot = rec = kl_total = 0.0
        for x, _ in loader:
            x = x.to(DEVICE)
            optimizer.zero_grad()
            x_hat, mu, log_var = model(x)
            loss, recon, kl = vae_loss(x, x_hat, mu, log_var, beta=beta)
            loss.backward()
            optimizer.step()
            tot += loss.item() * x.size(0)
            rec += recon.item() * x.size(0)
            kl_total += kl.item() * x.size(0)
        n = len(loader.dataset)
        history["total"].append(tot / n)
        history["recon"].append(rec / n)
        history["kl"].append(kl_total / n)
        print(f"VAE beta={beta:g} epoch {epoch:3d} | total {tot / n:.3f} | recon {rec / n:.3f} | KL {kl_total / n:.3f}")
    return history


def generate_samples_vae(model: VAE, name: str, n: int = 64) -> None:
    model.eval()
    with torch.no_grad():
        z = torch.randn(n, model.latent_dim, device=DEVICE)
        samples = model.decoder(z).cpu()
    save_image(make_grid(samples, nrow=8), FIG_DIR / f"{name}.png")


def interpolate_vae(model: VAE, loader: DataLoader, name: str, n_steps: int = 10) -> None:
    model.eval()
    x, _ = next(iter(loader))
    x1, x2 = x[0:1].to(DEVICE), x[1:2].to(DEVICE)
    with torch.no_grad():
        mu1, _ = model.encoder(x1)
        mu2, _ = model.encoder(x2)
        alphas = torch.linspace(0, 1, n_steps, device=DEVICE)
        zs = torch.cat([(1 - a) * mu1 + a * mu2 for a in alphas], dim=0)
        imgs = model.decoder(zs).cpu()
    save_image(make_grid(imgs, nrow=n_steps), FIG_DIR / f"{name}.png")


class ConvVAE(nn.Module):
    def __init__(self, latent_dim: int = 16):
        super().__init__()
        self.latent_dim = latent_dim
        self.encoder_conv = nn.Sequential(
            nn.Conv2d(1, 32, 4, 2, 1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 4, 2, 1),
            nn.ReLU(),
            nn.Flatten(),
        )
        self.fc_mu = nn.Linear(64 * 7 * 7, latent_dim)
        self.fc_logvar = nn.Linear(64 * 7 * 7, latent_dim)
        self.fc_decode = nn.Linear(latent_dim, 64 * 7 * 7)
        self.decoder_conv = nn.Sequential(
            nn.ConvTranspose2d(64, 32, 4, 2, 1),
            nn.ReLU(),
            nn.ConvTranspose2d(32, 1, 4, 2, 1),
            nn.Sigmoid(),
        )

    def encoder(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder_conv(x)
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
        if self.training:
            return mu + torch.exp(0.5 * log_var) * torch.randn_like(mu)
        return mu

    def decoder(self, z: torch.Tensor) -> torch.Tensor:
        h = self.fc_decode(z).view(-1, 64, 7, 7)
        return self.decoder_conv(h)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, log_var = self.encoder(x)
        z = self.reparameterize(mu, log_var)
        return self.decoder(z), mu, log_var


class Generator(nn.Module):
    def __init__(self, latent_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 512),
            nn.LeakyReLU(0.2),
            nn.Linear(512, 1024),
            nn.LeakyReLU(0.2),
            nn.Linear(1024, 784),
            nn.Tanh(),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z).view(-1, 1, 28, 28)


class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(784, 512),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(256, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.view(x.size(0), -1))


def show_gan_samples(generator: nn.Module, name: str, n: int = 64) -> None:
    generator.eval()
    with torch.no_grad():
        z = torch.randn(n, LATENT_DIM_GAN, device=DEVICE)
        imgs = (generator(z).cpu() + 1) / 2
    save_image(make_grid(imgs, nrow=8), FIG_DIR / f"{name}.png")
    generator.train()


def train_gan(
    generator: Generator,
    discriminator: Discriminator,
    loader: DataLoader,
    opt_g: optim.Optimizer,
    opt_d: optim.Optimizer,
    epochs: int = 50,
    sample_prefix: str = "gan",
) -> tuple[list[float], list[float]]:
    criterion = nn.BCELoss()
    generator.train()
    discriminator.train()
    g_losses, d_losses = [], []
    for epoch in range(1, epochs + 1):
        g_epoch = d_epoch = 0.0
        for real_imgs, _ in loader:
            real_imgs = real_imgs.to(DEVICE)
            bs = real_imgs.size(0)
            real_labels = torch.ones(bs, 1, device=DEVICE)
            fake_labels = torch.zeros(bs, 1, device=DEVICE)

            opt_d.zero_grad()
            d_loss_real = criterion(discriminator(real_imgs), real_labels)
            z = torch.randn(bs, LATENT_DIM_GAN, device=DEVICE)
            fake_imgs = generator(z).detach()
            d_loss_fake = criterion(discriminator(fake_imgs), fake_labels)
            d_loss = 0.5 * (d_loss_real + d_loss_fake)
            d_loss.backward()
            opt_d.step()
            d_epoch += d_loss.item()

            opt_g.zero_grad()
            z = torch.randn(bs, LATENT_DIM_GAN, device=DEVICE)
            g_loss = criterion(discriminator(generator(z)), real_labels)
            g_loss.backward()
            opt_g.step()
            g_epoch += g_loss.item()

        g_losses.append(g_epoch / len(loader))
        d_losses.append(d_epoch / len(loader))
        print(f"GAN epoch {epoch:3d} | D {d_losses[-1]:.4f} | G {g_losses[-1]:.4f}")
        if epoch == epochs or epoch % 10 == 0:
            show_gan_samples(generator, f"{sample_prefix}_samples_epoch_{epoch:03d}")
    return g_losses, d_losses


class Critic(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(784, 512),
            nn.LeakyReLU(0.2),
            nn.Linear(512, 256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.view(x.size(0), -1))


def train_wgan(
    generator: Generator,
    critic: Critic,
    loader: DataLoader,
    opt_g: optim.Optimizer,
    opt_c: optim.Optimizer,
    epochs: int = 5,
    n_critic: int = 5,
    clip_value: float = 0.01,
) -> tuple[list[float], list[float]]:
    g_losses, c_losses = [], []
    for epoch in range(1, epochs + 1):
        g_epoch = c_epoch = steps = 0.0
        for real_imgs, _ in loader:
            real_imgs = real_imgs.to(DEVICE)
            bs = real_imgs.size(0)
            for _ in range(n_critic):
                opt_c.zero_grad()
                z = torch.randn(bs, LATENT_DIM_GAN, device=DEVICE)
                fake_imgs = generator(z).detach()
                c_loss = critic(fake_imgs).mean() - critic(real_imgs).mean()
                c_loss.backward()
                opt_c.step()
                for p in critic.parameters():
                    p.data.clamp_(-clip_value, clip_value)
            opt_g.zero_grad()
            z = torch.randn(bs, LATENT_DIM_GAN, device=DEVICE)
            g_loss = -critic(generator(z)).mean()
            g_loss.backward()
            opt_g.step()
            g_epoch += g_loss.item()
            c_epoch += c_loss.item()
            steps += 1
        g_losses.append(g_epoch / max(steps, 1))
        c_losses.append(c_epoch / max(steps, 1))
        print(f"WGAN epoch {epoch:3d} | C {c_losses[-1]:.4f} | G {g_losses[-1]:.4f}")
    return g_losses, c_losses


class ConditionalGenerator(nn.Module):
    def __init__(self, latent_dim: int = LATENT_DIM_GAN, num_classes: int = 10):
        super().__init__()
        self.latent_dim = latent_dim
        self.num_classes = num_classes
        self.net = Generator(latent_dim + num_classes)

    def forward(self, z: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        y_onehot = F.one_hot(y, self.num_classes).float().to(z.device)
        return self.net(torch.cat([z, y_onehot], dim=1))


class ConditionalDiscriminator(nn.Module):
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.num_classes = num_classes
        self.net = nn.Sequential(
            nn.Linear(784 + num_classes, 512),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(256, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        y_onehot = F.one_hot(y, self.num_classes).float().to(x.device)
        return self.net(torch.cat([x.view(x.size(0), -1), y_onehot], dim=1))


def show_cgan_samples(generator: ConditionalGenerator, name: str) -> None:
    generator.eval()
    labels = torch.arange(10, device=DEVICE).repeat_interleave(10)
    with torch.no_grad():
        z = torch.randn(labels.size(0), generator.latent_dim, device=DEVICE)
        imgs = (generator(z, labels).cpu() + 1) / 2
    save_image(make_grid(imgs, nrow=10), FIG_DIR / f"{name}.png")
    generator.train()


def train_cgan(
    generator: ConditionalGenerator,
    discriminator: ConditionalDiscriminator,
    loader: DataLoader,
    opt_g: optim.Optimizer,
    opt_d: optim.Optimizer,
    epochs: int = 10,
) -> tuple[list[float], list[float]]:
    criterion = nn.BCELoss()
    g_losses, d_losses = [], []
    generator.train()
    discriminator.train()
    for epoch in range(1, epochs + 1):
        g_epoch = d_epoch = 0.0
        for real_imgs, labels in loader:
            real_imgs = real_imgs.to(DEVICE)
            labels = labels.to(DEVICE)
            bs = real_imgs.size(0)
            real_targets = torch.ones(bs, 1, device=DEVICE)
            fake_targets = torch.zeros(bs, 1, device=DEVICE)

            opt_d.zero_grad()
            d_loss_real = criterion(discriminator(real_imgs, labels), real_targets)
            z = torch.randn(bs, generator.latent_dim, device=DEVICE)
            fake_labels = torch.randint(0, 10, (bs,), device=DEVICE)
            fake_imgs = generator(z, fake_labels).detach()
            d_loss_fake = criterion(discriminator(fake_imgs, fake_labels), fake_targets)
            d_loss = 0.5 * (d_loss_real + d_loss_fake)
            d_loss.backward()
            opt_d.step()
            d_epoch += d_loss.item()

            opt_g.zero_grad()
            z = torch.randn(bs, generator.latent_dim, device=DEVICE)
            target_labels = torch.randint(0, 10, (bs,), device=DEVICE)
            g_loss = criterion(discriminator(generator(z, target_labels), target_labels), real_targets)
            g_loss.backward()
            opt_g.step()
            g_epoch += g_loss.item()

        g_losses.append(g_epoch / len(loader))
        d_losses.append(d_epoch / len(loader))
        print(f"cGAN epoch {epoch:3d} | D {d_losses[-1]:.4f} | G {g_losses[-1]:.4f}")
    show_cgan_samples(generator, "cgan_conditioned_samples")
    return g_losses, d_losses


def plot_curve(values: list[float], name: str, ylabel: str = "Loss") -> None:
    plt.figure(figsize=(8, 4))
    plt.plot(values)
    plt.xlabel("Epoch")
    plt.ylabel(ylabel)
    plt.title(name.replace("_", " "))
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(FIG_DIR / f"{name}.png", dpi=160)
    plt.close()


def plot_multi_curve(series: dict[str, list[float]], name: str) -> None:
    plt.figure(figsize=(8, 4))
    for label, values in series.items():
        plt.plot(values, label=label)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(name.replace("_", " "))
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(FIG_DIR / f"{name}.png", dpi=160)
    plt.close()


def compute_test_mse(model: nn.Module, loader: DataLoader, model_type: str = "ae") -> float:
    model.eval()
    total_mse = 0.0
    with torch.no_grad():
        for x, _ in loader:
            x = x.to(DEVICE)
            x_hat = model(x) if model_type == "ae" else model(x)[0]
            total_mse += F.mse_loss(x_hat, x, reduction="sum").item()
    return total_mse / len(loader.dataset)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="Run a short smoke-test version.")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--subset-size", type=int, default=None)
    parser.add_argument("--ae-epochs", type=int, default=20)
    parser.add_argument("--vae-epochs", type=int, default=20)
    parser.add_argument("--gan-epochs", type=int, default=50)
    parser.add_argument("--bonus", action="store_true", help="Run optional ConvVAE and WGAN bonus experiments.")
    args = parser.parse_args()

    if args.quick:
        args.subset_size = args.subset_size or 512
        args.ae_epochs = min(args.ae_epochs, 1)
        args.vae_epochs = min(args.vae_epochs, 1)
        args.gan_epochs = min(args.gan_epochs, 1)

    seed_everything()
    ensure_dirs()
    print(f"Using device: {DEVICE}")
    train_loader, test_loader, train_loader_gan = make_loaders(args.batch_size, args.subset_size)

    metrics: dict[str, float | list[float] | dict[str, list[float]]] = {}

    ae = Autoencoder(latent_dim=16).to(DEVICE)
    ae_losses = train_ae(ae, train_loader, optim.Adam(ae.parameters(), lr=1e-3), args.ae_epochs)
    metrics["ae_losses"] = ae_losses
    plot_curve(ae_losses, "ae_loss_curve")
    show_reconstructions(ae, test_loader, "ae_reconstructions")

    ae2d = Autoencoder(latent_dim=2).to(DEVICE)
    ae2d_losses = train_ae(ae2d, train_loader, optim.Adam(ae2d.parameters(), lr=1e-3), args.ae_epochs)
    metrics["ae2d_losses"] = ae2d_losses
    plot_latent_space_2d(ae2d, test_loader, "ae_2d_latent_space")

    ae64 = Autoencoder(latent_dim=64).to(DEVICE)
    ae64_losses = train_ae(ae64, train_loader, optim.Adam(ae64.parameters(), lr=1e-3), args.ae_epochs)
    metrics["ae64_losses"] = ae64_losses

    vae = VAE(latent_dim=16).to(DEVICE)
    vae_history = train_vae(vae, train_loader, optim.Adam(vae.parameters(), lr=1e-3), args.vae_epochs, beta=1.0)
    metrics["vae_history"] = vae_history
    plot_multi_curve(vae_history, "vae_loss_curves")
    generate_samples_vae(vae, "vae_generated_samples")
    show_reconstructions(vae, test_loader, "vae_reconstructions")
    interpolate_vae(vae, test_loader, "vae_interpolation")

    vae2d = VAE(latent_dim=2).to(DEVICE)
    vae2d_history = train_vae(vae2d, train_loader, optim.Adam(vae2d.parameters(), lr=1e-3), args.vae_epochs, beta=1.0)
    metrics["vae2d_history"] = vae2d_history
    plot_latent_space_2d(vae2d, test_loader, "vae_2d_latent_space")

    beta_vae = VAE(latent_dim=16).to(DEVICE)
    beta_history = train_vae(beta_vae, train_loader, optim.Adam(beta_vae.parameters(), lr=1e-3), args.vae_epochs, beta=4.0)
    metrics["beta_vae_history"] = beta_history
    plot_multi_curve({"beta1_recon": vae_history["recon"], "beta4_recon": beta_history["recon"]}, "beta_vae_recon_comparison")
    plot_multi_curve({"beta1_kl": vae_history["kl"], "beta4_kl": beta_history["kl"]}, "beta_vae_kl_comparison")
    generate_samples_vae(beta_vae, "beta_vae_generated_samples")

    generator = Generator(LATENT_DIM_GAN).to(DEVICE)
    discriminator = Discriminator().to(DEVICE)
    g_losses, d_losses = train_gan(
        generator,
        discriminator,
        train_loader_gan,
        optim.Adam(generator.parameters(), lr=2e-4, betas=(0.5, 0.999)),
        optim.Adam(discriminator.parameters(), lr=2e-4, betas=(0.5, 0.999)),
        args.gan_epochs,
        "gan",
    )
    metrics["gan_g_losses"] = g_losses
    metrics["gan_d_losses"] = d_losses
    plot_multi_curve({"Generator": g_losses, "Discriminator": d_losses}, "gan_training_curves")

    generator_mc = Generator(LATENT_DIM_GAN).to(DEVICE)
    discriminator_mc = Discriminator().to(DEVICE)
    g_mc_losses, d_mc_losses = train_gan(
        generator_mc,
        discriminator_mc,
        train_loader_gan,
        optim.Adam(generator_mc.parameters(), lr=1e-2, betas=(0.5, 0.999)),
        optim.Adam(discriminator_mc.parameters(), lr=2e-4, betas=(0.5, 0.999)),
        max(1, min(30, args.gan_epochs)),
        "gan_high_lr",
    )
    metrics["gan_high_lr_g_losses"] = g_mc_losses
    metrics["gan_high_lr_d_losses"] = d_mc_losses
    plot_multi_curve({"Generator": g_mc_losses, "Discriminator": d_mc_losses}, "gan_high_lr_training_curves")

    if args.bonus:
        conv_ae = ConvAutoencoder(latent_dim=16).to(DEVICE)
        conv_ae_losses = train_ae(conv_ae, train_loader, optim.Adam(conv_ae.parameters(), lr=1e-3), args.ae_epochs)
        metrics["conv_ae_losses"] = conv_ae_losses
        show_reconstructions(conv_ae, test_loader, "conv_ae_reconstructions")

        conv_vae = ConvVAE(latent_dim=16).to(DEVICE)
        conv_vae_history = train_vae(conv_vae, train_loader, optim.Adam(conv_vae.parameters(), lr=1e-3), args.vae_epochs, beta=1.0)
        metrics["conv_vae_history"] = conv_vae_history
        show_reconstructions(conv_vae, test_loader, "conv_vae_reconstructions")

        wgan_g = Generator(LATENT_DIM_GAN).to(DEVICE)
        wgan_c = Critic().to(DEVICE)
        wgan_g_losses, wgan_c_losses = train_wgan(
            wgan_g,
            wgan_c,
            train_loader_gan,
            optim.RMSprop(wgan_g.parameters(), lr=5e-5),
            optim.RMSprop(wgan_c.parameters(), lr=5e-5),
            epochs=max(1, min(5, args.gan_epochs)),
        )
        metrics["wgan_g_losses"] = wgan_g_losses
        metrics["wgan_c_losses"] = wgan_c_losses
        show_gan_samples(wgan_g, "wgan_samples")

        cgan_g = ConditionalGenerator().to(DEVICE)
        cgan_d = ConditionalDiscriminator().to(DEVICE)
        cgan_g_losses, cgan_d_losses = train_cgan(
            cgan_g,
            cgan_d,
            train_loader_gan,
            optim.Adam(cgan_g.parameters(), lr=2e-4, betas=(0.5, 0.999)),
            optim.Adam(cgan_d.parameters(), lr=2e-4, betas=(0.5, 0.999)),
            epochs=max(1, min(10, args.gan_epochs)),
        )
        metrics["cgan_g_losses"] = cgan_g_losses
        metrics["cgan_d_losses"] = cgan_d_losses

    metrics["ae_test_mse"] = compute_test_mse(ae, test_loader, "ae")
    metrics["ae2d_test_mse"] = compute_test_mse(ae2d, test_loader, "ae")
    metrics["ae64_test_mse"] = compute_test_mse(ae64, test_loader, "ae")
    metrics["vae_test_mse"] = compute_test_mse(vae, test_loader, "vae")
    metrics["beta_vae_test_mse"] = compute_test_mse(beta_vae, test_loader, "vae")

    torch.save(ae.state_dict(), CKPT_DIR / "autoencoder.pt")
    torch.save(vae.state_dict(), CKPT_DIR / "vae.pt")
    torch.save(beta_vae.state_dict(), CKPT_DIR / "beta_vae.pt")
    torch.save(generator.state_dict(), CKPT_DIR / "gan_generator.pt")
    torch.save(discriminator.state_dict(), CKPT_DIR / "gan_discriminator.pt")

    with (OUTPUT_DIR / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(json.dumps({k: v for k, v in metrics.items() if isinstance(v, float)}, indent=2))
    print(f"Saved outputs to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()

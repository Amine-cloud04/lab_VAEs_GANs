# Deep Generative Models Lab

Author: AMINE MIMIS

This submission completes the advanced lab on Autoencoders, Variational Autoencoders, and GANs using MNIST.

## Contents

- `src/generative_models_lab.py` - complete PyTorch implementation for AE, VAE, beta-VAE, GAN, high-learning-rate GAN experiment, ConvAE, ConvVAE, WGAN, and cGAN helpers.
- `reports/answers.md` - written answers for all lab questions.
- `requirements.txt` - Python dependencies.
- `outputs/figures/` - generated visualizations after running the script.
- `outputs/checkpoints/` - saved model weights after running the script.

## Run

Install dependencies:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Run a fast smoke test:

```bash
.venv/bin/python src/generative_models_lab.py --quick
```

Run the full lab configuration:

```bash
.venv/bin/python src/generative_models_lab.py
```

Run the optional bonus experiments too:

```bash
.venv/bin/python src/generative_models_lab.py --bonus
```

The script saves loss curves, reconstructions, generated samples, latent-space plots, interpolation grids, metrics, and checkpoints under `outputs/`.

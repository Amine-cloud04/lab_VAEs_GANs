# Written Report - AE, VAE, and GANs

Author: AMINE MIMIS

## Part 1 - Autoencoder

**Q1.1** The bottleneck forces the encoder to keep only the information needed to reconstruct the input. If `latent_dim=784`, the model can nearly learn an identity map and compression becomes weak. If `latent_dim=1`, too much information is discarded, so reconstructions become blurry or class-ambiguous.

**Q1.2** BCE can be used when pixels are treated as Bernoulli probabilities, which is common for normalized MNIST. MSE corresponds to a Gaussian output model with fixed variance. BCE is best when the decoder predicts independent pixel probabilities; MSE is best when reconstruction errors are treated as continuous Gaussian noise.

**Q1.3** A 2-D AE latent plot usually forms separated but irregular clusters with gaps. Since a plain AE does not regularize the latent distribution, sampling `z ~ N(0, I)` can land in empty regions that the decoder never saw during training, producing unrealistic digits.

**Q1.4** `latent_dim=64` should have lower test MSE and sharper reconstructions than `latent_dim=2` because it stores more information. `latent_dim=2` is easier to visualize and more compressed, but the compression removes details needed for clean digit reconstruction.

**Q1.5** A convolutional AE usually improves MNIST reconstruction quality because convolutions preserve local image structure and exploit translation patterns. Fully connected layers ignore spatial layout after flattening, so they need more parameters to learn the same image regularities.

## Part 2 - Variational Autoencoder

**Q2.1** The reparameterization trick is needed because direct random sampling blocks ordinary backpropagation through the stochastic node. Writing `z = mu + std * eps`, with `eps` sampled independently, keeps the random part outside the learned parameters and lets gradients flow through `mu` and `log_var`.

**Q2.2** Posterior collapse happens when the decoder learns to reconstruct while ignoring `z`, and the KL term pushes the approximate posterior toward the prior for every input. Then `mu -> 0`, `log_var -> 0`, and the latent representation carries little or no information about the image.

**Q2.3** The AE latent space is usually irregular and can contain holes. The VAE latent space is smoother and more centralized because the KL term pulls each posterior toward `N(0, I)`. That makes random sampling and interpolation more reliable.

**Q2.4** Increasing beta from 1 to 4 weights the KL term more heavily. This regularizes the latent space and can encourage smoother or more disentangled factors, but it increases reconstruction loss because the model is less free to encode exact image details.

**Q2.5** For `q(z|x)=N(mu, diag(sigma^2))` and `p(z)=N(0,I)`,
`KL(q||p)=E_q[log q(z|x)-log p(z)]`.
For one dimension, `log q=-0.5[log(2*pi*sigma^2)+(z-mu)^2/sigma^2]` and `log p=-0.5[log(2*pi)+z^2]`.
Taking the expectation under `q`, `E[(z-mu)^2]=sigma^2` and `E[z^2]=mu^2+sigma^2`.
So `KL=0.5[-log sigma^2 - 1 + mu^2 + sigma^2]`.
Summing over dimensions gives `KL=-0.5 * sum(1 + log_var - mu^2 - exp(log_var))`.

**Q2.6** Yes. A Gaussian decoder with unit variance corresponds to an MSE reconstruction term, up to constants. The decoder could omit the Bernoulli interpretation and model continuous pixel intensities instead.

## Part 3 - GAN

**Q3.1** `.detach()` prevents the discriminator update from backpropagating into the generator. Without it, the discriminator loss would build gradients for `G` during the wrong optimization step and can also cause graph reuse errors if the same fake batch is used again.

**Q3.2** The non-saturating generator loss maximizes `log D(G(z))`, which gives stronger gradients when the discriminator confidently rejects fakes. The original `log(1-D(G(z)))` form saturates when `D(G(z))` is close to 0, so the generator receives very small gradients early in training.

**Q3.3** Mode collapse occurs when the generator maps many noise vectors to a small set of outputs. In the high-generator-learning-rate experiment, the expected behavior is unstable losses and repeated, low-diversity digit-like shapes. Mitigations include minibatch discrimination, spectral normalization, Wasserstein loss with gradient penalty, feature matching, and unrolled GAN training.

**Q3.4** At the Nash equilibrium, the discriminator cannot distinguish real from fake and predicts 0.5 for both. With BCE averaged over real and fake terms as `0.5*(loss_real+loss_fake)`, `L_D` should approach about `log(2)=0.693`. If `L_D -> 0` rapidly, the discriminator is overpowering the generator.

**Q3.5** The script includes a Conditional GAN implementation. It concatenates one-hot labels to `z` in the generator and to flattened images in the discriminator, allowing digit-conditioned generation.

## Part 4 - Comparison and Analysis

**Q4.1** VAE outputs are often blurrier because pixel-wise BCE or MSE rewards the average of plausible outputs. When several sharp digits could explain a latent code, averaging them minimizes reconstruction loss but produces soft strokes. GANs optimize realism through a discriminator, so they tend to make sharper samples.

**Q4.2** A vanilla GAN has no encoder from image to latent code, so latent-space manipulation for an existing image requires inversion or an extra encoder. ALI/BiGAN adds an encoder and trains joint pairs `(x, E(x))` and `(G(z), z)` adversarially, learning both generation and inference.

**Q4.3** Pixel-wise MSE is poor for GANs because generated samples need not match a specific test image pixel by pixel. Better metrics include FID, which compares feature distributions of real and generated images using a pretrained network, and Inception Score, which rewards confident and diverse generated class predictions.

**Q4.4** For lossy compression, I would choose an AE or VAE. The encoder gives a compact latent code and the decoder reconstructs the image. `latent_dim` controls the bitrate-quality trade-off: smaller dimensions compress more but lose detail; larger dimensions preserve more detail but compress less.

**Q4.5** In medical imaging, I would often prefer a VAE when uncertainty and latent structure matter. For example, a VAE can learn a smooth latent representation of scans and sample plausible anatomical variations while also providing an encoder for anomaly detection or representation learning. The approximate density objective is useful when we care about whether a sample lies near the learned data manifold. A GAN may produce sharper images, but its lack of explicit likelihood and harder training dynamics can be risky when interpretability, coverage, and stability are important. If the goal were visual data augmentation where sharp realism mattered most and the evaluation was carefully controlled, a GAN or conditional GAN could be preferable. For clinical representation learning and controlled interpolation, the VAE is usually the safer engineering choice.

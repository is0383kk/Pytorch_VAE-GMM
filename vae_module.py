"""
Variational Autoencoder (VAE) module for the VAE-GMM mutual learning system.

This module provides the VAE implementation with encoder-decoder architecture,
training functionality, and utilities for latent space visualization and image reconstruction.
"""

from dataclasses import dataclass
from typing import Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.utils.data
from torch import nn, optim
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torchvision.utils import save_image

from tool import get_param, sample, visualize_ls


@dataclass
class VAEConfig:
    """Configuration class for VAE parameters."""

    # Architecture parameters
    latent_dim: int = 12  # Dimension of latent variable
    input_dim: int = 784  # MNIST image dimension (28x28)
    hidden_dim: int = 256  # Hidden layer dimension

    # Training parameters
    learning_rate: float = 1e-3
    reconstruction_loss: str = "bce"  # Binary cross-entropy for MNIST

    # Visualization parameters
    log_interval: int = 50  # Logging interval during training


class VAE(nn.Module):
    """
    Variational Autoencoder with encoder-decoder architecture for MNIST.

    The VAE includes:
    - Encoder: Maps input images to latent space (mean and log-variance)
    - Decoder: Reconstructs images from latent representations
    - Reparameterization: Enables backpropagation through stochastic sampling
    """

    def __init__(self, config: VAEConfig) -> None:
        """
        Initialize VAE network layers.

        Args:
            config: VAE configuration containing architecture parameters
        """
        super(VAE, self).__init__()
        self.config = config

        # Encoder layers
        self.encoder_hidden = nn.Linear(config.input_dim, config.hidden_dim)
        self.encoder_mu = nn.Linear(config.hidden_dim, config.latent_dim)
        self.encoder_logvar = nn.Linear(config.hidden_dim, config.latent_dim)

        # Decoder layers
        self.decoder_hidden = nn.Linear(config.latent_dim, config.hidden_dim)
        self.decoder_output = nn.Linear(config.hidden_dim, config.input_dim)

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Encode input to latent space parameters.

        Args:
            x: Input tensor [batch_size, input_dim]

        Returns:
            Tuple of (mean, log_variance) tensors [batch_size, latent_dim]
        """
        hidden = F.relu(self.encoder_hidden(x))
        mu = self.encoder_mu(hidden)
        logvar = self.encoder_logvar(hidden)
        return mu, logvar

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """
        Reparameterization trick for backpropagation through stochastic sampling.

        Args:
            mu: Mean tensor [batch_size, latent_dim]
            logvar: Log-variance tensor [batch_size, latent_dim]

        Returns:
            Sampled latent vector [batch_size, latent_dim]
        """
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """
        Decode latent representation to output space.

        Args:
            z: Latent tensor [batch_size, latent_dim]

        Returns:
            Reconstructed output [batch_size, input_dim]
        """
        hidden = F.relu(self.decoder_hidden(z))
        return torch.sigmoid(self.decoder_output(hidden))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass through VAE.

        Args:
            x: Input tensor [batch_size, ...]

        Returns:
            Tuple of (reconstruction, mu, logvar, latent_sample)
        """
        x_flat = x.view(-1, self.config.input_dim)
        mu, logvar = self.encode(x_flat)
        z = self.reparameterize(mu, logvar)
        reconstruction = self.decode(z)
        return reconstruction, mu, logvar, z

    def compute_loss(
        self,
        reconstruction: torch.Tensor,
        target: torch.Tensor,
        mu: torch.Tensor,
        logvar: torch.Tensor,
        gmm_mu: Optional[torch.Tensor] = None,
        gmm_var: Optional[torch.Tensor] = None,
        device: torch.device = torch.device("cpu")
    ) -> torch.Tensor:
        """
        Compute VAE loss (reconstruction + KL divergence).

        Reference: Kingma and Welling. Auto-Encoding Variational Bayes. ICLR, 2014
        https://arxiv.org/abs/1312.6114

        Args:
            reconstruction: Reconstructed output [batch_size, input_dim]
            target: Original input [batch_size, input_dim]
            mu: Encoder mean [batch_size, latent_dim]
            logvar: Encoder log-variance [batch_size, latent_dim]
            gmm_mu: GMM mean parameters (None for standard normal prior)
            gmm_var: GMM variance parameters (None for standard normal prior)
            device: Device for computation

        Returns:
            Total loss tensor
        """
        # Reconstruction loss (Binary Cross-Entropy)
        target_flat = target.view(-1, self.config.input_dim)
        reconstruction_loss = F.binary_cross_entropy(
            reconstruction, target_flat, reduction="sum"
        )

        # KL divergence
        if gmm_mu is not None and gmm_var is not None:
            # Use GMM parameters as prior (mutual learning iterations > 0)
            kl_divergence = self._compute_gmm_kl_divergence(
                mu, logvar, gmm_mu, gmm_var, device
            )
        else:
            # Use standard normal prior (first iteration)
            kl_divergence = self._compute_standard_kl_divergence(mu, logvar)

        return reconstruction_loss + kl_divergence

    def _compute_standard_kl_divergence(
        self, mu: torch.Tensor, logvar: torch.Tensor
    ) -> torch.Tensor:
        """Compute KL divergence with standard normal prior N(0,I)."""
        return -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())

    def _compute_gmm_kl_divergence(
        self,
        mu: torch.Tensor,
        logvar: torch.Tensor,
        gmm_mu: torch.Tensor,
        gmm_var: torch.Tensor,
        device: torch.device
    ) -> torch.Tensor:
        """Compute KL divergence with GMM prior."""
        # Convert GMM parameters to appropriate format
        prior_mu = gmm_mu.to(device).expand_as(mu)
        prior_var = gmm_var.to(device).expand_as(logvar)
        prior_logvar = prior_var.log()

        # KL divergence components
        var_division = logvar.exp() / prior_var  # σ²_q / σ²_p
        diff = mu - prior_mu  # μ_q - μ_p
        diff_term = diff * diff / prior_var  # (μ_q - μ_p)² / σ²_p
        logvar_division = prior_logvar - logvar  # log(σ²_p) - log(σ²_q)

        kl_per_sample = 0.5 * (
            (var_division + diff_term + logvar_division).sum(1) - self.config.latent_dim
        )
        return kl_per_sample.sum()


def save_model_and_losses(
    model: VAE, loss_list: np.ndarray, iteration: int, model_dir: str
) -> None:
    """Save trained model and loss history."""
    # Save model state
    model_path = f"{model_dir}/pth/vae_{iteration}.pth"
    torch.save(model.state_dict(), model_path)

    # Save loss history
    loss_path = f"{model_dir}/npy/loss_{iteration}.npy"
    np.save(loss_path, loss_list)


def plot_training_losses(
    loss_list: np.ndarray, iteration: int, model_dir: str
) -> None:
    """Plot and save training loss curves."""
    plt.figure()
    plt.plot(range(len(loss_list)), loss_list, color="blue", label="ELBO")

    # Compare with first iteration if available
    if iteration != 0:
        try:
            loss_0 = np.load(f"{model_dir}/npy/loss_0.npy")
            plt.plot(range(len(loss_0)), loss_0, color="red", label="ELBO_I0")
        except FileNotFoundError:
            pass  # Skip comparison if first iteration data not available

    plt.xlabel("Epoch")
    plt.ylabel("ELBO")
    plt.legend(loc="lower right")
    plt.title(f"VAE Training Loss - Iteration {iteration}")

    # Save plot
    plot_path = f"{model_dir}/graph/vae_loss_{iteration}.png"
    plt.savefig(plot_path)
    plt.close()


def train_single_epoch(
    model: VAE,
    train_loader: DataLoader,
    optimizer: optim.Optimizer,
    iteration: int,
    gmm_mu: Optional[torch.Tensor],
    gmm_var: Optional[torch.Tensor],
    device: torch.device
) -> float:
    """Train VAE for one epoch."""
    model.train()
    total_loss = 0.0

    for batch_idx, (data, _) in enumerate(train_loader):
        data = data.to(device)
        optimizer.zero_grad()

        # Forward pass
        reconstruction, mu, logvar, latent = model(data)

        # Compute loss
        if iteration == 0:
            # First iteration: use standard normal prior
            loss = model.compute_loss(
                reconstruction, data, mu, logvar, device=device
            )
        else:
            # Subsequent iterations: use GMM prior
            batch_gmm_mu = gmm_mu[batch_idx] if gmm_mu is not None else None
            batch_gmm_var = gmm_var[batch_idx] if gmm_var is not None else None
            loss = model.compute_loss(
                reconstruction, data, mu, logvar,
                batch_gmm_mu, batch_gmm_var, device
            )

        # Backward pass
        loss = loss.mean()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss


def train(
    iteration: int,
    gmm_mu: Optional[torch.Tensor],
    gmm_var: Optional[torch.Tensor],
    epoch: int,
    train_loader: DataLoader,
    all_loader: DataLoader,
    model_dir: str = "./vae_gmm",
    device: torch.device = torch.device("cpu")
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Train VAE model for specified number of epochs.

    Args:
        iteration: Current mutual learning iteration
        gmm_mu: GMM mean parameters (None for first iteration)
        gmm_var: GMM variance parameters (None for first iteration)
        epoch: Number of training epochs
        train_loader: DataLoader for training batches
        all_loader: DataLoader for all data (used for latent variable extraction)
        model_dir: Directory to save model and results
        device: Device for computation

    Returns:
        Tuple of (latent_variables, labels, loss_history)
    """
    print(f"VAE Training Start - Iteration {iteration}")

    # Initialize model and optimizer
    config = VAEConfig()
    model = VAE(config).to(device)
    optimizer = optim.Adam(model.parameters(), lr=config.learning_rate)

    # Track losses
    loss_history = np.zeros(epoch)

    # Training loop
    for epoch_idx in range(epoch):
        epoch_loss = train_single_epoch(
            model, train_loader, optimizer, iteration,
            gmm_mu, gmm_var, device
        )

        # Store negative loss (ELBO)
        avg_loss = epoch_loss / len(train_loader.dataset)
        loss_history[epoch_idx] = -avg_loss

        # Log progress
        if (epoch_idx == 0 or (epoch_idx + 1) % config.log_interval == 0 or
            epoch_idx == epoch - 1):
            print(f"====> Epoch: {epoch_idx + 1}/{epoch}, Average loss: {avg_loss:.4f}")

    # Save model and results
    save_model_and_losses(model, loss_history, iteration, model_dir)
    plot_training_losses(loss_history, iteration, model_dir)

    # Extract latent variables for all data
    latent_vars, labels = extract_latent_variables(
        model, all_loader, device
    )

    return latent_vars, labels, loss_history


def load_trained_model(
    iteration: int, model_dir: str, device: torch.device
) -> VAE:
    """Load a trained VAE model from checkpoint."""
    config = VAEConfig()
    model = VAE(config).to(device)
    model_path = f"{model_dir}/pth/vae_{iteration}.pth"
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    return model


def extract_latent_variables(
    model: VAE, data_loader: DataLoader, device: torch.device
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extract latent variables and labels from all data using trained VAE.

    Args:
        model: Trained VAE model
        data_loader: DataLoader containing all data
        device: Device for computation

    Returns:
        Tuple of (latent_variables, labels) as numpy arrays
    """
    model.eval()
    with torch.no_grad():
        for batch_idx, (data, labels) in enumerate(data_loader):
            data = data.to(device)
            _, _, _, latent_vars = model(data)
            latent_vars = latent_vars.cpu()
            labels = labels.cpu()
            # Only process the first (and typically only) batch for all_loader
            break

    return latent_vars.detach().numpy(), labels.detach().numpy()


def decode(
    iteration: int,
    decode_k: int,
    sample_num: int,
    model_dir: str = "./vae_gmm",
    device: torch.device = torch.device("cpu")
) -> None:
    """
    Reconstruct images from GMM parameters using trained VAE decoder.

    Args:
        iteration: Which iteration's model to load
        decode_k: Cluster number of Gaussian distribution for sampling
        sample_num: Number of samples to generate
        model_dir: Directory containing model files
        device: Device for computation
    """
    print(f"Reconstructing {sample_num} images from GMM cluster {decode_k}")

    # Load trained model
    model = load_trained_model(iteration, model_dir, device)

    # Get GMM parameters and generate samples
    config = VAEConfig()
    mu_gmm, lambda_gmm, pi_gmm = get_param(iteration, model_dir=model_dir)
    manual_sample, _ = sample(
        iteration=iteration,
        x_dim=config.latent_dim,
        mu_gmm=mu_gmm,
        lambda_gmm=lambda_gmm,
        sample_num=sample_num,
        sample_k=decode_k,
        model_dir=model_dir,
    )

    # Convert to tensor and generate reconstructions
    samples = torch.from_numpy(manual_sample.astype(np.float32)).to(device)

    with torch.no_grad():
        reconstructions = model.decode(samples).cpu()
        # Save reconstructed images
        output_path = f"{model_dir}/recon/manual_{decode_k}.png"
        save_image(
            reconstructions.view(sample_num, 1, 28, 28),
            output_path
        )
        print(f"Saved reconstructed images to: {output_path}")


def plot_latent(
    iteration: int,
    all_loader: DataLoader,
    model_dir: str = "./vae_gmm",
    device: torch.device = torch.device("cpu")
) -> None:
    """
    Visualize VAE latent space using all data points.

    Args:
        iteration: Current iteration number
        all_loader: DataLoader containing all data
        model_dir: Directory for saving visualizations
        device: Device for computation
    """
    print("Plotting latent space visualization")

    # Load trained model
    model = load_trained_model(iteration, model_dir, device)

    # Extract latent variables for visualization
    latent_vars, labels = extract_latent_variables(model, all_loader, device)

    # Create visualization using tool function
    visualize_ls(iteration, latent_vars, labels, model_dir)

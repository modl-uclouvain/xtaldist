"""
Hybrid Discrete Profiler: 1D-ResNet Encoder with Causal Decoding Heads

This module implements the neural network architecture that maps 1D invariants
(AMD sequences + recovered lattice parameters) to discrete crystallographic parameters
through an autoregressive chain: N → SG → Wyckoff → Chemistry.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional, Dict, List
import numpy as np
from scipy.optimize import nnls
from wyckoff_database_real import get_real_wyckoff_database


def decompose_composition_descriptor(
    composition_descriptor: np.ndarray,
    element_embeddings: Dict[str, np.ndarray],
    element_list: List[str],
) -> np.ndarray:
    """Decompose composition descriptor back to element histogram using NNLS.

    The composition descriptor is a weighted sum of elemental embeddings:
        D = sum_i (histogram[i] * embedding[i])

    We recover the histogram by solving the linear system using non-negative least squares.

    Args:
        composition_descriptor: (D,) array - the composition descriptor from R vector
        element_embeddings: dict mapping element symbols to (D,) embeddings
        element_list: list of 89 element symbols in order

    Returns:
        histogram: (89,) array - non-negative element counts
    """
    # Build the embedding matrix (D, 89)
    embedding_matrix = np.stack([element_embeddings[e] for e in element_list], axis=1)

    # Solve NNLS: minimize ||embedding_matrix @ histogram - composition_descriptor||^2
    histogram, _ = nnls(embedding_matrix, composition_descriptor)

    return histogram


class SinkhornLayer(nn.Module):
    """Sinkhorn iterations for optimal transport with marginal constraints.

    Enforces that the transport matrix M satisfies:
    - Row sums match site atom counts (from wyckoff * occupation * multiplicity)
    - Column sums match composition histogram

    This is a differentiable approximation of the optimal transport problem.
    """

    def __init__(self, num_iterations: int = 20, epsilon: float = 1e-6):
        super().__init__()
        self.num_iterations = num_iterations
        self.epsilon = epsilon

    def forward(
        self,
        logits: torch.Tensor,
        row_marginals: torch.Tensor,
        col_marginals: torch.Tensor
    ) -> torch.Tensor:
        """
        Apply Sinkhorn iterations to enforce marginal constraints.

        Args:
            logits: (batch, num_sites, num_elements) unnormalized transport matrix
            row_marginals: (batch, num_sites) target row sums (site atom counts)
            col_marginals: (batch, num_elements) target column sums (composition histogram)

        Returns:
            M: (batch, num_sites, num_elements) transport matrix satisfying constraints
        """
        row_marginals = row_marginals.clamp_min(0.0)
        col_marginals = col_marginals.clamp_min(0.0)

        # Both marginals must have the same total mass. Preserve the predicted
        # relative site weights while matching the exact composition total.
        col_total = col_marginals.sum(dim=-1, keepdim=True)
        row_total = row_marginals.sum(dim=-1, keepdim=True)
        row_marginals = row_marginals * (
            col_total / row_total.clamp_min(self.epsilon)
        )
        empty_rows = row_total <= self.epsilon
        if empty_rows.any():
            uniform_rows = col_total / row_marginals.shape[-1]
            row_marginals = torch.where(
                empty_rows,
                uniform_rows.expand_as(row_marginals),
                row_marginals,
            )

        M = F.softmax(logits, dim=-1) * row_marginals.unsqueeze(-1)

        for _ in range(self.num_iterations):
            col_sums = M.sum(dim=1).clamp_min(self.epsilon)
            M = M * (col_marginals.unsqueeze(1) / col_sums.unsqueeze(1))

            row_sums = M.sum(dim=-1).clamp_min(self.epsilon)
            M = M * (row_marginals.unsqueeze(-1) / row_sums.unsqueeze(-1))

        return M


class ResidualBlock1D(nn.Module):
    """Strided residual block for 1D sequence processing."""
    
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1, kernel_size: int = 3):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size, stride=1, padding=kernel_size//2)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size, stride=stride, padding=kernel_size//2)
        self.bn2 = nn.BatchNorm1d(out_channels)
        
        # Shortcut connection
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride),
                nn.BatchNorm1d(out_channels)
            )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = self.relu(out)
        return out


class AMDEncoder(nn.Module):
    """
    1D-ResNet encoder for AMD sequences.
    
    Processes 2-channel input (geometric + chemical AMD) through strided residual blocks,
    preserves spatial ordering via strided convolutions (no global pooling).
    """
    
    def __init__(
        self,
        seq_len: int = 200,
        in_channels: int = 2,
        base_channels: int = 64,
        num_blocks: int = 4,
        latent_dim: int = 256,
        dropout: float = 0.1
    ):
        super().__init__()
        self.seq_len = seq_len
        self.in_channels = in_channels
        self.base_channels = base_channels
        self.latent_dim = latent_dim
        
        # Initial projection
        self.conv_in = nn.Conv1d(in_channels, base_channels, kernel_size=7, stride=2, padding=3)
        self.bn_in = nn.BatchNorm1d(base_channels)
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(dropout)
        
        # Residual blocks with progressive downsampling
        self.blocks = nn.ModuleList()
        channels = base_channels
        current_len = seq_len // 2  # After conv_in
        
        for i in range(num_blocks):
            out_channels = base_channels * (2 ** i)
            stride = 2 if i < num_blocks - 1 else 1
            self.blocks.append(ResidualBlock1D(channels, out_channels, stride=stride))
            channels = out_channels
            if stride == 2:
                current_len = (current_len + 1) // 2  # Handle odd lengths
        
        # Final strided convolution to flatten spatial dimension
        # For k=200 with 4 blocks (3 strides of 2): 200 -> 100 -> 50 -> 25 -> 25
        self.conv_flat = nn.Conv1d(channels, latent_dim, kernel_size=3, stride=1, padding=1)
        self.output_len = current_len  # Fixed output length from striding
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch_size, in_channels, seq_len)
        Returns:
            h_flat: (batch_size, latent_dim * output_len)
        """
        x = self.relu(self.bn_in(self.conv_in(x)))
        
        for block in self.blocks:
            x = block(x)
        
        x = self.conv_flat(x)  # (batch, latent_dim, output_len)
        x = self.dropout(x)
        h_flat = x.flatten(1)  # (batch, latent_dim * output_len)
        
        return h_flat


class DiscreteProfiler(nn.Module):
    """
    Complete Hybrid Discrete Profiler with causal decoding heads.
    
    Autoregressive chain: N → SG → Wyckoff → Chemistry
    """
    
    def __init__(
        self,
        seq_len: int = 200,
        in_channels: int = 2,
        base_channels: int = 64,
        num_blocks: int = 4,
        latent_dim: int = 512,
        max_atoms: int = 50,
        num_space_groups: int = 230,
        num_wyckoff: int = 27,
        num_elements: int = 89,
        chem_dim: int = 40,
        comp_dim: int = 832,
        gauss_dim: int = 0,
        k: int = 200,
        k_lat: int = 200,
        dropout: float = 0.1
    ):
        super().__init__()
        self.seq_len = seq_len
        self.max_atoms = max_atoms
        self.num_space_groups = num_space_groups
        self.num_wyckoff = num_wyckoff
        self.num_elements = num_elements
        self.chem_dim = chem_dim
        self.comp_dim = comp_dim
        self.gauss_dim = gauss_dim
        self.k = k
        self.k_lat = k_lat

        # Physical primitive multiplicity for each (space group, Wyckoff letter).
        # Using primitive multiplicities to match the primitive cell representation.
        wyckoff_db = get_real_wyckoff_database()
        self.multiplicity_table = torch.zeros(num_space_groups, num_wyckoff, dtype=torch.float32)
        for sg_number in range(1, num_space_groups + 1):
            for site_idx in range(num_wyckoff):
                letter = 'α' if site_idx == 26 else chr(ord('a') + site_idx)
                self.multiplicity_table[sg_number - 1, site_idx] = float(
                    wyckoff_db.get_primitive_multiplicity(sg_number, letter)
                )

        # Encoder
        self.encoder = AMDEncoder(seq_len, in_channels, base_channels, num_blocks, latent_dim, dropout=dropout)
        encoder_output_dim = latent_dim * self.encoder.output_len

        # Recovered lattice projection (6D lattice parameters: a, b, c, alpha, beta, gamma)
        # Also include composition descriptor and Gaussian descriptors from R vector
        self.lattice_proj = nn.Linear(encoder_output_dim + 6 + comp_dim + gauss_dim, latent_dim)

        self.z_norm = nn.LayerNorm(latent_dim)
        self.dropout = nn.Dropout(dropout)

        # Head A: Total atom count (classification)
        self.head_count = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, max_atoms)
        )

        # Head B: Space group classification
        self.head_sg = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, num_space_groups)
        )

        # Embeddings for N and SG (for conditioning later heads)
        self.embed_count = nn.Embedding(max_atoms, 32)
        self.embed_sg = nn.Embedding(num_space_groups, 64)

        # Head C: Wyckoff histogram (conditioned on N and SG)
        self.core_dim = latent_dim + 32 + 64
        self.head_wyckoff = nn.Sequential(
            nn.Linear(self.core_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, num_wyckoff)
        )

        # Head C2: Occupation fractions (conditioned on N and SG)
        self.head_occupation = nn.Sequential(
            nn.Linear(self.core_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, num_wyckoff),
            nn.Sigmoid()  # Constrain to [0, 1]
        )

        # Site embedding for Wyckoff letters
        self.embed_site = nn.Embedding(num_wyckoff, 32)

        # Head D: Transport matrix prediction (joint element-site assignment)
        self.transport_input_dim = self.core_dim + 32
        self.transport_norm = nn.LayerNorm(self.transport_input_dim)
        self.head_transport = nn.Sequential(
            nn.Linear(self.transport_input_dim, 1024),
            nn.LayerNorm(1024),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(1024, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, num_elements)  # Output (27, 89) logits per site
        )

        # Sinkhorn layer for enforcing marginal constraints
        self.sinkhorn = SinkhornLayer(num_iterations=20, epsilon=1e-6)
    
    def forward(
        self,
        r_vector: torch.Tensor,
        lattice_params: torch.Tensor,
        composition_histogram: Optional[torch.Tensor] = None,
        count_target: Optional[torch.Tensor] = None,
        sg_target: Optional[torch.Tensor] = None,
        loss_weights: Optional[Dict[str, float]] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass through the causal chain.

        Args:
            r_vector: (batch_size, 2k + k_lat + 2 + comp_dim + gauss_dim) - full XTALDIST R vector
                Layout: [lc_geo(1), geo_shape(k), chem_dists(k), lc_lat(1), lat_shape(k_lat),
                         composition_descriptor(comp_dim), gaussian_descriptors(gauss_dim)]
            lattice_params: (batch_size, 6) - [a, b, c, alpha, beta, gamma]
                recovered from the lattice AMD fingerprint (precomputed at cache time)
            composition_histogram: (batch_size, 89) - composition histogram for Sinkhorn constraints
            count_target: (batch_size,) - for teacher forcing (optional)
            sg_target: (batch_size,) - for teacher forcing (optional)
            loss_weights: Dictionary of loss weights to skip disabled heads (optional)

        Returns:
            Dictionary containing predictions from all heads
        """
        if loss_weights is None:
            loss_weights = {
                'count': 1.0,
                'sg': 1.0,
                'wyckoff': 1.0,
                'occupation': 1.0,
                'transport': 1.0
            }

        batch_size = r_vector.shape[0]
        device = r_vector.device

        # Parse R vector: [lc_geo(1), geo_shape(k), chem_dists(k), lc_lat(1), lat_shape(k_lat),
        #                   composition_descriptor(comp_dim), gaussian_descriptors(gauss_dim)]
        geo_shape = r_vector[:, 1:1+self.k]                    # (batch, k)
        chem_dists = r_vector[:, 1+self.k:1+2*self.k]          # (batch, k)
        lat_shape = r_vector[:, 1+2*self.k+1:1+2*self.k+1+self.k_lat]  # (batch, k_lat)
        comp_start = 1 + 2*self.k + 1 + self.k_lat
        composition_descriptor = r_vector[:, comp_start:comp_start+self.comp_dim]  # (batch, comp_dim)

        # Stack AMD sequences as 2-channel input
        x = torch.stack([geo_shape, chem_dists], dim=1)  # (batch, 2, k)

        # Encode
        h_flat = self.encoder(x)

        # Concatenate recovered lattice parameters, composition descriptor, and Gaussian descriptors
        parts = [h_flat, lattice_params, composition_descriptor]
        if self.gauss_dim > 0:
            gauss_start = comp_start + self.comp_dim
            gaussian_descriptors = r_vector[:, gauss_start:gauss_start+self.gauss_dim]
            parts.append(gaussian_descriptors)
        h = torch.cat(parts, dim=1)

        z = self.lattice_proj(h)
        z = self.dropout(F.relu(self.z_norm(z)))

        # Head A: Count prediction
        logits_count = self.head_count(z)
        p_count = F.softmax(logits_count, dim=-1)

        # Use target if provided (teacher forcing), else use argmax
        # Both paths produce 1-indexed values to match ground truth convention
        if count_target is not None:
            count = count_target.long()
        else:
            count = torch.argmax(p_count, dim=-1) + 1

        # Head B: Space group prediction
        logits_sg = self.head_sg(z)
        p_sg = F.softmax(logits_sg, dim=-1)

        # Use target if provided (teacher forcing), else use argmax
        # Both paths produce 1-indexed values to match ground truth convention
        if sg_target is not None:
            sg = sg_target.long()
        else:
            sg = torch.argmax(p_sg, dim=-1) + 1

        # Condition subsequent heads on N and SG
        # Note: count and sg are 1-indexed (1-50, 1-230), embeddings are 0-indexed
        z_core = torch.cat([
            z,
            self.embed_count(count - 1),
            self.embed_sg(sg - 1)
        ], dim=1)

        # Head C: Wyckoff histogram (skip if weight is 0)
        if loss_weights.get('wyckoff', 0) > 0 or loss_weights.get('occupation', 0) > 0:
            wyckoff_raw = self.head_wyckoff(z_core)
            wyckoff_pred = F.relu(wyckoff_raw)  # Non-negative counts
        else:
            wyckoff_raw = torch.zeros(batch_size, self.num_wyckoff, device=device)
            wyckoff_pred = torch.zeros(batch_size, self.num_wyckoff, device=device)

        # Head C2: Occupation fractions (skip if weight is 0)
        if loss_weights.get('occupation', 0) > 0:
            occupation_pred = self.head_occupation(z_core)  # (batch, 27) in [0, 1]
        else:
            occupation_pred = torch.zeros(batch_size, self.num_wyckoff, device=device)

        # Head D: Transport matrix prediction (skip if weight is 0)
        if loss_weights.get('transport', 0) > 0:
            # Predict transport logits for all 27 Wyckoff sites
            site_ids = torch.arange(self.num_wyckoff, device=device).unsqueeze(0).expand(batch_size, -1)
            site_embeds = self.embed_site(site_ids)  # (batch, 27, 32)

            z_core_expanded = z_core.unsqueeze(1).expand(-1, self.num_wyckoff, -1)
            transport_input = torch.cat([z_core_expanded, site_embeds], dim=-1)
            transport_input = self.transport_norm(transport_input)
            transport_logits = self.head_transport(transport_input)  # (batch, 27, 89)

            # Apply Sinkhorn projection to enforce physical marginal constraints.
            # Wyckoff predictions count orbits, while composition_histogram counts
            # atoms, so multiplicity must be included in the row marginals.
            sg_indices = (sg - 1).clamp(0, self.num_space_groups - 1)
            multiplicity = self.multiplicity_table.to(device)[sg_indices]
            row_marginals = wyckoff_pred * occupation_pred * multiplicity

            # Column marginals: composition histogram
            if composition_histogram is not None:
                col_marginals = composition_histogram
            else:
                # Fallback: uniform distribution if not provided
                col_marginals = torch.ones(batch_size, self.num_elements, device=device) / self.num_elements

            # Apply Sinkhorn
            transport_matrix = self.sinkhorn(transport_logits, row_marginals, col_marginals)
        else:
            transport_logits = torch.zeros(batch_size, self.num_wyckoff, self.num_elements, device=device)
            transport_matrix = torch.zeros(batch_size, self.num_wyckoff, self.num_elements, device=device)

        return {
            'logits_count': logits_count,
            'p_count': p_count,
            'count': count,
            'logits_sg': logits_sg,
            'p_sg': p_sg,
            'sg': sg,
            'wyckoff_raw': wyckoff_raw,
            'wyckoff_pred': wyckoff_pred,
            'occupation_pred': occupation_pred,
            'transport_logits': transport_logits,
            'transport_matrix': transport_matrix
        }
    
    def compute_loss(
        self,
        outputs: Dict[str, torch.Tensor],
        count_true: torch.Tensor,
        sg_true: torch.Tensor,
        wyckoff_true: torch.Tensor,
        assignment_matrix_true: torch.Tensor,
        wyckoff_mask: torch.Tensor,
        occupation_true: Optional[torch.Tensor] = None,
        lambda_count: float = 1.0,
        lambda_sg: float = 1.0,
        lambda_wyckoff: float = 1.0,
        lambda_occupation: float = 1.0,
        lambda_transport: float = 1.0
    ) -> Dict[str, torch.Tensor]:
        """
        Compute weighted loss for all heads.

        Args:
            outputs: Dictionary from forward()
            count_true: (batch_size,) - true atom counts
            sg_true: (batch_size,) - true space groups
            wyckoff_true: (batch_size, 27) - true Wyckoff histogram
            assignment_matrix_true: (batch_size, 89, 27) - true assignment matrix
            wyckoff_mask: (batch_size, 27) - binary mask for active sites
            occupation_true: (batch_size, 27) - true occupation fractions (optional)
            lambda_*: Loss weights

        Returns:
            Dictionary of individual losses and total loss
        """
        # Count loss (categorical cross-entropy)
        loss_count = F.cross_entropy(outputs['logits_count'], count_true.long())

        # Space group loss (categorical cross-entropy)
        loss_sg = F.cross_entropy(outputs['logits_sg'], sg_true.long())

        # Wyckoff loss (MSE, masked)
        wyckoff_masked = outputs['wyckoff_pred'] * wyckoff_mask
        wyckoff_true_masked = wyckoff_true * wyckoff_mask
        loss_wyckoff = F.mse_loss(wyckoff_masked, wyckoff_true_masked)

        # Occupation loss (MSE, masked)
        loss_occupation = torch.tensor(0.0, device=outputs['wyckoff_pred'].device)
        if occupation_true is not None:
            occupation_masked = outputs['occupation_pred'] * wyckoff_mask
            occupation_true_masked = occupation_true * wyckoff_mask
            loss_occupation = F.mse_loss(occupation_masked, occupation_true_masked)

        # Transport matrix loss (cross-entropy against true assignment matrix)
        # The true assignment matrix is (89, 27), we need to transpose to (27, 89) for per-site prediction
        loss_transport = torch.tensor(0.0, device=outputs['transport_matrix'].device)
        if assignment_matrix_true is not None:
            # Transpose true assignment: (batch, 89, 27) -> (batch, 27, 89)
            assignment_true_t = assignment_matrix_true.transpose(1, 2)

            # Normalize non-empty target rows to get probability distributions.
            row_mass = assignment_true_t.sum(dim=-1)
            active_rows = row_mass > 1e-8
            assignment_probs = assignment_true_t / row_mass.clamp_min(1e-8).unsqueeze(-1)

            # Soft cross-entropy over active rows only.
            log_probs = F.log_softmax(outputs['transport_logits'], dim=-1)
            per_row_loss = -(assignment_probs * log_probs).sum(dim=-1)
            loss_transport = per_row_loss.masked_select(active_rows).mean() if active_rows.any() else per_row_loss.sum() * 0.0

        # Total loss
        loss_total = (
            lambda_count * loss_count +
            lambda_sg * loss_sg +
            lambda_wyckoff * loss_wyckoff +
            lambda_occupation * loss_occupation +
            lambda_transport * loss_transport
        )

        return {
            'loss_count': loss_count,
            'loss_sg': loss_sg,
            'loss_wyckoff': loss_wyckoff,
            'loss_occupation': loss_occupation,
            'loss_transport': loss_transport,
            'loss_total': loss_total
        }


def create_model(
    seq_len: int = 200,
    in_channels: int = 2,
    base_channels: int = 64,
    num_blocks: int = 4,
    latent_dim: int = 512,
    max_atoms: int = 50,
    num_space_groups: int = 230,
    num_wyckoff: int = 27,
    chem_dim: int = 40,
    k: int = 200,
    k_lat: int = 200,
    dropout: float = 0.1
) -> DiscreteProfiler:
    """Factory function to create the model with specified hyperparameters."""
    return DiscreteProfiler(
        seq_len=seq_len,
        in_channels=in_channels,
        base_channels=base_channels,
        num_blocks=num_blocks,
        latent_dim=latent_dim,
        max_atoms=max_atoms,
        num_space_groups=num_space_groups,
        num_wyckoff=num_wyckoff,
        chem_dim=chem_dim,
        k=k,
        k_lat=k_lat,
        dropout=dropout
    )


if __name__ == "__main__":
    # Test model instantiation and forward pass
    model = create_model()
    batch_size = 4
    
    # Dummy inputs
    r_vector = torch.randn(batch_size, 200 + 200 + 200 + 2)  # 2k + k_lat + 2
    lattice_params = torch.randn(batch_size, 6)
    
    # Forward pass
    outputs = model(r_vector, lattice_params)
    
    print("Model output shapes:")
    for key, val in outputs.items():
        print(f"  {key}: {val.shape}")
    
    # Test loss computation
    count_true = torch.randint(1, 24, (batch_size,))
    sg_true = torch.randint(1, 230, (batch_size,))
    wyckoff_true = torch.randint(0, 5, (batch_size, 27)).float()
    chem_true = torch.randn(batch_size, 27, model.chem_dim)
    wyckoff_mask = (wyckoff_true > 0).float()
    
    losses = model.compute_loss(outputs, count_true, sg_true, wyckoff_true, chem_true, wyckoff_mask)
    print("\nLosses:")
    for key, val in losses.items():
        print(f"  {key}: {val.item():.4f}")

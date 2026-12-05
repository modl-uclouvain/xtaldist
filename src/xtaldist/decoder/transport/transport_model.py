#!/usr/bin/env python3
"""Standalone transport head: assign elements to Wyckoff sites.

Receives a Wyckoff orbit distribution and composition histogram, assumes full
occupancy, and predicts which elements occupy which Wyckoff sites using
Sinkhorn-constrained soft cross-entropy.
"""

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent / "common"))

import torch
import torch.nn as nn
import torch.nn.functional as F

from model import AMDEncoder, SinkhornLayer
from wyckoff_database_real import get_real_wyckoff_database


class TransportModel(nn.Module):
    def __init__(self, seq_len=200, k_lat=200, comp_dim=832, gauss_dim=0,
                 max_atoms=20, num_space_groups=230, num_wyckoff=27,
                 num_elements=89, base_channels=64, num_blocks=4,
                 latent_dim=512, dropout=0.1, sinkhorn_iterations=20):
        super().__init__()
        self.seq_len = seq_len
        self.k_lat = k_lat
        self.comp_dim = comp_dim
        self.gauss_dim = gauss_dim
        self.max_atoms = max_atoms
        self.num_space_groups = num_space_groups
        self.num_wyckoff = num_wyckoff
        self.num_elements = num_elements

        wyckoff_db = get_real_wyckoff_database()
        multiplicity_table = torch.zeros(num_space_groups, num_wyckoff, dtype=torch.float32)
        for sg_number in range(1, num_space_groups + 1):
            for site_idx in range(num_wyckoff):
                letter = 'α' if site_idx == 26 else chr(ord('a') + site_idx)
                multiplicity_table[sg_number - 1, site_idx] = float(
                    wyckoff_db.get_primitive_multiplicity(sg_number, letter)
                )
        self.register_buffer("multiplicity_table", multiplicity_table)

        self.encoder = AMDEncoder(
            seq_len=seq_len,
            in_channels=2,
            base_channels=base_channels,
            num_blocks=num_blocks,
            latent_dim=latent_dim,
            dropout=dropout,
        )
        encoder_output_dim = latent_dim * self.encoder.output_len

        self.lattice_proj = nn.Linear(encoder_output_dim + 6 + comp_dim + gauss_dim, latent_dim)
        self.z_norm = nn.LayerNorm(latent_dim)
        self.dropout = nn.Dropout(dropout)

        self.embed_count = nn.Embedding(max_atoms, 32)
        self.embed_sg = nn.Embedding(num_space_groups, 64)
        self.core_dim = latent_dim + 32 + 64

        self.wyckoff_encoder = nn.Sequential(
            nn.Linear(num_wyckoff, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 64),
            nn.ReLU(inplace=True),
        )
        self.transport_core_dim = self.core_dim + 64

        self.composition_encoder = nn.Sequential(
            nn.Linear(num_elements, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 128),
            nn.ReLU(inplace=True),
        )

        self.embed_site = nn.Embedding(num_wyckoff, 32)

        transport_input_dim = self.transport_core_dim + 32 + 128
        self.transport_norm = nn.LayerNorm(transport_input_dim)
        self.head_transport = nn.Sequential(
            nn.Linear(transport_input_dim, 1024),
            nn.LayerNorm(1024),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(1024, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, num_elements),
        )

        self.sinkhorn = SinkhornLayer(num_iterations=sinkhorn_iterations, epsilon=1e-6)

    def encode_structure(self, r_vector, lattice_params):
        k = self.seq_len
        geo_shape = r_vector[:, 1:1 + k]
        chem_dists = r_vector[:, 1 + k:1 + 2 * k]
        comp_start = 1 + 2 * k + 1 + self.k_lat
        composition_descriptor = r_vector[:, comp_start:comp_start + self.comp_dim]
        x = torch.stack([geo_shape, chem_dists], dim=1)
        h_flat = self.encoder(x)
        parts = [h_flat, lattice_params, composition_descriptor]
        if self.gauss_dim > 0:
            gauss_start = comp_start + self.comp_dim
            gaussian_descriptors = r_vector[:, gauss_start:gauss_start + self.gauss_dim]
            parts.append(gaussian_descriptors)
        h = torch.cat(parts, dim=1)
        z = self.lattice_proj(h)
        return self.dropout(F.relu(self.z_norm(z)))

    def compute_row_marginals(self, wyckoff_hist, sg_indices):
        multiplicities = self.multiplicity_table[sg_indices]
        return wyckoff_hist.float() * multiplicities

    def forward(self, r_vector, lattice_params, count, sg, wyckoff_hist, composition_histogram):
        batch_size = r_vector.shape[0]
        device = r_vector.device

        z = self.encode_structure(r_vector, lattice_params)

        count_emb = self.embed_count(count.long())
        sg_emb = self.embed_sg(sg.long())
        z_core = torch.cat([z, count_emb, sg_emb], dim=1)

        wyckoff_emb = self.wyckoff_encoder(wyckoff_hist.float())
        z_transport = torch.cat([z_core, wyckoff_emb], dim=1)

        comp_emb = self.composition_encoder(composition_histogram.float())

        site_ids = torch.arange(self.num_wyckoff, device=device).unsqueeze(0).expand(batch_size, -1)
        site_embeds = self.embed_site(site_ids)

        z_transport_expanded = z_transport.unsqueeze(1).expand(-1, self.num_wyckoff, -1)
        comp_expanded = comp_emb.unsqueeze(1).expand(-1, self.num_wyckoff, -1)

        transport_input = torch.cat([z_transport_expanded, site_embeds, comp_expanded], dim=-1)
        transport_input = self.transport_norm(transport_input)
        transport_logits = self.head_transport(transport_input)

        sg_indices = sg.long().clamp(0, self.num_space_groups - 1)
        row_marginals = self.compute_row_marginals(wyckoff_hist, sg_indices)
        col_marginals = composition_histogram.float()

        transport_matrix = self.sinkhorn(transport_logits, row_marginals, col_marginals)

        return {
            "transport_logits": transport_logits,
            "transport_matrix": transport_matrix,
            "row_marginals": row_marginals,
            "col_marginals": col_marginals,
        }

    @torch.no_grad()
    def predict_one(self, r_vector, lattice_params, count, sg, wyckoff_hist, composition_histogram):
        self.eval()
        if r_vector.ndim == 1:
            r_vector = r_vector.unsqueeze(0)
        if lattice_params.ndim == 1:
            lattice_params = lattice_params.unsqueeze(0)
        if wyckoff_hist.ndim == 1:
            wyckoff_hist = wyckoff_hist.unsqueeze(0)
        if composition_histogram.ndim == 1:
            composition_histogram = composition_histogram.unsqueeze(0)
        device = next(self.parameters()).device
        outputs = self(
            r_vector.to(device),
            lattice_params.to(device),
            torch.tensor([count - 1], dtype=torch.long, device=device),
            torch.tensor([sg - 1], dtype=torch.long, device=device),
            wyckoff_hist.to(device),
            composition_histogram.to(device),
        )
        transport_matrix = outputs["transport_matrix"][0]
        row_marginals = outputs["row_marginals"][0]
        active_sites = row_marginals > 1e-8
        predictions = []
        for site_idx in range(self.num_wyckoff):
            if not active_sites[site_idx]:
                continue
            site_dist = transport_matrix[site_idx]
            top_element = int(site_dist.argmax().item())
            atom_count = float(row_marginals[site_idx].item())
            predictions.append({
                "site_index": site_idx,
                "element_index": top_element,
                "atom_count": atom_count,
                "distribution": site_dist.cpu(),
            })
        return {
            "transport_logits": outputs["transport_logits"][0].cpu(),
            "transport_matrix": transport_matrix.cpu(),
            "row_marginals": row_marginals.cpu(),
            "col_marginals": outputs["col_marginals"][0].cpu(),
            "predictions": predictions,
        }

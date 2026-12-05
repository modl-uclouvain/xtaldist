#!/usr/bin/env python3
"""Wyckoff candidate ranker conditioned on AMD features, N, and SG."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from model import AMDEncoder


class WyckoffRanker(nn.Module):
    def __init__(self, seq_len=200, k_lat=200, comp_dim=832, gauss_dim=0, max_atoms=20,
                 base_channels=64, num_blocks=4, latent_dim=512, dropout=0.1):
        super().__init__()
        self.seq_len = seq_len
        self.k_lat = k_lat
        self.comp_dim = comp_dim
        self.gauss_dim = gauss_dim
        self.max_atoms = max_atoms
        self.encoder = AMDEncoder(
            seq_len=seq_len,
            in_channels=2,
            base_channels=base_channels,
            num_blocks=num_blocks,
            latent_dim=latent_dim,
            dropout=dropout,
        )
        encoder_output_dim = latent_dim * self.encoder.output_len
        self.context_proj = nn.Linear(encoder_output_dim + 6 + comp_dim + gauss_dim, latent_dim)
        self.context_norm = nn.LayerNorm(latent_dim)
        self.context_dropout = nn.Dropout(dropout)
        self.count_embedding = nn.Embedding(max_atoms, 32)
        self.sg_embedding = nn.Embedding(230, 64)
        self.candidate_encoder = nn.Sequential(
            nn.Linear(27, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, 128),
            nn.ReLU(inplace=True),
        )
        self.scorer = nn.Sequential(
            nn.Linear(latent_dim + 128 + 32 + 64, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

    def encode_context(self, r_vector, lattice_params):
        k = self.seq_len
        geo_shape = r_vector[:, 1:1 + k]
        chem_dists = r_vector[:, 1 + k:1 + 2 * k]
        comp_start = 1 + 2 * k + 1 + self.k_lat
        composition_descriptor = r_vector[:, comp_start:comp_start + self.comp_dim]
        if composition_descriptor.shape[1] != self.comp_dim:
            raise ValueError(
                f"Expected composition descriptor width {self.comp_dim}, "
                f"received {composition_descriptor.shape[1]}"
            )
        encoded = self.encoder(torch.stack([geo_shape, chem_dists], dim=1))
        parts = [encoded, lattice_params, composition_descriptor]
        if self.gauss_dim > 0:
            gauss_start = comp_start + self.comp_dim
            gaussian_descriptors = r_vector[:, gauss_start:gauss_start + self.gauss_dim]
            parts.append(gaussian_descriptors)
        context = torch.cat(parts, dim=1)
        context = self.context_proj(context)
        return self.context_dropout(F.relu(self.context_norm(context)))

    def score_candidates(self, context, atom_counts, space_groups, candidates):
        if candidates.ndim != 3 or candidates.shape[-1] != 27:
            raise ValueError(f"Expected candidates with shape (batch, candidates, 27), got {candidates.shape}")
        candidate_features = self.candidate_encoder(candidates.float() / float(self.max_atoms))
        count_features = self.count_embedding(atom_counts).unsqueeze(1)
        sg_features = self.sg_embedding(space_groups).unsqueeze(1)
        context_features = context.unsqueeze(1).expand(-1, candidates.shape[1], -1)
        features = torch.cat([context_features, candidate_features, count_features.expand(-1, candidates.shape[1], -1), sg_features.expand(-1, candidates.shape[1], -1)], dim=-1)
        return self.scorer(features).squeeze(-1)

    def forward(self, r_vector, lattice_params, atom_counts, space_groups, candidates):
        context = self.encode_context(r_vector, lattice_params)
        return self.score_candidates(context, atom_counts, space_groups, candidates)

    @torch.no_grad()
    def rank_one(self, r_vector, lattice_params, atom_count, space_group, candidates, top_k=None):
        self.eval()
        if r_vector.ndim == 1:
            r_vector = r_vector.unsqueeze(0)
        if lattice_params.ndim == 1:
            lattice_params = lattice_params.unsqueeze(0)
        candidates = candidates if candidates.ndim == 3 else candidates.unsqueeze(0)
        device = next(self.parameters()).device
        scores = self(
            r_vector.to(device),
            lattice_params.to(device),
            torch.tensor([atom_count - 1], dtype=torch.long, device=device),
            torch.tensor([space_group - 1], dtype=torch.long, device=device),
            candidates.to(device),
        )[0]
        probabilities = torch.softmax(scores, dim=0)
        order = torch.argsort(scores, descending=True)
        if top_k is not None:
            order = order[:top_k]
        return {
            "indices": order.cpu(),
            "candidates": candidates[0, order].cpu(),
            "scores": scores[order].cpu(),
            "probabilities": probabilities[order].cpu(),
            "atom_count": atom_count,
            "space_group": space_group,
        }

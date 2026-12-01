"""ChemBed SELFIES Transformer VAE wrapper (256D or whitened-PCA latent space)."""

from __future__ import annotations

from math import prod
from pathlib import Path

import joblib
import numpy as np
import selfies as sf
import torch
from chembed import checkpoint_utils
from chembed import decode as dec
from chembed import encode as enc
from rdkit import Chem
from rdkit.rdBase import DisableLog

from eva.chemistry import canonicalize_smiles

DisableLog("rdApp.*")

MAX_SELFIES_TOKENS = 200
"""Reject decoded SELFIES longer than 200 tokens."""


def selfies_to_canonical(selfies_str: str) -> str | None:
    """Convert one SELFIES string to round-trip canonical SMILES, or ``None``."""
    if not selfies_str or selfies_str.count("[") > MAX_SELFIES_TOKENS:
        return None
    try:
        smi = sf.decoder(selfies_str)
    except Exception:
        return None
    return canonicalize_smiles(smi) if smi else None


class ChemBedVAE:
    """Encode and decode molecules in ChemBed's 256D (or whitened-PCA) latent space.

    Parameters
    ----------
    repo_id : str, default="3BioCompBio/chembed-default"
        HuggingFace model repository ID.
    device : str, default="cuda"
        Target compute device (``"cuda"`` or ``"cpu"``).
    pca_path : str, Path, or None, default=None
        Optional joblib-persisted ``sklearn.decomposition.PCA`` transform
        (whitened drug-like subspace). When set, :attr:`latent_dim` becomes
        ``pca.n_components_`` and :meth:`decode` / :meth:`encode` map
        transparently through ``inverse_transform`` / ``transform``.
    """

    def __init__(
        self,
        repo_id: str = "3BioCompBio/chembed-default",
        device: str = "cuda",
        pca_path: str | Path | None = None,
    ) -> None:
        use_cuda = device.startswith("cuda") and torch.cuda.is_available()
        self.device = torch.device(device if use_cuda else "cpu")
        self._vae = checkpoint_utils.load_vae_from_hub(
            device=self.device, repo_id=repo_id
        )
        self._vae.eval()
        self.raw_latent_dim = int(prod(self._vae.latent_dimension))
        self._pca = joblib.load(pca_path) if pca_path else None
        if self._pca is not None and self._pca.n_features_in_ != self.raw_latent_dim:
            raise ValueError(
                f"PCA expects {self._pca.n_features_in_} features, "
                f"VAE has {self.raw_latent_dim}"
            )
        self.latent_dim = (
            int(self._pca.n_components_)
            if self._pca is not None
            else self.raw_latent_dim
        )
        torch.set_float32_matmul_precision("high")

    @property
    def vocab(self) -> set[str]:
        """Set of SELFIES tokens supported by the underlying ChemBed model."""
        return set(self._vae.vocab)

    def decode(self, z: np.ndarray, batch_size: int = 256) -> list[str | None]:
        """Decode latent vectors ``(n, latent_dim)`` to canonical SMILES (``None`` if invalid)."""
        if len(z) == 0:
            return []

        if self._pca is not None:
            z = self._pca.inverse_transform(z)

        z_tensor = torch.as_tensor(z, dtype=torch.float32).unsqueeze(1)
        with (
            torch.inference_mode(),
            torch.amp.autocast(device_type=self.device.type, dtype=torch.bfloat16),
        ):
            selfies_list = dec.decode_zs_to_selfies(
                z_tensor, self._vae, batch_size=batch_size
            )
        return [selfies_to_canonical(s) for s in selfies_list]

    def encode_selfies(
        self, selfies_list: list[str], batch_size: int = 256
    ) -> np.ndarray:
        """Encode validated SELFIES strings into ``(len(selfies_list), latent_dim)``."""
        if not selfies_list:
            return np.empty((0, self.latent_dim), dtype=np.float32)
        zs = enc.encode_multiple_selfies(selfies_list, self._vae, batch_size=batch_size)
        arr = zs.squeeze(1).cpu().numpy().astype(np.float32)
        if self._pca is not None:
            return self._pca.transform(arr).astype(np.float32)
        return arr

    def encode(self, smiles: list[str], batch_size: int = 256) -> np.ndarray:
        """Encode SMILES strings into ``(len(smiles), latent_dim)`` latent vectors."""
        if not smiles:
            return np.empty((0, self.latent_dim), dtype=np.float32)

        valid_idx: list[int] = []
        valid_smiles: list[str] = []
        for i, s in enumerate(smiles):
            if s and Chem.MolFromSmiles(s) is not None:
                valid_idx.append(i)
                valid_smiles.append(s)

        out = np.zeros((len(smiles), self.raw_latent_dim), dtype=np.float32)
        if valid_smiles:
            zs = enc.encode_multiple_smiles(
                valid_smiles, self._vae, batch_size=batch_size
            )
            arr = zs.squeeze(1).cpu().numpy().astype(np.float32)
            for i, idx in enumerate(valid_idx):
                out[idx] = arr[i]
        if self._pca is not None:
            return self._pca.transform(out).astype(np.float32)
        return out

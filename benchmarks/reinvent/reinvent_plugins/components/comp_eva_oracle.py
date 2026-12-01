"""REINVENT 4 scoring plugin forwarding batches to EVA's local HTTP oracle server."""

from __future__ import annotations

__all__ = ["EvaOracle"]

from typing import List

import numpy as np
import requests
from pydantic import Field
from pydantic.dataclasses import dataclass
from reinvent.runmodes.handler import StageInterruptedControlled
from reinvent_plugins.components.add_tag import add_tag
from reinvent_plugins.components.component_results import ComponentResults


@add_tag("__parameters")
@dataclass
class Parameters:
    """Endpoint parameters collected by REINVENT 4's plugin loader."""

    server_url: List[str]
    timeout: List[float] = Field(default_factory=lambda: [300.0])


@add_tag("__component")
class EvaOracle:
    """Score SMILES via EVA's pinned MiniMol + TabPFN HTTP oracle server."""

    def __init__(self, params: Parameters) -> None:
        self.server_url = params.server_url[0]
        self.timeout = float(params.timeout[0]) if params.timeout else 300.0
        self.number_of_endpoints = 1
        # Delegate deduplication and attempt accounting to EVA's Oracle server.
        self.no_cache = True
        self._session = requests.Session()

    def __call__(self, smilies: List[str]) -> ComponentResults:
        """Send *smilies* to the EVA oracle server and raise on budget exhaustion."""
        resp = self._session.post(
            self.server_url,
            json={"smiles": list(smilies)},
            timeout=self.timeout,
        )
        resp.raise_for_status()
        payload = resp.json()
        if payload.get("budget_exhausted", False):
            raise StageInterruptedControlled(
                f"EVA oracle budget reached "
                f"({payload.get('oracle_calls')}/{payload.get('oracle_budget')})"
            )
        scores = np.asarray(payload["scores"], dtype=np.float32)
        return ComponentResults([scores])

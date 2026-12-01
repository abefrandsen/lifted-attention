"""Bridge between `confluence.torch.DictModule` configs and `contour.Run` experiment logging."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from confluence.torch import DictModule
from contour import Run

from lifted_attention.flops import ModelCost, measure_model_cost


def model_config_to_dict(model: DictModule) -> dict[str, Any]:
    """Serialize a resolved `DictModule.config` into a plain dict for Contour sidecar YAML."""
    return asdict(model.config)


def build_model_and_config(
    yaml_path: str | Path,
    *,
    overrides: Sequence[str] | None = None,
    seq_len: int = 128,
    return_dict: bool = False,
) -> tuple[DictModule, dict[str, Any], ModelCost]:
    """Instantiate a Confluence `DictModule`, resolve its config dict, and measure cost."""
    model = DictModule.from_yaml(
        yaml_path,
        overrides=list(overrides) if overrides else None,
        return_dict=return_dict,
    )
    cfg_dict = model_config_to_dict(model)
    cost = measure_model_cost(model, seq_len=seq_len)
    return model, cfg_dict, cost


def open_contour_run(
    *,
    title: str,
    model: DictModule,
    cost: ModelCost,
    extra_config: dict[str, Any] | None = None,
    parent: str | None = None,
    motivated_by: list[str] | None = None,
    root: str | Path | None = None,
    notes: str | None = None,
    takeaway: str | None = None,
) -> Run:
    """Create a `contour.Run` pre-populated with resolved Confluence config and model cost."""
    full_config: dict[str, Any] = {
        "model": model_config_to_dict(model),
        **(extra_config or {}),
    }
    run = Run(
        title=title,
        parent=parent,
        motivated_by=motivated_by,
        config=full_config,
        root=root,
        notes=notes,
        takeaway=takeaway,
    )
    run.compute["params"] = cost.params
    run.track(cost.params, name="params", context={"subset": "sys"})
    run.track(cost.flops_per_token, name="flops_per_tok", context={"subset": "sys"})
    return run

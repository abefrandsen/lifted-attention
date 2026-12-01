"""LAttenT (Lifted-Attention Transformer): nonlinear pairwise & separable feature-map lifted value attention."""

from lifted_attention.attention import (
    BaseAttention,
    GatedVMHA,
    LiftedValueAttention,
    PostAggGatedAttention,
    PreAggNonlinearAttention,
    ResGatedVMHA,
    VanillaMHA,
)
from lifted_attention.experiment import (
    build_model_and_config,
    model_config_to_dict,
    open_contour_run,
)
from lifted_attention.flops import (
    ModelCost,
    count_params,
    estimate_flops_per_token,
    measure_model_cost,
    solve_matched_d_ff,
)
from lifted_attention.lifting import (
    ChebyshevLifting,
    FourierLifting,
    NeuralFeatureLifting,
    PolynomialLifting,
    UnifiedBilinearAffine,
    build_lifting,
    get_activation,
)
from lifted_attention.synthetic import (
    SyntheticDataset,
    SyntheticTaskConfig,
    generate_synthetic_batch,
)
from lifted_attention.transformer import (
    ContinuousPosEmbedding,
    GELUFFN,
    LMHead,
    RMSNorm,
    SwiGLUFFN,
    TokenPosEmbedding,
    TransformerBlock,
    TransformerStack,
)

__all__ = [
    "BaseAttention",
    "ChebyshevLifting",
    "ContinuousPosEmbedding",
    "FourierLifting",
    "GELUFFN",
    "GatedVMHA",
    "LMHead",
    "LiftedValueAttention",
    "ModelCost",
    "NeuralFeatureLifting",
    "PolynomialLifting",
    "PostAggGatedAttention",
    "PreAggNonlinearAttention",
    "RMSNorm",
    "ResGatedVMHA",
    "SwiGLUFFN",
    "SyntheticDataset",
    "SyntheticTaskConfig",
    "TokenPosEmbedding",
    "TransformerBlock",
    "TransformerStack",
    "UnifiedBilinearAffine",
    "VanillaMHA",
    "build_lifting",
    "build_model_and_config",
    "count_params",
    "estimate_flops_per_token",
    "generate_synthetic_batch",
    "get_activation",
    "measure_model_cost",
    "model_config_to_dict",
    "open_contour_run",
    "solve_matched_d_ff",
]

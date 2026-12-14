"""Model loading (SDD 3.3.1): load_model(config) -> (model, tokenizer).

Returns the FP16 base model or the 4-bit AWQ checkpoint according to
config.precision. Nothing downstream may depend on which one it received.

The AWQ checkpoint was written by llmcompressor in compressed-tensors format
(see sentinel_awq.ipynb). config.awq_model is a local folder or a Hugging Face
Hub id. Loading it needs the versions it was written with:

    pip install llmcompressor==0.15.0 transformers==5.21.0

With compressed-tensors 0.20.1, transformers 5.21.0 loads it; 5.25.0 fails with a
size mismatch on weight_zero_point.
"""

import os
import re
from typing import Any

_HUB_ID = re.compile(r"^[\w.-]+/[\w.-]+$")


def model_source(config: Any) -> str:
    """Return the Hub id or folder to load for config.precision.

    Raises:
        FileNotFoundError: If the AWQ checkpoint is neither an existing folder
            nor a Hub id of the form ``owner/name``. Without this check a
            missing folder is sent to the Hub as a model id and the error says
            the repository was not found.
    """
    if config.precision != "awq4":
        return str(config.model)
    source = str(config.awq_model)
    if not os.path.isdir(source) and not _HUB_ID.match(source):
        raise FileNotFoundError(
            f"AWQ checkpoint not found: {source!r} is not a folder "
            f"(looked for {os.path.abspath(source)}) and not a Hub id of the form "
            "owner/name. Set awq_model in the config or pass --awq-model."
        )
    return source


def load_model(config: Any, device: str | None = None) -> tuple[Any, Any]:
    """Load the model and tokenizer for config.precision.

    Args:
        config: Needs ``precision``, ``model`` and ``awq_model``.
        device: Defaults to cuda when available, else cpu.

    Returns:
        (model, tokenizer), with the model in eval mode.
    """
    source = model_source(config)  # before the heavy imports, so a bad path fails fast

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if config.precision == "awq4":
        try:
            import compressed_tensors  # noqa: F401
        except ImportError as error:
            raise ImportError(
                "The AWQ checkpoint needs compressed-tensors: "
                "pip install llmcompressor==0.15.0 transformers==5.21.0"
            ) from error

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    awq = config.precision == "awq4"
    kwargs: dict[str, Any] = {}
    dtype: Any
    if device == "cpu":
        # Half precision is slow or unsupported on CPU, so the CPU path uses
        # 32-bit floats. For AWQ the 4-bit weights are unpacked to the same 16
        # values per group: the outputs match up to rounding (32-bit floats here,
        # 16-bit on a GPU), and the memory saving is lost. This
        # path is for smoke tests and local checks, never for measurements.
        dtype = torch.float32
        if awq:
            from transformers.utils.quantization_config import CompressedTensorsConfig

            kwargs["quantization_config"] = CompressedTensorsConfig(
                run_compressed=False
            )
    elif awq:
        dtype = "auto"
    else:
        dtype = torch.float16

    tokenizer = AutoTokenizer.from_pretrained(source)
    try:
        model = AutoModelForCausalLM.from_pretrained(
            source, dtype=dtype, device_map=device, **kwargs
        )
    except TypeError:  # older transformers name the argument torch_dtype
        model = AutoModelForCausalLM.from_pretrained(
            source, torch_dtype=dtype, device_map=device, **kwargs
        )
    if kwargs:
        from compressed_tensors.quantization import disable_quantization

        model.apply(disable_quantization)
    model.eval()
    return model, tokenizer

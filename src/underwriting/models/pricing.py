# USD per 1,000,000 tokens: (input_rate, output_rate)
MODEL_PRICING_PER_MILLION: dict[str, tuple[float, float]] = {
    "claude-sonnet-5-5": (2.0, 10.0),
    "simulated-model": (0.0, 0.0),
}
DEFAULT_PRICING_PER_MILLION: tuple[float, float] = (2.0, 10.0)


def calculate_cost_usd(model_name: str, input_tokens: int, output_tokens: int) -> float:
    """Compute estimated USD cost from token counts and model pricing rates."""
    if input_tokens < 0 or output_tokens < 0:
        raise ValueError("Token counts must be non-negative")
    in_rate, out_rate = MODEL_PRICING_PER_MILLION.get(model_name, DEFAULT_PRICING_PER_MILLION)
    return (input_tokens * in_rate + output_tokens * out_rate) / 1_000_000.0

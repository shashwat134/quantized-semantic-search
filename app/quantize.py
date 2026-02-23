import numpy as np

def quantize_embeddings(embeddings, precision):
    """
    Quantize embeddings to a specified precision.
    
    Args:
        embeddings: np.ndarray of float32 embeddings
        precision: str, one of "ubinary", "int8"
        
    Returns:
        np.ndarray of quantized embeddings
    """
    if precision == "ubinary":
        # Convert to binary (0 or 1) then pack into bits
        return np.packbits(embeddings > 0, axis=-1)
    elif precision == "int8":
        # Scale and quantize to int8
        # This is a simple linear quantization
        # In a real scenario, you might use a more sophisticated method
        max_val = np.max(np.abs(embeddings))
        if max_val == 0:
            return np.zeros(embeddings.shape, dtype=np.int8)
        return (embeddings / max_val * 127).astype(np.int8)
    else:
        raise ValueError(f"Unsupported precision: {precision}")

def dequantize_int8(embeddings, scale):
    """Simple dequantization for int8 if needed."""
    return embeddings.astype(np.float32) * (scale / 127)

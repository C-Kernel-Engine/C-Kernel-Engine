from typing import Any, Optional
from .nn import Embedding, Linear, Module, RMSNorm, TransformerBlock

def _top_level_modules(model: Module) -> list[Module]:
    modules = [child for _name, child in model.named_children()]
    if not modules:
        raise ValueError('v8 compile expects a container module with ordered child modules')
    return modules


def extract_tiny_lm_contract(model: Module, *, frontend: str = 'v8') -> dict[str, Any]:
    modules = _top_level_modules(model)
    if not isinstance(modules[0], Embedding):
        raise ValueError(f'{frontend} compile currently expects the first top-level module to be ck.nn.Embedding')
    if len(modules) < 4:
        raise ValueError('v8 compile expects at least Embedding -> TransformerBlock -> RMSNorm -> Linear')

    embedding = modules[0]
    lm_head = modules[-1]
    if not isinstance(lm_head, Linear):
        raise ValueError(f'{frontend} compile currently expects the final top-level module to be ck.nn.Linear')

    final_norm: Optional[RMSNorm] = None
    body = modules[1:-1]
    if body and isinstance(body[-1], RMSNorm):
        final_norm = body[-1]
        body = body[:-1]
    if final_norm is None:
        raise ValueError(f'{frontend} compile currently expects a final ck.nn.RMSNorm before the lm_head')
    if not body:
        raise ValueError('v8 compile requires at least one ck.nn.TransformerBlock')
    if any(not isinstance(module, TransformerBlock) for module in body):
        unsupported = [module.__class__.__name__ for module in body if not isinstance(module, TransformerBlock)]
        raise ValueError(
            f'{frontend} compile currently supports only ck.nn.TransformerBlock in the model body; '
            f'found unsupported modules: {unsupported}'
        )

    blocks = list(body)
    reference = blocks[0]
    if embedding.dim != reference.dim:
        raise ValueError('embedding dim must match transformer block dim')
    if final_norm.dim != reference.dim:
        raise ValueError('final RMSNorm dim must match transformer block dim')
    if lm_head.in_features != reference.dim:
        raise ValueError('lm_head input features must match transformer block dim')
    if lm_head.out_features != embedding.vocab:
        raise ValueError('lm_head output features must match embedding vocab size for the current v8 LM path')

    for index, block in enumerate(blocks, start=1):
        if block.dim != reference.dim:
            raise ValueError(f'transformer block {index} has dim={block.dim}, expected {reference.dim}')
        if block.hidden != reference.hidden:
            raise ValueError(f'transformer block {index} has hidden={block.hidden}, expected {reference.hidden}')
        if block.heads != reference.heads:
            raise ValueError(f'transformer block {index} has heads={block.heads}, expected {reference.heads}')
        if block.kv_heads != reference.kv_heads:
            raise ValueError(f'transformer block {index} has kv_heads={block.kv_heads}, expected {reference.kv_heads}')
        if block.context_len != reference.context_len:
            raise ValueError(f'transformer block {index} has context_len={block.context_len}, expected {reference.context_len}')
        if float(block.rope_theta) != float(reference.rope_theta):
            raise ValueError(f'transformer block {index} has rope_theta={block.rope_theta}, expected {reference.rope_theta}')
        if str(block.activation) != str(reference.activation):
            raise ValueError(f'transformer block {index} has activation={block.activation!r}, expected {reference.activation!r}')

    return {
        'embedding': embedding,
        'blocks': blocks,
        'final_norm': final_norm,
        'lm_head': lm_head,
        'dim': reference.dim,
        'hidden': reference.hidden,
        'heads': reference.heads,
        'kv_heads': reference.kv_heads,
        'context_len': reference.context_len,
        'rope_theta': reference.rope_theta,
        'activation': reference.activation,
        'layers': len(blocks),
    }

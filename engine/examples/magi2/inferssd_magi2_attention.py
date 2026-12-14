# SPDX-License-Identifier: Apache-2.0
"""MAGI-2 preview attention with sink logits on desktop Blackwell."""

import torch
import torch.nn.functional as F


def preview_attention(q, k, v, cu_q, cu_k, sinks, softcap):
    # The released preview config disables softcapping. A softcapped score
    # requires a different attention operation and must not use plain SDPA.
    if softcap > 0:
        raise ValueError(
            "The MAGI-2 SDPA path expects the released preview config with softcap disabled"
        )
    if cu_q is None:
        lengths_q, lengths_k = [0, len(q)], [0, len(k)]
    else:
        lengths_q, lengths_k = cu_q.tolist(), cu_k.tolist()
    result = torch.empty_like(q)
    for qa, qb, ka, kb in zip(lengths_q, lengths_q[1:], lengths_k, lengths_k[1:]):
        if qa == qb:
            continue
        keys = k[ka:kb].transpose(0, 1).unsqueeze(0)
        values = v[ka:kb].transpose(0, 1).unsqueeze(0)
        bias = None
        if sinks is not None:
            # All sink values are zero. One zero key/value with a per-head
            # logsumexp bias gives exactly their combined softmax denominator.
            zero = k.new_zeros((1, k.size(1), 1, k.size(2)))
            keys = torch.cat((keys, zero), dim=2)
            values = torch.cat((values, zero), dim=2)
            bias = torch.zeros(
                (1, q.size(1), 1, keys.size(2)), device=q.device, dtype=q.dtype
            )
            bias[0, :, 0, -1] = sinks.float().logsumexp(0)
        for start in range(qa, qb, 128):
            stop = min(start + 128, qb)
            queries = q[start:stop].transpose(0, 1).unsqueeze(0)
            out = F.scaled_dot_product_attention(
                queries, keys, values, attn_mask=bias, enable_gqa=q.size(1) != k.size(1)
            )
            result[start:stop] = out[0].transpose(0, 1)
    return result

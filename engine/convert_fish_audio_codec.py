"""Fish DAC conversions from llama.cpp b12900 (441d04598)."""
from pathlib import Path
from typing import Iterable

import torch
from torch import Tensor


def _fish_tensor_name(name: str, bid: int | None = None, suffix: str = ".weight") -> str:
    return name.format(bid=bid) + suffix


def load_codec(dir_model: Path) -> dict[str, Tensor]:
    sd = torch.load(dir_model / "codec.pth", map_location="cpu", mmap=True, weights_only=True)
    return sd.get("state_dict", sd)


def fold_conv(sd: dict[str, Tensor], prefix: str) -> Tensor:
    # fold weight norm
    if prefix + ".conv.weight" in sd:
        return sd[prefix + ".conv.weight"].float()
    g = sd[prefix + ".conv.parametrizations.weight.original0"].float()
    v = sd[prefix + ".conv.parametrizations.weight.original1"].float()
    return g * v / v.norm(dim=(1, 2), keepdim=True)


def fold_wn(g: Tensor, v: Tensor) -> Tensor:
    # fold old-style weight norm of a 1x1 conv, returns [out, in]
    return (g.float() * v.float() / v.float().norm(dim=(1, 2), keepdim=True)).squeeze(-1)


def fold_snake(alpha: Tensor) -> tuple[Tensor, Tensor]:
    alpha = alpha.float().flatten()
    return alpha, 1.0 / (alpha + 1e-9)


# codec encoder strides (encoder_rates of the codec config), the quantizer then downsamples 2x2
_CODEC_ENC_STRIDES = (2, 4, 8, 8)

# codec encoder transformers, both 1024 wide with 16 heads of 64
# generic audio layers a.blk.0..3: last encoder block, a.blk.4..11: quantizer pre_module
_N_ENC_TFM_LAYERS = 4
_N_PRE_TFM_LAYERS = 8
_CODEC_HEAD_DIM = 64


def _neox_rows(w: Tensor, head_dim: int) -> Tensor:
    # checkpoint uses interleaved RoPE, reorder the rows of each head so NEOX RoPE gives the same result
    order = torch.cat([torch.arange(0, head_dim, 2), torch.arange(1, head_dim, 2)])
    return w.reshape(-1, head_dim, *w.shape[1:])[:, order].reshape(w.shape)


def codec_encoder_tensors(sd: dict[str, Tensor], num_codebooks: int) -> Iterable[tuple[str, Tensor]]:
    def get(name: str) -> Tensor:
        return sd[name].float()

    def tn(tensor: str, bid: int | None = None, xid: int | None = None) -> str:
        return tensor.format(bid=bid, xid=xid)

    def fmt(tensor: str, bid: int | None = None, suffix: str = ".weight") -> str:
        return tn(tensor, bid) + suffix

    def conv_wb(tensor: str, prefix: str, bid: int | None = None, xid: int | None = None, stride: int = 1):
        # taps-major [K / stride, OC, stride * IC], see conv() in tools/mtmd/models/fish-s2-spkenc.cpp
        w = fold_conv(sd, prefix)
        n_out, n_in, k = w.shape
        w = w.reshape(n_out, n_in, k // stride, stride).permute(2, 0, 3, 1).reshape(k // stride, n_out, stride * n_in)
        yield (tn(tensor, bid, xid) + ".weight", w)
        yield (tn(tensor, bid, xid) + ".bias", get(prefix + ".conv.bias"))

    def snake_ab(tensor: str, name: str, bid: int | None = None, xid: int | None = None):
        a, b = fold_snake(get(name))
        yield (tn(tensor, bid, xid) + ".alpha", a)
        yield (tn(tensor, bid, xid) + ".beta", b)

    def tfm_layers(prefix: str, n_layer: int, offset: int):
        for il in range(n_layer):
            p = f"{prefix}layers.{il}."
            bid = offset + il
            wq, wk, wv = get(p + "attention.wqkv.weight").chunk(3, dim=0)
            yield (fmt('a.blk.{bid}.attn_q',       bid), _neox_rows(wq, _CODEC_HEAD_DIM))
            yield (fmt('a.blk.{bid}.attn_k',       bid), _neox_rows(wk, _CODEC_HEAD_DIM))
            yield (fmt('a.blk.{bid}.attn_v',       bid), wv)
            yield (fmt('a.blk.{bid}.attn_out',       bid), get(p + "attention.wo.weight"))
            yield (fmt('a.blk.{bid}.ln1',   bid), get(p + "attention_norm.weight"))
            yield (fmt('a.blk.{bid}.ls1',   bid), get(p + "attention_layer_scale.gamma"))
            yield (fmt('a.blk.{bid}.ln2',  bid), get(p + "ffn_norm.weight"))
            yield (fmt('a.blk.{bid}.ffn_gate',     bid), get(p + "feed_forward.w1.weight"))
            yield (fmt('a.blk.{bid}.ffn_up',       bid), get(p + "feed_forward.w3.weight"))
            yield (fmt('a.blk.{bid}.ffn_down',     bid), get(p + "feed_forward.w2.weight"))
            yield (fmt('a.blk.{bid}.ls2', bid), get(p + "ffn_layer_scale.gamma"))

    # encoder: entry conv, 4x (3 residual units, Snake, strided conv), Snake, post conv
    e = "encoder.block."
    yield from conv_wb('a.codec.enc.entry', e + "0")
    for bid, stride in enumerate(_CODEC_ENC_STRIDES):
        p = f"{e}{bid + 1}.block."
        for xid in range(3):
            r = f"{p}{xid}.block."
            yield from snake_ab('a.codec.enc.blk.{bid}.res.{xid}.act1', r + "0.alpha", bid, xid)
            yield from conv_wb('a.codec.enc.blk.{bid}.res.{xid}.conv1', r + "1", bid, xid)
            yield from snake_ab('a.codec.enc.blk.{bid}.res.{xid}.act2', r + "2.alpha", bid, xid)
            yield from conv_wb('a.codec.enc.blk.{bid}.res.{xid}.conv2', r + "3", bid, xid)
        yield from snake_ab('a.codec.enc.blk.{bid}.snake', p + "3.alpha", bid)
        yield from conv_wb('a.codec.enc.blk.{bid}.conv', p + "4", bid, stride=stride)
    # the last block ends with a windowed transformer
    yield from tfm_layers(f"{e}4.block.5.", _N_ENC_TFM_LAYERS, 0)
    yield (fmt('a.post_ln'), get(f"{e}4.block.5.norm.weight"))
    yield from snake_ab('a.codec.enc.post_snake', e + "5.alpha")
    yield from conv_wb('a.codec.enc.post_conv', e + "6")

    # quantizer: 2x (strided conv + ConvNeXt), windowed transformer, then semantic + residual VQ
    q = "quantizer."
    for bid in range(2):
        p = f"{q}downsample.{bid}."
        yield from conv_wb('a.codec.down.blk.{bid}.conv', p + "0", bid, stride=2)
        # depthwise: one [C] row per tap
        yield (tn('a.codec.down.blk.{bid}.dwconv', bid) + ".weight", fold_conv(sd, p + "1.dwconv").squeeze(1).T.contiguous())
        yield (tn('a.codec.down.blk.{bid}.dwconv', bid) + ".bias", get(p + "1.dwconv.conv.bias"))
        for key, tensor in (("norm", 'a.codec.down.blk.{bid}.norm'), ("pwconv1", 'a.codec.down.blk.{bid}.pw1'), ("pwconv2", 'a.codec.down.blk.{bid}.pw2')):
            yield (tn(tensor, bid) + ".weight", get(f"{p}1.{key}.weight"))
            yield (tn(tensor, bid) + ".bias", get(f"{p}1.{key}.bias"))
        yield (tn('a.codec.down.blk.{bid}.gamma', bid), get(p + "1.gamma"))
    yield from tfm_layers(q + "pre_module.", _N_PRE_TFM_LAYERS, _N_ENC_TFM_LAYERS)
    yield (fmt('a.codec.pre_norm'), get(q + "pre_module.norm.weight"))

    # nearest codebook entry by cosine similarity, see VectorQuantize.decode_latents()
    def vq(prefix: str) -> tuple[Tensor, Tensor, Tensor]:
        w = fold_wn(sd[prefix + ".in_proj.weight_g"], sd[prefix + ".in_proj.weight_v"])
        cb = torch.nn.functional.normalize(get(prefix + ".codebook.weight"), dim=-1)
        return w, get(prefix + ".in_proj.bias"), cb

    w, b, cb = vq(q + "semantic_quantizer.quantizers.0")
    yield (fmt('a.codec.vq.first.in_proj', suffix=".weight"), w)
    yield (fmt('a.codec.vq.first.in_proj', suffix=".bias"), b)
    yield (fmt('a.codec.vq.first.codebook'), cb)
    n_rest = num_codebooks - 1
    rest = [vq(f"{q}quantizer.quantizers.{i}") for i in range(n_rest)]
    yield (fmt('a.codec.vq.rest.in_proj', suffix=".weight"), torch.stack([r[0] for r in rest]))
    yield (fmt('a.codec.vq.rest.in_proj', suffix=".bias"), torch.stack([r[1] for r in rest]))
    yield (fmt('a.codec.vq.rest.codebook'), torch.stack([r[2] for r in rest]))


def fish_codec_tensors(dir_model: Path, num_codebooks: int, include_encoder: bool) -> Iterable[tuple[str, Tensor]]:
    # Fish DAC decoder, then the shared codec encoder for voice cloning
    sd = load_codec(dir_model)

    def get(name: str) -> Tensor:
        return sd[name].float()

    def conv(prefix: str) -> Tensor:
        return fold_conv(sd, prefix)

    def quant_table(prefix: str) -> Tensor:
        # fold out_proj into the codebook, so decoding is a row lookup
        w = fold_wn(sd[prefix + ".out_proj.weight_g"], sd[prefix + ".out_proj.weight_v"])
        return get(prefix + ".codebook.weight") @ w.T + get(prefix + ".out_proj.bias")

    q = "quantizer."
    yield (_fish_tensor_name('a.gen.wav.quant.first.codebook'), quant_table(q + "semantic_quantizer.quantizers.0"))
    n_rest = sum(1 for k in sd if k.startswith(q + "quantizer.quantizers.") and k.endswith(".codebook.weight"))
    if n_rest != num_codebooks - 1:
        raise ValueError("Fish codec codebook count does not match its predictor")
    yield (_fish_tensor_name('a.gen.wav.quant.rest.codebook'),
           torch.stack([quant_table(f"{q}quantizer.quantizers.{i}") for i in range(n_rest)]))

    # post_module uses interleaved RoPE, permute q/k rows so NEOX RoPE gives the same result
    tfm = q + "post_module."
    n_head, d_head = 16, 64
    order = torch.cat([torch.arange(0, d_head, 2), torch.arange(1, d_head, 2)])

    def neox_rows(w: Tensor) -> Tensor:
        return w.reshape(n_head, d_head, -1)[:, order].reshape(w.shape)

    n_tfm = sum(1 for k in sd if k.startswith(tfm + "layers.") and k.endswith(".ffn_norm.weight"))
    for il in range(n_tfm):
        p = f"{tfm}layers.{il}."
        wq, wk, wv = get(p + "attention.wqkv.weight").chunk(3, dim=0)
        yield (_fish_tensor_name('a.gen.wav.tfm.blk.{bid}.attn_q', il), neox_rows(wq))
        yield (_fish_tensor_name('a.gen.wav.tfm.blk.{bid}.attn_k', il), neox_rows(wk))
        yield (_fish_tensor_name('a.gen.wav.tfm.blk.{bid}.attn_v', il), wv)
        yield (_fish_tensor_name('a.gen.wav.tfm.blk.{bid}.attn_out', il), get(p + "attention.wo.weight"))
        yield (_fish_tensor_name('a.gen.wav.tfm.blk.{bid}.ln1', il), get(p + "attention_norm.weight"))
        yield (_fish_tensor_name('a.gen.wav.tfm.blk.{bid}.ls1', il), get(p + "attention_layer_scale.gamma"))
        yield (_fish_tensor_name('a.gen.wav.tfm.blk.{bid}.ln2', il), get(p + "ffn_norm.weight"))
        yield (_fish_tensor_name('a.gen.wav.tfm.blk.{bid}.ffn_gate', il), get(p + "feed_forward.w1.weight"))
        yield (_fish_tensor_name('a.gen.wav.tfm.blk.{bid}.ffn_up', il), get(p + "feed_forward.w3.weight"))
        yield (_fish_tensor_name('a.gen.wav.tfm.blk.{bid}.ffn_down', il), get(p + "feed_forward.w2.weight"))
        yield (_fish_tensor_name('a.gen.wav.tfm.blk.{bid}.ls2', il), get(p + "ffn_layer_scale.gamma"))
    yield (_fish_tensor_name('a.gen.wav.tfm.output_norm'), get(tfm + "norm.weight"))

    # upsample: 2x (ConvTranspose1d + ConvNeXt)
    for il in range(2):
        p = f"{q}upsample.{il}."
        yield (_fish_tensor_name('a.gen.wav.up.blk.{bid}.conv', il, suffix=".weight"), conv(p + "0"))
        yield (_fish_tensor_name('a.gen.wav.up.blk.{bid}.conv', il, suffix=".bias"), get(p + "0.conv.bias"))
        yield (_fish_tensor_name('a.gen.wav.up.blk.{bid}.dwconv', il, suffix=".weight"), conv(p + "1.dwconv"))
        yield (_fish_tensor_name('a.gen.wav.up.blk.{bid}.dwconv', il, suffix=".bias"), get(p + "1.dwconv.conv.bias"))
        for key, tensor in (("norm", 'a.gen.wav.up.blk.{bid}.norm'), ("pwconv1", 'a.gen.wav.up.blk.{bid}.pw1'), ("pwconv2", 'a.gen.wav.up.blk.{bid}.pw2')):
            yield (_fish_tensor_name(tensor, il, suffix=".weight"), get(f"{p}1.{key}.weight"))
            yield (_fish_tensor_name(tensor, il, suffix=".bias"), get(f"{p}1.{key}.bias"))
        yield (_fish_tensor_name('a.gen.wav.up.blk.{bid}.gamma', il, suffix=""), get(p + "1.gamma"))

    # DAC: entry conv, 4x (Snake, ConvTranspose1d, 3 residual units), Snake, post conv
    d = "decoder.model."
    yield (_fish_tensor_name('a.gen.wav.dac.entry', suffix=".weight"), conv(d + "0"))
    yield (_fish_tensor_name('a.gen.wav.dac.entry', suffix=".bias"), get(d + "0.conv.bias"))
    for bid in range(4):
        p = f"{d}{bid + 1}.block."
        a, b = fold_snake(get(p + "0.alpha"))
        yield (_fish_tensor_name('a.gen.wav.dac.blk.{bid}.snake', bid, suffix=".alpha"), a)
        yield (_fish_tensor_name('a.gen.wav.dac.blk.{bid}.snake', bid, suffix=".beta"), b)
        yield (_fish_tensor_name('a.gen.wav.dac.blk.{bid}.conv', bid, suffix=".weight"), conv(p + "1"))
        yield (_fish_tensor_name('a.gen.wav.dac.blk.{bid}.conv', bid, suffix=".bias"), get(p + "1.conv.bias"))
        for xid in range(3):
            r = f"{p}{xid + 2}.block."
            for act, tensor in (("0", 'a.gen.wav.dac.blk.{bid}.res.{xid}.act1'), ("2", 'a.gen.wav.dac.blk.{bid}.res.{xid}.act2')):
                a, b = fold_snake(get(r + act + ".alpha"))
                name = tensor.format(bid=bid, xid=xid)
                yield (name + ".alpha", a)
                yield (name + ".beta", b)
            for cv, tensor in (("1", 'a.gen.wav.dac.blk.{bid}.res.{xid}.conv1'), ("3", 'a.gen.wav.dac.blk.{bid}.res.{xid}.conv2')):
                name = tensor.format(bid=bid, xid=xid)
                yield (name + ".weight", conv(r + cv))
                yield (name + ".bias", get(r + cv + ".conv.bias"))
    a, b = fold_snake(get(d + "5.alpha"))
    yield (_fish_tensor_name('a.gen.wav.dac.post_snake', suffix=".alpha"), a)
    yield (_fish_tensor_name('a.gen.wav.dac.post_snake', suffix=".beta"), b)
    yield (_fish_tensor_name('a.gen.wav.dac.post_conv', suffix=".weight"), conv(d + "6"))
    yield (_fish_tensor_name('a.gen.wav.dac.post_conv', suffix=".bias"), get(d + "6.conv.bias"))

    if include_encoder:
        yield from codec_encoder_tensors(sd, num_codebooks)

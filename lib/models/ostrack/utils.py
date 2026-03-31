import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def combine_tokens(template_tokens, search_tokens, mode='direct', return_res=False):
    # [B, HW, C]
    len_t = template_tokens.shape[1]
    len_s = search_tokens.shape[1]

    if mode == 'direct':
        merged_feature = torch.cat((template_tokens, search_tokens), dim=1)
    elif mode == 'template_central':
        central_pivot = len_s // 2
        first_half = search_tokens[:, :central_pivot, :]
        second_half = search_tokens[:, central_pivot:, :]
        merged_feature = torch.cat((first_half, template_tokens, second_half), dim=1)
    elif mode == 'partition':
        feat_size_s = int(math.sqrt(len_s))
        feat_size_t = int(math.sqrt(len_t))
        window_size = math.ceil(feat_size_t / 2.)
        # pad feature maps to multiples of window size
        B, _, C = template_tokens.shape
        H = W = feat_size_t
        template_tokens = template_tokens.view(B, H, W, C)
        pad_l = pad_b = pad_r = 0
        # pad_r = (window_size - W % window_size) % window_size
        pad_t = (window_size - H % window_size) % window_size
        template_tokens = F.pad(template_tokens, (0, 0, pad_l, pad_r, pad_t, pad_b))
        _, Hp, Wp, _ = template_tokens.shape
        template_tokens = template_tokens.view(B, Hp // window_size, window_size, W, C)
        template_tokens = torch.cat([template_tokens[:, 0, ...], template_tokens[:, 1, ...]], dim=2)
        _, Hc, Wc, _ = template_tokens.shape
        template_tokens = template_tokens.view(B, -1, C)
        merged_feature = torch.cat([template_tokens, search_tokens], dim=1)

        # calculate new h and w, which may be useful for SwinT or others
        merged_h, merged_w = feat_size_s + Hc, feat_size_s
        if return_res:
            return merged_feature, merged_h, merged_w

    else:
        raise NotImplementedError

    return merged_feature


def recover_tokens(merged_tokens, len_template_token, len_search_token, mode='direct'):
    if mode == 'direct':
        recovered_tokens = merged_tokens
    elif mode == 'template_central':
        central_pivot = len_search_token // 2
        len_remain = len_search_token - central_pivot
        len_half_and_t = central_pivot + len_template_token

        first_half = merged_tokens[:, :central_pivot, :]
        second_half = merged_tokens[:, -len_remain:, :]
        template_tokens = merged_tokens[:, central_pivot:len_half_and_t, :]

        recovered_tokens = torch.cat((template_tokens, first_half, second_half), dim=1)
    elif mode == 'partition':
        recovered_tokens = merged_tokens
    else:
        raise NotImplementedError

    return recovered_tokens


def window_partition(x, window_size: int):
    """
    Args:
        x: (B, H, W, C)
        window_size (int): window size

    Returns:
        windows: (num_windows*B, window_size, window_size, C)
    """
    B, H, W, C = x.shape
    x = x.view(B, H // window_size, window_size, W // window_size, window_size, C)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, C)
    return windows


def window_reverse(windows, window_size: int, H: int, W: int):
    """
    Args:
        windows: (num_windows*B, window_size, window_size, C)
        window_size (int): Window size
        H (int): Height of image
        W (int): Width of image

    Returns:
        x: (B, H, W, C)
    """
    B = int(windows.shape[0] / (H * W / window_size / window_size))
    x = windows.view(B, H // window_size, W // window_size, window_size, window_size, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)
    return x


def token2feature(tokens):
    """
    add token transfer to feature
    - N = 16 * 16 = 256
    - H = W = 16
    Args:
        tokens: torch.Size([B, N, C])

    Returns:
        features: torch.Size([B, C, H, W])
    """
    B, L, D = tokens.shape
    H = W = int(L ** 0.5)
    x = tokens.permute(0, 2, 1).view(B, D, W, H).contiguous()
    return x


def feature2token(x):
    """
    feature2token
    Args:
        x:

    Returns:

    """
    B, C, W, H = x.shape
    L = W * H
    tokens = x.view(B, C, L).permute(0, 2, 1).contiguous()
    return tokens


def mask_token(z, x, ratio=0.8):
    """
    Args:
        z: template, (B, 64, 768)
        x: search, (B, 256, 768)
        ratio: 0.8

    Returns:
        masked_z: template, (B, 64*ratio, 768)
        masked_x: search, (B, 256*ratio, 768)
    """
    b, nz, c = z.shape
    b, nx, c = x.shape

    lenz_out = int(nz * ratio)
    lenx_out = int(nx * ratio)

    # Generate random masks
    mask_nz = torch.rand(b, nz, device=z.device) > 0.4
    mask_nx = torch.rand(b, nx, device=z.device) > 0.4

    # Sort masks to get indices for selection
    mask_nz_idx = mask_nz.float().sort(1, descending=True)[1]
    mask_nx_idx = mask_nx.float().sort(1, descending=True)[1]

    # Select masked features
    masked_z = torch.gather(z, 1, mask_nz_idx[:, :lenz_out, None].expand(-1, -1, c))
    masked_x = torch.gather(x, 1, mask_nx_idx[:, :lenx_out, None].expand(-1, -1, c))

    return masked_z, masked_x, {
        'x0': mask_nx_idx[:, lenx_out:],
        'x1': mask_nx_idx[:, :lenx_out],
        'z0': mask_nz_idx[:, lenz_out:],
        'z1': mask_nz_idx[:, :lenz_out]
    }


def rearrange_token(x_mask, token_idx, lens_z, lens_x, ratio=0.8):
    """
    Args:
        x_mask: concatenated masked tokens
        token_idx: dictionary of sorting indices
        lens_z: original template length (64)
        lens_x: original search length (256)
        ratio:
    """
    b, _, c = x_mask.shape

    z_len = int(lens_z * ratio)
    x_len = int(lens_x * ratio)

    # Split the masked tokens based on the original lengths
    z_mask = x_mask[:, :z_len, :]
    x_mask = x_mask[:, z_len:, :]

    # Pad and recover template (z) tokens
    z_pad = torch.zeros([b, token_idx['z0'].shape[1], c], device=x_mask.device)
    z_padded = torch.cat([z_mask, z_pad], dim=1)
    z_index = torch.cat([token_idx['z1'], token_idx['z0']], dim=1)
    z_recovered = torch.zeros([b, lens_z, c], device=x_mask.device).scatter_(
        dim=1,
        index=z_index.unsqueeze(-1).expand(-1, -1, c).to(torch.int64),
        src=z_padded
    )

    # Pad and recover search (x) tokens
    x_pad = torch.zeros([b, token_idx['x0'].shape[1], c], device=x_mask.device)
    x_padded = torch.cat([x_mask, x_pad], dim=1)
    x_index = torch.cat([token_idx['x1'], token_idx['x0']], dim=1)
    x_recovered = torch.zeros([b, lens_x, c], device=x_mask.device).scatter_(
        dim=1,
        index=x_index.unsqueeze(-1).expand(-1, -1, c).to(torch.int64),
        src=x_padded
    )

    return torch.cat([z_recovered, x_recovered], dim=1)


def apply_mask(rgb, ratio=0.3):
    mask_rgb = ratio
    with torch.no_grad():
        rgb_prob = torch.rand(rgb.shape[:-1], device=rgb.device).unsqueeze(-1).repeat(1, 1, rgb.shape[-1])
    rgb_mask = rgb_prob < mask_rgb
    masked_rgb = rgb.clone()
    masked_rgb[rgb_mask] = 0.0
    return masked_rgb


def mask_tokens(z, x, ratio=0.8):
    """
    在 position embedding 后使用
    z: template tokens
    x: search tokens
    """
    b, nz, c = z.shape
    b, nx, c = x.shape
    lenz_out = int(nz * ratio)
    lenx_out = int(nx * ratio)

    mask_nz = torch.rand(b, nz).float()
    mask_nx = torch.rand(b, nx).float()
    mask_nz = mask_nz > 0.4
    mask_nx = mask_nx > 0.4

    mask_nz_idx = mask_nz.float().sort(1, descending=True)[-1].to(device=z.device)
    mask_nx_idx = mask_nx.float().sort(1, descending=True)[-1].to(device=x.device)

    masked_z = torch.gather(z, 1, mask_nz_idx[:, :lenz_out, None].repeat([1, 1, c]))
    masked_x = torch.gather(x, 1, mask_nx_idx[:, :lenx_out, None].repeat([1, 1, c]))

    return (
        masked_z,
        masked_x,
        {
            "z1": mask_nz_idx[:, :lenz_out],
            "z0": mask_nz_idx[:, lenz_out:],
            "x1": mask_nx_idx[:, :lenx_out],
            "x0": mask_nx_idx[:, lenx_out:],
        },
    )


if __name__ == "__main__":
    z = torch.randn(4, 64, 768, requires_grad=True)
    x = torch.randn(4, 256, 768, requires_grad=True)
    B, _, C = x.shape
    z, x, token_idx = mask_tokens(z, x, ratio=0.9)
    x = torch.cat((z, x), dim=1)

    idx1_z = token_idx["z1"]
    idx0_z = token_idx["z0"]
    z_1 = x[:, :idx1_z.shape[1], :]
    x_1 = x[:, idx1_z.shape[1]:, :]
    # recover template
    pruned_lens_z = idx0_z.shape[1]
    pad_z = torch.zeros([B, pruned_lens_z, x.shape[2]], device=x.device)
    z_1 = torch.cat([z_1, pad_z], dim=1)
    index_all_z = torch.cat([idx1_z, idx0_z], dim=1)
    z_1 = torch.zeros_like(z_1).scatter_(dim=1, index=index_all_z.unsqueeze(-1).expand(B, -1, C).to(torch.int64), src=z_1)

    idx1_x = token_idx["x1"]
    idx0_x = token_idx["x0"]
    # recover search
    pruned_lens_x = idx0_x.shape[1]
    pad_x = torch.zeros([B, pruned_lens_x, x.shape[2]], device=x.device)
    x_1 = torch.cat([x_1, pad_x], dim=1)
    index_all_x = torch.cat([idx1_x, idx0_x], dim=1)
    x_1 = torch.zeros_like(x_1).scatter_(dim=1, index=index_all_x.unsqueeze(-1).expand(B, -1, C).to(torch.int64), src=x_1)
    x = torch.cat([z_1, x_1], dim=1)
    
    print(f'x.shape: {x.shape}')


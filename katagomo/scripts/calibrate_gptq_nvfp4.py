import argparse, struct, time
import numpy as np
import torch
import torch.nn.functional as F

FP4_VALS = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)

def quant_fp4_mag_idx(x_abs: torch.Tensor, fp4_vals: torch.Tensor):
    # Nearest neighbor with round-to-even ties matching CUDA __nv_cvt_float2_to_fp4x2 (cudaRoundNearest)
    # Midpoints between [0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]:
    # [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0]
    # Note: exact ties at midpoints round to even code (0, 2, 4, 6)!
    x = x_abs.clamp(0.0, 6.0)
    idx = torch.zeros_like(x, dtype=torch.uint8)
    idx = torch.where(x >  0.25, torch.tensor(1, dtype=torch.uint8, device=x.device), idx)
    idx = torch.where(x >= 0.75, torch.tensor(2, dtype=torch.uint8, device=x.device), idx)
    idx = torch.where(x >  1.25, torch.tensor(3, dtype=torch.uint8, device=x.device), idx)
    idx = torch.where(x >= 1.75, torch.tensor(4, dtype=torch.uint8, device=x.device), idx)
    idx = torch.where(x >  2.50, torch.tensor(5, dtype=torch.uint8, device=x.device), idx)
    idx = torch.where(x >= 3.50, torch.tensor(6, dtype=torch.uint8, device=x.device), idx)
    idx = torch.where(x >  5.00, torch.tensor(7, dtype=torch.uint8, device=x.device), idx)
    return idx

def float_to_fp4_code_and_val(x: torch.Tensor, fp4_vals: torch.Tensor):
    sign = (x < 0).to(torch.uint8) << 3
    idx = quant_fp4_mag_idx(x.abs(), fp4_vals)
    code = sign | idx
    val = fp4_vals[idx.long()]
    val = torch.where(x < 0, -val, val)
    return code, val

def swz_scale_off_np(N: int, K: int):
    # Vectorized swz_scale_off table of shape [N, K//16]
    K_blk = K // 16
    K_sb = K // 64
    rows = np.arange(N, dtype=np.int64)[:, None]
    kbs = np.arange(K_blk, dtype=np.int64)[None, :]
    r_tile = rows >> 7
    r_in = rows & 127
    r_grp = r_in >> 5
    r_loc = r_in & 31
    k_tile = kbs >> 2
    k_in = kbs & 3
    return (r_tile * K_sb + k_tile) * 512 + (r_loc * 4 + r_grp) * 4 + k_in

def pack_nvfp4_codes(codes: torch.Tensor, bs_u8: torch.Tensor):
    # codes: [N, K] uint8 (0..15), bs_u8: [N, K//16] uint8
    N, K = codes.shape
    c_np = codes.cpu().numpy()
    w_packed = (c_np[:, 0::2] & 0x0F) | ((c_np[:, 1::2] & 0x0F) << 4)
    w_packed = np.ascontiguousarray(w_packed, dtype=np.uint8)

    s_np = bs_u8.cpu().numpy()
    s_bytes = (N // 128) * (K // 64) * 512
    s_swz = np.zeros(s_bytes, dtype=np.uint8)
    offs = swz_scale_off_np(N, K)
    s_swz[offs] = s_np
    return w_packed, s_swz

def quant_nvfp4_rtn(W: torch.Tensor, fp4_vals: torch.Tensor):
    # Exact match to packWeightNvfp4RtnKernel
    N, K = W.shape
    amax_all = max(W.abs().max().item(), 1e-12)
    gW = amax_all / (6.0 * 448.0)
    inv_gW = 1.0 / gW
    inv_gW_div6 = inv_gW / 6.0

    W_blk = W.view(N, K // 16, 16)
    amax = W_blk.abs().amax(dim=-1)
    bs_f = (amax * inv_gW_div6).clamp(1.0 / 512.0, 448.0)
    bs_fp8 = bs_f.to(torch.float8_e4m3fn)
    bs_u8 = bs_fp8.view(torch.uint8)
    bs_q = bs_fp8.to(torch.float32)
    inv_eff = (inv_gW / bs_q.clamp(min=1e-7)).unsqueeze(-1)
    codes, vals = float_to_fp4_code_and_val(W_blk * inv_eff, fp4_vals)
    W_deq = (vals * (gW * bs_q.unsqueeze(-1))).view(N, K)
    return gW, codes.view(N, K), bs_u8, W_deq

def quant_nvfp4_gptq(W: torch.Tensor, H: torch.Tensor, fp4_vals: torch.Tensor,
                     damp_frac: float = 0.01, block_order: bool = True, scale_search: bool = True):
    # W: [N, K] float32, H: [K, K] float32 (= 2/T X^T X)
    device = W.device
    N, K = W.shape
    n_blk = K // 16

    W_work = W.clone().float()
    H_work = H.clone().float()
    dead = torch.diag(H_work) == 0
    H_work[dead, dead] = 1.0
    W_work[:, dead] = 0.0

    if block_order:
        blk_imp = torch.diag(H_work).view(n_blk, 16).sum(dim=-1)
        blk_perm = torch.argsort(blk_imp, descending=True)
        col_perm = (blk_perm.unsqueeze(-1) * 16 + torch.arange(16, device=device)).reshape(-1)
        W_work = W_work[:, col_perm]
        H_work = H_work[col_perm][:, col_perm]
    else:
        blk_perm = None

    damp = damp_frac * torch.mean(torch.diag(H_work))
    diag_idx = torch.arange(K, device=device)
    H_work[diag_idx, diag_idx] += damp

    # Cholesky inverse (float64 for numerical stability)
    H64 = H_work.double()
    L = torch.linalg.cholesky(H64)
    H_inv = torch.cholesky_inverse(L)
    H_inv = torch.linalg.cholesky(H_inv, upper=True).float()

    # Global scale gW: give 15% headroom above initial max(|W|) since GPTQ updates can slightly grow later blocks
    amax_all = max(W_work.abs().max().item() * 1.15, 1e-12)
    gW = amax_all / (6.0 * 448.0)
    inv_gW = 1.0 / gW
    inv_gW_div6 = inv_gW / 6.0

    codes_all = torch.zeros((N, K), dtype=torch.uint8, device=device)
    bs_u8_all = torch.zeros((N, n_blk), dtype=torch.uint8, device=device)
    W_deq_all = torch.zeros((N, K), dtype=torch.float32, device=device)

    mults = [0.70, 0.76, 0.82, 0.88, 0.94, 1.00, 1.06] if scale_search else [1.00]

    for b in range(n_blk):
        c0 = b * 16
        c1 = c0 + 16
        Wb = W_work[:, c0:c1].clone()   # [N, 16]
        Hinv_bb = H_inv[c0:c1, c0:c1]   # [16, 16] upper triangular

        # Find best FP8 E4M3 scale per row for this 16-col block minimizing Hessian-weighted error
        amax_b = Wb.abs().amax(dim=-1)  # [N]
        best_err = torch.full((N,), float("inf"), device=device)
        best_bs_u8 = torch.zeros((N,), dtype=torch.uint8, device=device)
        best_bs_q = torch.ones((N,), dtype=torch.float32, device=device)

        # Diagonal weights for fast scale selection
        h_diag_b = torch.diag(H_work[c0:c1, c0:c1]).unsqueeze(0)  # [1, 16]
        for mult in mults:
            bs_f = (amax_b * mult * inv_gW_div6).clamp(1.0 / 512.0, 448.0)
            bs_fp8 = bs_f.to(torch.float8_e4m3fn)
            bs_q = bs_fp8.to(torch.float32)
            inv_eff = (inv_gW / bs_q.clamp(min=1e-7)).unsqueeze(-1)
            _, vals = float_to_fp4_code_and_val(Wb * inv_eff, fp4_vals)
            q_val = vals * (gW * bs_q.unsqueeze(-1))
            err = ((Wb - q_val).pow(2) * h_diag_b).sum(dim=-1)
            better = err < best_err
            best_err = torch.where(better, err, best_err)
            best_bs_u8 = torch.where(better, bs_fp8.view(torch.uint8), best_bs_u8)
            best_bs_q = torch.where(better, bs_q, best_bs_q)

        bs_u8_all[:, b] = best_bs_u8
        eff_scale = gW * best_bs_q            # [N]
        inv_eff = inv_gW / best_bs_q.clamp(min=1e-7)  # [N]

        Err_b = torch.zeros_like(Wb)
        for j in range(16):
            wj = Wb[:, j]
            cj, vj = float_to_fp4_code_and_val(wj * inv_eff, fp4_vals)
            qj = vj * eff_scale
            codes_all[:, c0 + j] = cj
            W_deq_all[:, c0 + j] = qj
            d = Hinv_bb[j, j]
            err_j = (wj - qj) / d
            Err_b[:, j] = err_j
            if j + 1 < 16:
                Wb[:, j+1:] -= err_j.unsqueeze(-1) * Hinv_bb[j, j+1:].unsqueeze(0)

        if c1 < K:
            W_work[:, c1:] -= Err_b @ H_inv[c0:c1, c1:]

    if block_order:
        inv_blk = torch.argsort(blk_perm)
        inv_col = (inv_blk.unsqueeze(-1) * 16 + torch.arange(16, device=device)).reshape(-1)
        codes_all = codes_all[:, inv_col]
        bs_u8_all = bs_u8_all[:, inv_blk]
        W_deq_all = W_deq_all[:, inv_col]

    return gW, codes_all, bs_u8_all, W_deq_all

def quant_act_nvfp4_sim(x: torch.Tensor, inv_gA: float, fp4_vals: torch.Tensor):
    orig = x.shape
    xb = x.reshape(-1, 16)
    amax = xb.abs().amax(dim=-1)
    bs_f = (amax * (inv_gA / 6.0)).clamp(1.0 / 512.0, 448.0)
    bs_fp8 = bs_f.to(torch.float8_e4m3fn)
    bs_q = bs_fp8.to(torch.float32)
    inv_eff = (inv_gA / bs_q.clamp(min=1e-7)).unsqueeze(-1)
    _, vals = float_to_fp4_code_and_val(xb * inv_eff, fp4_vals)
    return (vals * (bs_q / inv_gA).unsqueeze(-1)).reshape(orig)

def apply_rope(x, cos, sin):
    x0, x1 = x[..., 0::2], x[..., 1::2]
    c, s = cos.unsqueeze(0), sin.unsqueeze(0)
    return torch.stack([x0 * c - x1 * s, x0 * s + x1 * c], dim=-1).flatten(-2)

def rmsnorm(x, gamma, eps):
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps) * gamma

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="/tmp/b24_weights.npz")
    ap.add_argument("--cal", default="/tmp/real_cal_512.npz")
    ap.add_argument("--out", required=True)
    ap.add_argument("--method", choices=["rtn", "gptq"], default="gptq")
    ap.add_argument("--seq", action="store_true", help="Propagate quantized activations across layers")
    ap.add_argument("--damp", type=float, default=0.01)
    ap.add_argument("--inv-ga-norm", type=float, default=64.0)
    ap.add_argument("--inv-ga-prod", type=float, default=6.0)
    ap.add_argument("--no-block-order", action="store_true")
    ap.add_argument("--no-scale-search", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device("cuda")
    fp4_vals = FP4_VALS.to(device)
    w = np.load(args.weights)
    cal = np.load(args.cal)
    spatial_all = torch.from_numpy(cal["spatial"])
    global_all = torch.from_numpy(cal["global_in"])
    N_pos = spatial_all.shape[0]
    C, FFN, nLayers = 256, 768, 24

    def t(k): return torch.from_numpy(w[k]).to(device)

    # Precompute stem output in CPU RAM (512 * 225 * 256 * 4 = 118 MB!)
    pad = w["conv_spatial"].shape[-1] // 2
    h_chunks = []
    with torch.no_grad():
        for c in range(0, N_pos, 128):
            sp = spatial_all[c:c+128].to(device)
            gl = global_all[c:c+128].to(device)
            h = F.conv2d(sp, t("conv_spatial"), padding=pad)
            g = gl @ t("linear_global")
            h = h.flatten(2).transpose(1, 2) + g.unsqueeze(1)
            h_chunks.append(h.cpu())
    H_state = torch.cat(h_chunks, dim=0)  # [512, 225, 256] on CPU

    layers_out = []
    tot_ug_rel = 0.0
    tot_dn_rel = 0.0
    with torch.no_grad():
        for i in range(nLayers):
            # 1. Attention forward & collect H_ug = 2/T * sum(n2^T n2)
            H_ug = torch.zeros((C, C), dtype=torch.float64, device=device)
            n2_chunks = []
            h_post_attn = []
            for c in range(0, N_pos, 128):
                h = H_state[c:c+128].to(device)
                B = h.shape[0]
                n1 = rmsnorm(h, t(f"L{i}_norm1_w"), float(w[f"L{i}_norm1_eps"][0]))
                qkv = n1 @ t(f"L{i}_w_qkv")
                q, k, v = qkv.chunk(3, dim=-1)
                q = apply_rope(q.reshape(B, 225, 8, 32), t(f"L{i}_cos"), t(f"L{i}_sin")).transpose(1, 2)
                k = apply_rope(k.reshape(B, 225, 8, 32), t(f"L{i}_cos"), t(f"L{i}_sin")).transpose(1, 2)
                v = v.reshape(B, 225, 8, 32).transpose(1, 2)
                attn = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, 225, C)
                h = h + attn @ t(f"L{i}_w_out")
                h_post_attn.append(h.cpu())
                n2 = rmsnorm(h, t(f"L{i}_norm2_w"), float(w[f"L{i}_norm2_eps"][0]))
                n2_2d = n2.reshape(-1, C)
                H_ug += (n2_2d.T @ n2_2d).double()
                n2_chunks.append(n2.cpu())

            T_tok = N_pos * 225
            H_ug = (H_ug * (2.0 / T_tok)).float()

            # W_ug: [2*FFN, C] = concat(w_l1.T, w_lg.T)
            w_l1 = t(f"L{i}_w_l1")  # [C, FFN]
            w_lg = t(f"L{i}_w_lg")  # [C, FFN]
            W_ug = torch.cat([w_l1.T, w_lg.T], dim=0).contiguous()  # [1536, 256]

            if args.method == "rtn":
                g_ug, c_ug, s_ug, W_ug_q = quant_nvfp4_rtn(W_ug, fp4_vals)
            else:
                g_ug, c_ug, s_ug, W_ug_q = quant_nvfp4_gptq(
                    W_ug, H_ug, fp4_vals, damp_frac=args.damp,
                    block_order=not args.no_block_order,
                    scale_search=not args.no_scale_search)

            # Evaluate UG output error on first chunk
            n2_0 = n2_chunks[0].to(device).reshape(-1, C)
            ref_ug = n2_0 @ W_ug.T
            got_ug = n2_0 @ W_ug_q.T
            ug_rel = (ref_ug - got_ug).norm().item() / max(ref_ug.norm().item(), 1e-8)
            tot_ug_rel += ug_rel

            # 2. Compute prod & H_dn = 2/T * sum(prod^T prod)
            w_l1_use = W_ug_q[:FFN].T if args.seq else w_l1
            w_lg_use = W_ug_q[FFN:].T if args.seq else w_lg
            H_dn = torch.zeros((FFN, FFN), dtype=torch.float64, device=device)
            prod_chunks = []
            for idx_c, n2_c in enumerate(n2_chunks):
                n2_g = n2_c.to(device)
                if args.seq:
                    n2_in = quant_act_nvfp4_sim(n2_g, args.inv_ga_norm, fp4_vals)
                else:
                    n2_in = n2_g
                up = n2_in @ w_l1_use
                gt = n2_in @ w_lg_use
                prod = F.silu(gt) * up
                p_2d = prod.reshape(-1, FFN)
                H_dn += (p_2d.T @ p_2d).double()
                prod_chunks.append(prod.cpu())
            H_dn = (H_dn * (2.0 / T_tok)).float()

            w_l2 = t(f"L{i}_w_l2")  # [FFN, C]
            W_dn = w_l2.T.contiguous()  # [256, 768]
            if args.method == "rtn":
                g_dn, c_dn, s_dn, W_dn_q = quant_nvfp4_rtn(W_dn, fp4_vals)
            else:
                g_dn, c_dn, s_dn, W_dn_q = quant_nvfp4_gptq(
                    W_dn, H_dn, fp4_vals, damp_frac=args.damp,
                    block_order=not args.no_block_order,
                    scale_search=not args.no_scale_search)

            p_0 = prod_chunks[0].to(device).reshape(-1, FFN)
            ref_dn = p_0 @ W_dn.T
            got_dn = p_0 @ W_dn_q.T
            dn_rel = (ref_dn - got_dn).norm().item() / max(ref_dn.norm().item(), 1e-8)
            tot_dn_rel += dn_rel

            # 3. Advance H_state
            w_l2_use = W_dn_q.T if args.seq else w_l2
            next_h = []
            for h_c, p_c in zip(h_post_attn, prod_chunks):
                p_g = p_c.to(device)
                if args.seq:
                    p_g = quant_act_nvfp4_sim(p_g, args.inv_ga_prod, fp4_vals)
                next_h.append((h_c.to(device) + p_g @ w_l2_use).cpu())
            H_state = torch.cat(next_h, dim=0)

            w_ug_p, s_ug_swz = pack_nvfp4_codes(c_ug, s_ug)
            w_dn_p, s_dn_swz = pack_nvfp4_codes(c_dn, s_dn)
            layers_out.append((g_ug, g_dn, w_ug_p, s_ug_swz, w_dn_p, s_dn_swz))
            print(f"L{i:2d}: ug_rel={ug_rel:.4f} (g={g_ug:.5f}) | dn_rel={dn_rel:.4f} (g={g_dn:.5f})", flush=True)

    with open(args.out, "wb") as f:
        f.write(b"BWQ1")
        f.write(struct.pack("<7I", 1, nLayers, C, FFN, 0, 0, 0))
        for g_ug, g_dn, w_ug_p, s_ug_swz, w_dn_p, s_dn_swz in layers_out:
            f.write(struct.pack("<2f", float(g_ug), float(g_dn)))
            f.write(w_ug_p.tobytes())
            f.write(s_ug_swz.tobytes())
            f.write(w_dn_p.tobytes())
            f.write(s_dn_swz.tobytes())

    print(f"Wrote {args.out} in {time.time()-t0:.2f}s | mean ug_rel={tot_ug_rel/nLayers:.4f}, mean dn_rel={tot_dn_rel/nLayers:.4f}")

if __name__ == "__main__":
    main()

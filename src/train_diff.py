"""this study: 2.5D conditional diffusion inpainting (MONAI DiffusionModelUNet, DDPM 1000 steps, epsilon prediction).
Input channels: noisy patch (3) + masked context (3) + mask (1) + type one-hot (3) + diameter map (1) = 11. Output: noise (3).
Mask: disk of radius 0.75*diameter/spacing + 3 px at the patch centre. Loss only inside a dilated mask is NOT used: full-patch loss
(context channels already given). Augmentation: flips and 90-degree rotations. Trained on LIDC train patches only.
Env: ITERS (default 60000), BS (64). Writes data/diff/unet.pt and logs/diff_train.log lines."""
import os, time, numpy as np, torch, torch.nn.functional as F
from monai.networks.nets import DiffusionModelUNet
from monai.networks.schedulers import DDPMScheduler
H = "/data/paper17"; dev = "cuda"; torch.manual_seed(17); np.random.seed(17)
ITERS = int(os.environ.get("ITERS", 60000)); BS = int(os.environ.get("BS", 64))
yy, xx = torch.meshgrid(torch.arange(64), torch.arange(64), indexing="ij"); R = ((yy - 31.5) ** 2 + (xx - 31.5) ** 2).sqrt()
def cond(ty, dm, sp):
    rad = 0.75 * dm / sp + 3; m = (R[None] <= rad[:, None, None]).float()[:, None]
    oh = F.one_hot(ty, 3).float()[:, :, None, None].expand(-1, -1, 64, 64); d = (dm / 30.0)[:, None, None, None].expand(-1, 1, 64, 64)
    return m, torch.cat([oh, d], 1)
def make_model():
    return DiffusionModelUNet(spatial_dims=2, in_channels=11, out_channels=3, channels=(64, 128, 256, 256),
                              attention_levels=(False, False, True, True), num_res_blocks=2, num_head_channels=32)
if __name__ == "__main__":
    Z = np.load(f"{H}/data/diff/patches_train.npz"); X = torch.tensor(Z["x"]).float() / 127.5 - 1
    TY = torch.tensor(Z["type"]); DM = torch.tensor(Z["diam"]); SP = torch.tensor(Z["spacing"])
    net = make_model().to(dev); sch = DDPMScheduler(num_train_timesteps=1000, schedule="scaled_linear_beta", beta_start=0.0005, beta_end=0.0195)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-4, weight_decay=1e-4); ema = make_model().to(dev); ema.load_state_dict(net.state_dict())
    scaler = torch.amp.GradScaler(); t0 = time.time(); log = open(f"{H}/logs/diff_train.log", "a")
    for it in range(1, ITERS + 1):
        i = torch.randint(0, len(X), (BS,)); x0 = X[i]
        if np.random.rand() < 0.5: x0 = x0.flip(-1)
        if np.random.rand() < 0.5: x0 = x0.flip(-2)
        x0 = torch.rot90(x0, int(np.random.randint(4)), (-2, -1))
        m, c = cond(TY[i], DM[i], SP[i]); x0, m, c = x0.to(dev), m.to(dev), c.to(dev)
        noise = torch.randn_like(x0); t = torch.randint(0, 1000, (BS,), device=dev); xt = sch.add_noise(x0, noise, t)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = net(torch.cat([xt, x0 * (1 - m), m, c], 1), timesteps=t)
        loss = F.mse_loss(pred.float(), noise); opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        with torch.no_grad():
            for pe, pn in zip(ema.parameters(), net.parameters()): pe.mul_(0.999).add_(pn, alpha=0.001)
        if it % 500 == 0:
            log.write(f"it {it} loss {loss.item():.4f} t {time.time() - t0:.0f}s\n"); log.flush()
        if it % 10000 == 0 or it == ITERS: torch.save(ema.state_dict(), f"{H}/data/diff/unet.pt")
    log.write("DIFFDONE\n"); log.flush()

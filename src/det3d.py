"""this study Amendment A2.2: 3D RetinaNet (MONAI LUNA16 tutorial architecture) as a second detector family. Arms A and D.
usage:
  det3d.py train <arm> <seed> [--iters N] [--speedtest]   -> runs3d/<arm>_r3d_s<seed>/model.pt
  det3d.py infer <arm> <seed> <set>                       -> data/cand/<arm>_r3d_s<seed>_<set>.csv (format of detect.py)
Volumes: data/vol/<scan>.npz (uint8 [row, col, z], 1-mm z); arm D replaces scans listed in data/vol3d_D/ (made by det3d_makeD.py).
Boxes (corner mode, voxel units): reference nodules, in-plane size = diameter/spacing, z size = diameter (mm = slices)."""
import os, sys, json, time, glob, argparse, numpy as np, pandas as pd, torch
from monai.apps.detection.networks.retinanet_detector import RetinaNetDetector
from monai.apps.detection.networks.retinanet_network import RetinaNet, resnet_fpn_feature_extractor
from monai.apps.detection.utils.anchor_utils import AnchorGeneratorWithAnchorShape
from monai.networks.nets import resnet
H = "/data/paper17"; D = f"{H}/data"; PATCH = (160, 160, 64); NP = 4  # patches per volume (batch)
def build(dev):
    rl = [1, 2]; ag = AnchorGeneratorWithAnchorShape(feature_map_scales=[1, 2, 4], base_anchor_shapes=[[6, 8, 4], [8, 6, 5], [10, 10, 6]])
    st = [2, 2, 1]; bb = resnet.ResNet(block=resnet.ResNetBottleneck, layers=[3, 4, 6, 3], block_inplanes=resnet.get_inplanes(), n_input_channels=1,
                                       conv1_t_stride=st, conv1_t_size=[max(7, 2 * s + 1) for s in st])
    fe = resnet_fpn_feature_extractor(backbone=bb, spatial_dims=3, pretrained_backbone=False, trainable_backbone_layers=None, returned_layers=rl)
    sd = [s * 2 * 2 ** max(rl) for s in fe.body.conv1.stride]
    net = RetinaNet(spatial_dims=3, num_classes=1, num_anchors=ag.num_anchors_per_location()[0], feature_extractor=fe, size_divisible=sd)
    det = RetinaNetDetector(network=net, anchor_generator=ag, debug=False).to(dev)
    det.set_atss_matcher(num_candidates=4, center_in_gt=False)
    det.set_hard_negative_sampler(batch_size_per_image=64, positive_fraction=0.3, pool_size=20, min_neg=16)
    det.set_target_keys(box_key="box", label_key="label")
    det.set_box_selector_parameters(score_thresh=0.01, topk_candidates_per_level=1000, nms_thresh=0.22, detections_per_img=300)
    det.set_sliding_window_inferer(roi_size=[256, 256, 96], overlap=0.25, sw_batch_size=1, mode="constant", sw_device=dev, device="cpu")
    return det
def boxes_for(scan, N, sp):
    r = N[N.scan == scan]; out = []
    for x in r.itertuples():
        h = x.diameter / sp / 2; ze = getattr(x, "zext", np.nan); hz = (x.diameter if pd.isna(ze) else ze) / 2
        out.append([x.row - h, x.col - h, x.zi - hz, x.row + h, x.col + h, x.zi + hz])
    return np.array(out, np.float32).reshape(-1, 6)
def train_items(arm):
    S = pd.read_csv(f"{D}/meta/scans.csv"); S = S[S.split == "train"]
    N = pd.read_csv(f"{D}/meta/nodules.csv"); N = N[(N.split == "train") & (N.ref == True)].merge(S[["scan", "z0"]], on="scan")
    N["zi"] = N.z_mm - N.z0
    if arm == "D":
        I = pd.read_csv(f"{D}/vol3d_D/inserted.csv"); N = pd.concat([N, I], ignore_index=True)
    items = []
    for s in S.itertuples():
        f = f"{D}/vol3d_D/{s.scan}.npz" if arm == "D" and os.path.exists(f"{D}/vol3d_D/{s.scan}.npz") else f"{D}/vol/{s.scan}.npz"
        items.append((f, boxes_for(s.scan, N, s.spacing)))
    return items
class DS(torch.utils.data.Dataset):
    def __init__(s, items, seed): s.items = items; s.seed = seed
    def __len__(s): return 10 ** 8
    def __getitem__(s, i):
        rng = np.random.RandomState((s.seed * 1000003 + i) % 2 ** 31); f, B = s.items[rng.randint(len(s.items))]
        v = np.load(f)["vol"]; pad = [(0, max(0, p - d)) for p, d in zip(PATCH, v.shape)]; v = np.pad(v, pad)
        out = []
        for _ in range(NP):
            if len(B) and rng.rand() < 0.5:
                b = B[rng.randint(len(B))]; c = (b[:3] + b[3:]) / 2 + rng.uniform(-0.4, 0.4, 3) * np.array(PATCH)
            else: c = np.array([rng.uniform(0, d) for d in v.shape])
            lo = np.clip(np.round(c - np.array(PATCH) / 2).astype(int), 0, np.array(v.shape) - np.array(PATCH))
            p = v[lo[0]:lo[0] + PATCH[0], lo[1]:lo[1] + PATCH[1], lo[2]:lo[2] + PATCH[2]].astype(np.float32) / 255.0
            bb = B - np.r_[lo, lo]; ctr = (bb[:, :3] + bb[:, 3:]) / 2
            keep = np.all((ctr >= 0) & (ctr < np.array(PATCH)), 1); bb = bb[keep].copy()
            bb[:, :3] = np.maximum(bb[:, :3], 0); bb[:, 3:] = np.minimum(bb[:, 3:], np.array(PATCH))
            for ax in range(3):
                if rng.rand() < 0.5:
                    p = np.flip(p, ax); n = PATCH[ax]; bb[:, [ax, ax + 3]] = n - bb[:, [ax + 3, ax]]
            if rng.rand() < 0.5:  # in-plane 90 degrees (square patch): (r, c) -> (c, R - r)
                p = np.rot90(p, 1, (0, 1)); R = PATCH[0]; bb = np.stack([bb[:, 1], R - bb[:, 3], bb[:, 2], bb[:, 4], R - bb[:, 0], bb[:, 5]], 1)
            out.append((torch.tensor(p.copy())[None], torch.tensor(bb, dtype=torch.float32)))
        return out
def train(a):
    torch.manual_seed(a.seed); np.random.seed(a.seed); dev = "cuda" if torch.cuda.is_available() and not a.cpu else "cpu"
    det = build(dev); det.train(); run = f"{H}/runs3d/{a.arm}_r3d_s{a.seed}"; os.makedirs(run, exist_ok=True)
    dl = torch.utils.data.DataLoader(DS(train_items(a.arm), a.seed), batch_size=1, num_workers=a.workers, collate_fn=lambda x: x[0], persistent_workers=a.workers > 0)
    opt = torch.optim.SGD(det.network.parameters(), lr=1e-2, momentum=0.9, weight_decay=3e-5, nesterov=True)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda it: min(1.0, (it + 1) / 1000) * (0.1 if it > 0.8 * a.iters else 1.0))
    scaler = torch.amp.GradScaler(enabled=dev == "cuda"); log = open(f"{run}/train.log", "a"); t0 = time.time(); it = 0
    for batch in dl:
        x = [b[0].to(dev) for b in batch]; tg = [dict(box=b[1].to(dev), label=torch.zeros(len(b[1]), dtype=torch.long, device=dev)) for b in batch]
        with torch.autocast(dev, enabled=dev == "cuda"):
            o = det(x, tg); loss = o[det.cls_key] + o[det.box_reg_key]
        opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step(); it += 1
        if it % 100 == 0 or it == a.iters:
            log.write(f"it {it} loss {loss.item():.4f} cls {o[det.cls_key].item():.4f} box {o[det.box_reg_key].item():.4f} t {time.time() - t0:.0f}s\n"); log.flush()
        if a.speedtest and it == 300:
            sp = (time.time() - t0) / 300; json.dump(dict(sec_per_iter=sp, budget_h=6, iters=int(6 * 3600 / sp)), open(f"{H}/results/r3d_speed.json", "w")); print("SPEED", sp); return
        if it >= a.iters: break
    torch.save(det.network.state_dict(), f"{run}/model.pt"); log.write("TRAINDONE\n")
def infer(a):
    dev = "cuda"; det = build(dev); det.network.load_state_dict(torch.load(f"{H}/runs3d/{a.arm}_r3d_s{a.seed}/model.pt", map_location=dev)); det.eval()
    sys.path.insert(0, f"{H}/src"); from detect import scans_for
    rows = []; out = f"{D}/cand/{a.arm}_r3d_s{a.seed}_{a.set}.csv"; os.makedirs(f"{D}/cand", exist_ok=True)
    for si, (sid, f) in enumerate(scans_for(a.set)):
        z = np.load(f); v = torch.tensor(z["vol"].astype(np.float32) / 255.0)[None]; sp = float(z["spacing"]); z0 = float(z["z0"])
        with torch.no_grad(), torch.autocast("cuda"):
            o = det([v], use_inferer=True)[0]
        B = o["box"].float().cpu().numpy(); Sc = o["label_scores"].float().cpu().numpy()
        for b, s in zip(B, Sc):
            rows.append(dict(row=(b[0] + b[3]) / 2, col=(b[1] + b[4]) / 2, zi=(b[2] + b[5]) / 2, score=float(s), n_slices=float(b[5] - b[2]),
                             r_px=float(max(b[3] - b[0], b[4] - b[1]) / 2), scan=sid, z_mm=z0 + (b[2] + b[5]) / 2, spacing=sp))
        if si % 50 == 0: print(si, flush=True)
    pd.DataFrame(rows).to_csv(out, index=False); print("wrote", out, len(rows))
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("mode"); ap.add_argument("arm"); ap.add_argument("seed", type=int); ap.add_argument("set", nargs="?")
    ap.add_argument("--iters", type=int, default=0); ap.add_argument("--speedtest", action="store_true"); ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--workers", type=int, default=6); a = ap.parse_args()
    if a.mode == "train":
        if not a.iters: a.iters = json.load(open(f"{H}/results/r3d_speed.json"))["iters"]
        train(a)
    else: infer(a)

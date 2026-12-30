import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter, distance_transform_edt
from scipy.interpolate import Rbf

print("1/4: Starte Vesuvius-Tool...")

def generate_synthetic_papyrus(shape=(64, 200, 200), seed=42):
    rng = np.random.default_rng(seed)
    z, y, x = shape
    volume = np.zeros(shape, dtype=np.float32)

    yy, xx = np.meshgrid(np.arange(y), np.arange(x), indexing='ij')
    sheet_z = (z // 2) + 6.0 * np.sin(xx / 35.0) + 4.0 * np.cos(yy / 45.0)

    h_fibers = gaussian_filter(rng.normal(0, 1, (1, y, 1)), sigma=(0, 1.2, 0))
    v_fibers = gaussian_filter(rng.normal(0, 1, (1, 1, x)), sigma=(0, 0, 1.5))
    fibers = gaussian_filter(np.broadcast_to(h_fibers + 0.7 * v_fibers, shape).copy(), sigma=(1.0, 0.5, 0.5))

    ink_2d = np.zeros((y, x), dtype=np.float32)
    for _ in range(25):
        r0, c0 = rng.integers(20, y - 20), rng.integers(20, x - 20)
        angle = rng.uniform(0, 2 * np.pi)
        length = rng.integers(15, 40)
        for t in np.linspace(0, 1, length):
            rr = int(np.clip(r0 + t * length * np.sin(angle), 5, y - 6))
            cc = int(np.clip(c0 + t * length * np.cos(angle), 5, x - 6))
            ink_2d[rr, cc] = 1.0
    ink_mask_2d = gaussian_filter(ink_2d, sigma=1.5) > 0.25

    ink_3d_gt = np.zeros(shape, dtype=np.uint8)
    z_grid = np.arange(z)[:, None, None]
    
    thickness = 4.5 + 0.6 * ink_mask_2d[None, :, :]
    dist = np.abs(z_grid - sheet_z[None, :, :])
    layer = np.exp(-0.5 * (dist / (thickness / 2.0)) ** 2)
    
    volume = 32000 * layer + 1500 * fibers * layer

    for yi in range(y):
        for xi in range(x):
            if ink_mask_2d[yi, xi]:
                iz = int(np.clip(round(sheet_z[yi, xi] - 2.2), 0, z - 1))
                ink_3d_gt[max(0, iz-1):min(z, iz+2), yi, xi] = 1
                volume[max(0, iz-1):min(z, iz+2), yi, xi] += 1800

    crack_seeds = rng.random((y, x)) < 0.003
    cracks = distance_transform_edt(~crack_seeds) < 3.0
    volume[:, cracks] *= 0.1

    volume = np.clip(volume + rng.normal(0, 1200, shape), 0, 65535).astype(np.uint16)
    return volume, ink_3d_gt


def repair_broken_sheet(broken_mask):
    z, y, x = broken_mask.shape
    zz, yy, xx = np.where(broken_mask > 0)

    rng = np.random.default_rng(42)
    idx = rng.choice(len(zz), size=min(len(zz), 1500), replace=False)

    tps = Rbf(xx[idx], yy[idx], zz[idx], function='thin_plate', smooth=5.0)
    grid_y, grid_x = np.meshgrid(np.arange(y), np.arange(x), indexing='ij')
    repaired_z = tps(grid_x, grid_y)

    repaired_mask = np.zeros_like(broken_mask, dtype=np.uint8)
    for yi in range(y):
        for xi in range(x):
            zc = int(np.clip(round(repaired_z[yi, xi]), 1, z - 2))
            repaired_mask[zc-1:zc+2, yi, xi] = 1
    return repaired_mask


if __name__ == "__main__":
    out_dir = "vesuvius_output"
    os.makedirs(out_dir, exist_ok=True)

    print("2/4: Generiere synthetischen 3D-CT-Scan...")
    vol, ink_gt = generate_synthetic_papyrus()

    print("3/4: Repariere Risse mit Thin-Plate-Spline...")
    broken_seg = (vol > 20000).astype(np.uint8)
    repaired_seg = repair_broken_sheet(broken_seg)

    np.savez_compressed(
        os.path.join(out_dir, "sample_00_data.npz"),
        ct_volume=vol,
        ink_ground_truth=ink_gt,
        repaired_sheet=repaired_seg
    )

    print("4/4: Erstelle Vorschaubild (preview_comparison.png)...")
    mid_y = vol.shape[1] // 2
    fig, axes = plt.subplots(1, 4, figsize=(16, 4), dpi=150)

    axes[0].imshow(vol[:, mid_y, :], cmap='gray', aspect='auto')
    axes[0].set_title("1. Synthetic CT Slice")

    axes[1].imshow(np.max(ink_gt, axis=0), cmap='magma')
    axes[1].set_title("2. Hidden Ink (Ground Truth)")

    axes[2].imshow(broken_seg[:, mid_y, :], cmap='Blues', aspect='auto')
    axes[2].set_title("3. Before: Torn Sheet")

    axes[3].imshow(repaired_seg[:, mid_y, :], cmap='Greens', aspect='auto')
    axes[3].set_title("4. After: Repaired Sheet")

    for ax in axes:
        ax.axis('off')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "preview_comparison.png"))
    plt.close()

    print("FERTIG!")

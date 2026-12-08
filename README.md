# B2 3D Gaussian Splatting baseline

This is the B2 project workspace. The B2 root path is derived at runtime from
the scripts, so commands do not depend on a Windows desktop path.

## One-time baseline environment install

Run this after the approved wheelhouse and source snapshots are present:

```powershell
& .\scripts\Install-Baseline.ps1
```

The installer uses the project-local Python 3.10 prefix, verified local wheels,
and offline pip mode. It does not download datasets, pretrained weights, or
modify the existing Conda installation.

## Train and render

The first run is a 1,000-step smoke training run on the extracted
`tandt/truck` scene:

```powershell
& .\scripts\Train-Baseline.ps1 -Iterations 1000 -DataFactor 2
```

The script records a log in `logs/` and writes checkpoints, Gaussian PLY, and
training artifacts under a timestamped `outputs/baseline/` directory. It
checks GPU use before starting and refuses to share a busy GPU by default.

For later evaluation, pass a checkpoint path:

```powershell
& .\scripts\Render-Baseline.ps1 -Checkpoint .\outputs\baseline\<run>\ckpts\ckpt_999_rank0.pt
```

Add `-Interactive` to keep the Viser viewer open at `http://localhost:8080`.

PSNR and SSIM are computed at the selected data factor. LPIPS is N/A until its
pretrained weights receive separate approval. The pure PyTorch SSIM fallback
is documented in `scripts/baseline/README.md`.

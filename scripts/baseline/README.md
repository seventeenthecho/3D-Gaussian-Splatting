# gsplat v1.5.3 baseline runner

`simple_trainer.py` is copied from the official gsplat v1.5.3 tag at commit
`937e29912570c372bed6747a5c9bf85fed877bae`. The untouched upstream source is
also retained under `external/gsplat/examples/`.

This project copy has two explicit compatibility changes:

1. It uses `scripts/gsplat_compat/fused_ssim.py`, a differentiable pure-PyTorch
   implementation of the standard 11x11 Gaussian SSIM loss. This avoids
   compiling the optional CUDA fused-ssim extension against the workstation's
   CUDA Toolkit 11.1. Small floating-point differences from fused-ssim are
   possible.
2. LPIPS initialization and calls are disabled so the run cannot fetch
   pretrained AlexNet/VGG weights without a separate approval. PSNR and SSIM
   remain available; LPIPS is reported as N/A until weights are separately
   approved and acquired.
3. PSNR and SSIM evaluation use the dependency-free implementations in
   `scripts/gsplat_compat/ssim_metrics.py`. They use data range 1.0 and the
   standard Gaussian-window SSIM formula; comparisons should retain this metric
   implementation and input resolution in their conditions.

No training or rendering result is implied by these scripts alone. For a
1,000-step smoke run from the project root:

```powershell
& .\scripts\Train-Baseline.ps1 -Iterations 1000 -DataFactor 2
```

After review, a 7,000-step run uses:

```powershell
& .\scripts\Train-Baseline.ps1 -Iterations 7000 -DataFactor 2
```

Each run creates a timestamped output directory and log. Existing results are
not overwritten. The launcher stops by default if the RTX 3070 already has
more than 2 GiB allocated or is above 25% utilization.

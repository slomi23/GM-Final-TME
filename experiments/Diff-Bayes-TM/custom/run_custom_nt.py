import os
os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
import sys
import torch
import numpy as np                                     # [CHANGED] uncommented (was `# import numpy as np`)
from pathlib import Path                               # [ADDED] for clean absolute path handling

# [CHANGED] Replaced relative `project_root = os.path.abspath(...)`
# with explicit paths so both baseline/ and custom/ are importable from anywhere
CUSTOM_DIR = Path(__file__).resolve().parent
EXP_ROOT = CUSTOM_DIR.parent
BASELINE_ROOT = EXP_ROOT / "baseline" / "Diff-Bayes-TM"

sys.path.insert(0, str(BASELINE_ROOT))
sys.path.insert(0, str(CUSTOM_DIR))

from Net_params.autoencoder import TemporalAwarePRE
from Utils.random_utils import setup_seed
from Utils.metric_utils import NMAE, NRMSE
from scripts.config_helper import parse_args
from Utils.data_utils import build_dataloader
from Net_params.transformer import Transformer
from Utils.em_utils import expectation_maximization
from Diffusions.diffusion_model import GaussianDiffusion
from Diffusions.diffusion_sampler import DiffusionSampler
from TME_train_test.diffusion_trainer import DiffusionTrainer
from TME_train_test.test import monte_carlo_inference

from qp_admm import admm_qp_projection                 # [ADDED] import our ADMM-QP solver


def main(args):
    setup_seed(args.seed)
    train_loader, test_loader, scale = build_dataloader(
        data_root=args.data_root,
        dataset_name=args.dataset,
        flow_known_rate=args.flow_known_rate,
        batch_size=args.batch_size,
        random_seed=args.seed,
        mode=args.mode,
        train_size=args.train_size,
        test_size=args.test_size,
        window=args.seq_length,
    )

    # [CHANGED] Minor cleanup: condensed geant if/else and changed second `if` to `elif` (identical logic)
    if args.dataset == "geant":
        dropout_ratio = 0.3 if args.flow_known_rate < 0.02 else 0.5
    elif args.dataset == "abilene":
        if args.flow_known_rate < 0.02:
            dropout_ratio = 0.3
        elif args.flow_known_rate < 0.1:
            dropout_ratio = 0.1
        elif args.flow_known_rate < 0.5:
            dropout_ratio = 0.0
        else:
            dropout_ratio = 0.7

    feature_size = train_loader.dataset.dim

    tmc_model = TemporalAwarePRE(
        input_size=feature_size, output_size=feature_size, ratio=dropout_ratio
    )
    model = Transformer(
        n_feat=feature_size,
        n_layer_enc=args.num_te,
        n_layer_dec=args.num_td,
        n_embd=args.hidden_size,
        n_heads=args.num_heads,
        attn_pdrop=args.dropout,
        resid_pdrop=args.dropout,
        max_len=args.seq_length,
    )
    diffusion = GaussianDiffusion(
        model=model,
        seq_length=args.seq_length,
        timesteps=args.time_steps,
        sampling_timesteps=args.sample_steps,
        loss_type=args.loss_type,
        objective='pred_x0',
        beta_schedule=args.beta_schedule,
    )

    # [CHANGED] `results_folder` now uses `BASELINE_ROOT / ...` instead of relative `./CPT/...`
    # so it always finds the already-trained milestone=10 checkpoint regardless of CWD
    trainer = DiffusionTrainer(
        tmc_model,
        diffusion,
        train_loader,
        results_folder=str(BASELINE_ROOT / f"CPT/Checkpoints_{args.dataset}_{args.flow_known_rate}"),
        train_lr=args.base_lr,
        warmup_lr=args.warmup_lr,
        save_cycle=args.save_cycle,
        train_num_steps=args.train_epochs,
        gradient_accumulate_every=args.accumulate_cycle,
        ema_update_every=args.ema_cycle,
        ema_decay=args.ema_decay,
        patience=args.patience,
        min_lr=args.min_lr,
        threshold=args.threshold,
        warmup=args.warmup,
        factor=args.factor,
        current_data_rate=args.flow_known_rate,
    )

    if args.is_train:
        trainer.train()
    else:
        trainer.load(milestone=10)

    trained_diffusion = trainer.ema.ema_model
    trained_diffusion.eval()

    sampler = DiffusionSampler(trained_diffusion)

    if args.sample_style == 'monte_carlo':
        estimations, masks, reals = monte_carlo_inference(
            sampler, test_loader, device=trainer.device, problem=args.mode, scale=scale
        )

    # [MOVED] Moved mask conversion up from the bottom so all methods reuse the same boolean mask
    masks_bool = (masks > 0).reshape(masks.shape)

    with torch.no_grad():
        if args.mode == 'NT':
            # [CHANGED] Original did:
            #   link_loads = test_loader.dataset.link_data.to(trainer.device)
            #   rm = test_loader.dataset.rm.to(trainer.device)
            #   estimations = expectation_maximization(
            #       torch.from_numpy(estimations).float().to(trainer.device),
            #       link_loads, rm, num_epoch=10
            #   ).cpu().numpy()
            #   print(NMAE(...), NRMSE(...))

            x_diff = torch.from_numpy(estimations).float().to(trainer.device)
            link_loads = test_loader.dataset.link_data.to(trainer.device)
            rm = test_loader.dataset.rm.to(trainer.device)

            # [ADDED] Print shapes and value ranges to verify alignment before projecting
            print("\n=== Tensor Diagnostics ===")
            print(f"x_diff:     {tuple(x_diff.shape)} | min={x_diff.min():.4f}, max={x_diff.max():.4f}")
            print(f"link_loads: {tuple(link_loads.shape)} | min={link_loads.min():.4f}, max={link_loads.max():.4f}")
            print(f"rm:         {tuple(rm.shape)}")

            # [ADDED] Save x_diff artifact so future sweeps don't need to re-run MC sampling
            artifact_dir = Path("/content/drive/MyDrive/GM-Final-TME/outputs/Diff-Bayes-TM/artifacts")
            artifact_dir.mkdir(parents=True, exist_ok=True)
            artifact_path = artifact_dir / f"xdiff_{args.dataset}_NT_seed{args.seed}.pt"
            torch.save(
                {
                    "x_diff": x_diff.cpu(),
                    "reals": reals,
                    "masks": masks_bool,
                    "link_loads": link_loads.cpu(),
                    "rm": rm.cpu(),
                    "scale": scale,
                },
                artifact_path,
            )
            print(f"Saved artifact: {artifact_path}\n")

            # [ADDED] Side-by-side comparison table: Raw x_diff vs Baseline EM vs Unweighted ADMM-QP
            print("=== Comparison Results (GÉANT / NT) ===")
            print(
                f"{'Method':<26} | {'NMAE':>8} | {'NRMSE':>8} | "
                f"{'link_max':>9} | {'min':>8} | {'time':>6}"
            )
            print("-" * 78)

            # 1. Raw x_diff (no post-processing)
            print(
                f"{'Raw x_diff':<26} | {NMAE(reals, estimations, masks_bool):>8.6f} | "
                f"{NRMSE(reals, estimations, masks_bool):>8.6f} | {'-':>9} | "
                f"{float(x_diff.min()):>8.4f} | {'-':>6}"
            )

            # 2. Baseline EM (10 iterations) — uses x_diff.clone() so x_diff isn't overwritten
            est_em = expectation_maximization(x_diff.clone(), link_loads, rm, num_epoch=10).cpu().numpy()
            print(
                f"{'Baseline EM (10 iters)':<26} | {NMAE(reals, est_em, masks_bool):>8.6f} | "
                f"{NRMSE(reals, est_em, masks_bool):>8.6f} | {'-':>9} | "
                f"{float(est_em.min()):>8.4f} | {'-':>6}"
            )

            # 3. Unweighted ADMM-QP sweep over lambda_temp
            for lam in [0.0, 0.01, 0.1, 0.5]:
                est_qp, info = admm_qp_projection(
                    x_diff,
                    link_loads,
                    rm,
                    lambda_temp=lam,
                    weighted=False,
                    max_iters=300,
                    tol=1e-5,
                )
                est_qp_np = est_qp.cpu().numpy()
                label = f"ADMM-QP unwt (lam={lam})"
                print(
                    f"{label:<26} | {NMAE(reals, est_qp_np, masks_bool):>8.6f} | "
                    f"{NRMSE(reals, est_qp_np, masks_bool):>8.6f} | "
                    f"{info['link_res_max']:>9.2e} | {info['min_val']:>8.4f} | "
                    f"{info['runtime_s']:>5.2f}s"
                )
        else:
            # [CHANGED] Original printed metrics unconditionally at the bottom; now in `else` for non-NT modes
            print(NMAE(reals, estimations, masks_bool), NRMSE(reals, estimations, masks_bool))


if __name__ == "__main__":
    args = parse_args()
    main(args)
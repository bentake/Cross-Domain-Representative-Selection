import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import argparse
from xssr.mae.train_mae import train as mae_train, embed as mae_embed
from xssr.selection.greedy_selection import greedy_select
from xssr.segmentation.train import train_segmentation
from xssr.eval.evaluate import evaluate_seg
from xssr.visualize.tsne import plot_tsne


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    # ---- MAE training ----
    p1 = sub.add_parser("mae")
    p1.add_argument("--source_dir", required=True)
    p1.add_argument("--out_dir", required=True)
    p1.add_argument("--epochs", type=int, default=10)
    p1.add_argument("--batch_size", type=int, default=16)
    p1.add_argument("--img_size", type=int, default=128)
    p1.add_argument("--lr", type=float, default=1e-3)
    p1.add_argument("--in_channels", type=int, default=1)

    # ---- Embedding ----
    p2 = sub.add_parser("embed")
    p2.add_argument("--source_dir")
    p2.add_argument("--target_dir")
    p2.add_argument("--mae_ckpt", required=True)
    p2.add_argument("--out_dir", required=True)
    p2.add_argument("--batch_size", type=int, default=32)
    p2.add_argument("--img_size", type=int, default=128)
    p2.add_argument("--in_channels", type=int, default=1)

    # ---- Selection ----
    p3 = sub.add_parser("select")
    p3.add_argument("--emb_source", required=True)
    p3.add_argument("--emb_target", required=True)
    p3.add_argument("--out_path", required=True)

    # Selection size:
    p3.add_argument("--k", type=int, default=None)
    p3.add_argument("--max_k", type=int, default=100)
    p3.add_argument("--min_k", type=int, default=10)
    p3.add_argument("--budget_pct", type=float, default=None)

    # Scoring:
    p3.add_argument("--alpha", type=float, default=0.5)
    p3.add_argument("--metric", type=str, default="euclidean")
    p3.add_argument("--density_weight", type=float, default=0.3)
    p3.add_argument("--density_k", type=int, default=5)

    # Auto-alpha:
    p3.add_argument("--auto_alpha", action="store_true")
    p3.add_argument("--probe_k", type=int, default=None)

    # Auto-k:
    p3.add_argument("--auto_k", action="store_true")

    # ---- Segmentation training ----
    p4 = sub.add_parser("seg")
    p4.add_argument("--images_dir", required=True)
    p4.add_argument("--masks_dir", required=True)
    p4.add_argument("--indices", required=True)
    p4.add_argument("--out_dir", required=True)
    p4.add_argument("--epochs", type=int, default=10)
    p4.add_argument("--batch_size", type=int, default=8)
    p4.add_argument("--img_size", type=int, default=128)
    p4.add_argument("--lr", type=float, default=1e-3)
    p4.add_argument("--in_channels", type=int, default=1)

    # ---- Evaluation ----
    p5 = sub.add_parser("eval")
    p5.add_argument("--images_dir", required=True)
    p5.add_argument("--masks_dir", required=True)
    p5.add_argument("--seg_ckpt", required=True)
    p5.add_argument("--indices", required=True)
    p5.add_argument("--img_size", type=int, default=128)
    p5.add_argument("--batch_size", type=int, default=8)
    p5.add_argument("--in_channels", type=int, default=1)
    p5.add_argument("--results_path", type=str, default=None)

    # ---- t-SNE visualization ----
    p6 = sub.add_parser("tsne")
    p6.add_argument("--emb_source", required=True)
    p6.add_argument("--emb_target", required=True)
    p6.add_argument("--out_png", required=True)

    args = p.parse_args()

    if args.cmd == "mae":
        mae_train(
            args.source_dir, args.out_dir,
            epochs=args.epochs, batch_size=args.batch_size,
            img_size=args.img_size, lr=args.lr, in_channels=args.in_channels,
        )

    elif args.cmd == "embed":
        os.makedirs(args.out_dir, exist_ok=True)
        if args.source_dir:
            mae_embed(args.mae_ckpt, args.source_dir,
                      os.path.join(args.out_dir, "source.npy"),
                      batch_size=args.batch_size, img_size=args.img_size,
                      in_channels=args.in_channels)
        if args.target_dir:
            mae_embed(args.mae_ckpt, args.target_dir,
                      os.path.join(args.out_dir, "target.npy"),
                      batch_size=args.batch_size, img_size=args.img_size,
                      in_channels=args.in_channels)

    elif args.cmd == "select":
        os.makedirs(os.path.dirname(args.out_path), exist_ok=True)
        greedy_select(
            target_embs_path=args.emb_target,
            source_embs_path=args.emb_source,
            k=args.k, alpha=args.alpha, out_path=args.out_path,
            metric=args.metric, max_k=args.max_k, min_k=args.min_k,
            auto_alpha=args.auto_alpha, probe_k=args.probe_k,
            density_weight=args.density_weight, density_k=args.density_k,
            budget_pct=args.budget_pct,
            auto_k=args.auto_k,
        )

    elif args.cmd == "seg":
        train_segmentation(
            args.images_dir, args.masks_dir, args.indices, args.out_dir,
            epochs=args.epochs, batch_size=args.batch_size,
            img_size=args.img_size, lr=args.lr, in_channels=args.in_channels,
        )

    elif args.cmd == "eval":
        evaluate_seg(
            args.images_dir, args.masks_dir, args.seg_ckpt, args.indices,
            img_size=args.img_size, batch_size=args.batch_size,
            in_channels=args.in_channels, results_path=args.results_path,
        )

    elif args.cmd == "tsne":
        plot_tsne(args.emb_source, args.emb_target, args.out_png)


if __name__ == "__main__":
    main()
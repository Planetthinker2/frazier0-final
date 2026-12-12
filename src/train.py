import argparse
import json
import os
import pandas as pd
from tensorflow import keras

from src import data as D
from src import evaluate as E
from src.utils import set_seed
from src.losses import LabelSmoothingCrossEntropy, FocalLossMulticlass
from src.metrics import MacroF1, TopKAccuracy
from src.models import build_cnn, build_transfer, unfreeze_top


def get_loss(name):
    
    if name == "ce":
        return keras.losses.SparseCategoricalCrossentropy(from_logits=True)
    if name == "ls":
        return LabelSmoothingCrossEntropy(0.1)
    if name == "focal":
        return FocalLossMulticlass(gamma=2.0)
    raise ValueError(name)


def compile_model(model, loss, lr):
    """Same optimizer (Adam) and metrics for every run."""
    model.compile(optimizer=keras.optimizers.Adam(lr), loss=get_loss(loss),
                  metrics=[TopKAccuracy(1), MacroF1(7), TopKAccuracy(5)])


def callbacks(run):
    return [
        keras.callbacks.EarlyStopping(monitor="val_macro_f1", mode="max",
                                      patience=6, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_macro_f1", mode="max",
                                          factor=0.5, patience=3, min_lr=1e-6),
        keras.callbacks.TensorBoard(log_dir=os.path.join("logs", run)),
    ]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["baseline", "augmented", "custom", "transfer"],
                   default="baseline")
    p.add_argument("--act", default="relu", help="relu | swish | swish_learnable | hardswish")
    p.add_argument("--loss", choices=["ce", "ls", "focal"], default="ce")
    p.add_argument("--no-res-se", action="store_true",
                   help="custom model WITHOUT ResidualConv+SE (layer ablation)")
    p.add_argument("--augment", action="store_true", help="augment training data")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--ft-epochs", type=int, default=8, help="transfer fine-tune epochs")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--data-path", default="data/fer2013.csv")
    p.add_argument("--data-format", choices=["csv", "folders"], default="csv")
    p.add_argument("--out-dir", default="results")
    p.add_argument("--tag", default="")
    args = p.parse_args()

    set_seed(args.seed)
    run = (f"{args.model}_{args.act}_{args.loss}"
           f"{'_nores' if args.no_res_se else ''}"
           f"{'_aug' if args.augment else ''}_s{args.seed}{args.tag}")
    out = os.path.join(args.out_dir, run)
    os.makedirs(out, exist_ok=True)
    os.makedirs("checkpoints", exist_ok=True)

    
    loader = D.load_fer_csv if args.data_format == "csv" else D.load_fer_folders
    (x_tr, y_tr), (x_te, y_te) = loader(args.data_path)
    x_tr, x_va, y_tr, y_va = D.make_val_split(x_tr, y_tr, 0.1, args.seed)
    for name, y in [("train", y_tr), ("val", y_va), ("test", y_te)]:
        D.print_class_counts(name, y)
    mean, std = D.compute_stats(x_tr)  # train statistics only
    transfer = args.model == "transfer"
    augment = args.model == "augmented" or args.augment
    mk = lambda x, y, train: D.make_dataset(
        x, y, mean, std, args.batch_size, training=train,
        augment=augment and train, transfer=transfer, seed=args.seed)
    train_ds, val_ds, test_ds = mk(x_tr, y_tr, True), mk(x_va, y_va, False), mk(x_te, y_te, False)

   
    if transfer:
        model = build_transfer(freeze=True)
        compile_model(model, args.loss, args.lr)
        h1 = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs,
                       callbacks=callbacks(run), verbose=2)
        unfreeze_top(model, 30)
        compile_model(model, args.loss, 1e-5)  # low LR for fine-tuning
        h2 = model.fit(train_ds, validation_data=val_ds, epochs=args.ft_epochs,
                       callbacks=callbacks(run), verbose=2)
        hist = pd.concat([pd.DataFrame(h1.history), pd.DataFrame(h2.history)],
                         ignore_index=True)
    else:
        use_res_se = args.model == "custom" and not args.no_res_se
        model = build_cnn(act=args.act, use_res_se=use_res_se, name=run)
        compile_model(model, args.loss, args.lr)
        h = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs,
                      callbacks=callbacks(run), verbose=2)
        hist = pd.DataFrame(h.history)

    #
    logits = model.predict(test_ds, verbose=0)
    res = E.evaluate_model(y_te, logits)
    params = int(model.count_params())
    res.update(run=run, params=params, size_mb=round(params * 4 / 1e6, 2),
               latency_ms_bs1=E.measure_latency(model, 1),
               latency_ms_bs64=E.measure_latency(model, 64, runs=5, warmup=1),
               epochs_run=len(hist), args=vars(args))
    with open(os.path.join(out, "metrics.json"), "w") as fh:
        json.dump(res, fh, indent=2)
    hist.to_csv(os.path.join(out, "history.csv"), index=False)
    E.plot_history(hist, os.path.join(out, "curves.png"))
    E.plot_confusion_matrix(y_te, logits.argmax(1), os.path.join(out, "confusion.png"))
    E.plot_per_class_f1(res["per_class_f1"], os.path.join(out, "per_class_f1.png"))
    model.save_weights(os.path.join("checkpoints", f"{run}.weights.h5"))
    print(f"\n{run}: acc={res['accuracy']:.4f} macroF1={res['macro_f1']:.4f} "
          f"top5={res['top5']:.4f} params={params:,}")


if __name__ == "__main__":
    main()
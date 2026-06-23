import sys
sys.path.insert(0, '/workspace/MIL-Lab/src')

import argparse
import numpy as np
import torch
import torch.nn as nn
import os
import matplotlib.pyplot as plt
from builder import create_model
from utils.utils import set_random_seeds, plot_confmx, load_data, get_hyperparams, plot_figures, get_ri
import utils.trainer as _t
from sklearn import metrics as sk_metrics
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score

parser = argparse.ArgumentParser()
parser.add_argument('--folder',   type=str,   default='/AI4SKIN/embeddings')
parser.add_argument('--encoder', type=str, default='UNI', choices=['UNI', 'UNI2', 'CONCHv1.5'])
parser.add_argument('--lr',       type=float, default=1e-4)
parser.add_argument('--epochs',   type=int,   default=20)
parser.add_argument('--seed',     type=int,   default=42)
parser.add_argument('--get-fmsi', action='store_true', help='Generate t-SNE and FM-SI')
args = parser.parse_args()

set_random_seeds(args.seed)
device = "cpu"

ENCODER_MAP = {
    'UNI':  {'random': 'abmil.base.uni.none',    'pretrained': 'abmil.base.uni.pc108-24k'},
    'UNI2': {'random': 'abmil.base.uni_v2.none', 'pretrained': 'abmil.base.uni_v2.pc108-24k'},
    'CONCHv1.5': {'random': 'abmil.base.conch_v15.none', 'pretrained': 'abmil.base.conch_v15.pc108-24k'},
}

# =========================
# HELPERS
# =========================
def get_logits(output):
    if isinstance(output, tuple):
        return output[0]['logits']
    elif isinstance(output, dict):
        return output['logits']
    return output


def get_fmsi(X, centers, labels, encoder):
    X_pool = np.stack(X) if len(X[0].shape) == 1 else np.stack([np.mean(x, axis=0) for x in X])
    tsne   = TSNE(n_components=2, random_state=42)
    X_2D   = tsne.fit_transform(X_pool)

    fig, axs = plt.subplots(1, 2, figsize=(12, 6))
    identifiers = [labels, centers]
    for ax, id_it in zip(axs, identifiers):
        for label in np.unique(id_it):
            indices = id_it == label
            ax.scatter(X_2D[indices, 0], X_2D[indices, 1], label=str(label))
        ax.legend()
        ax.grid(True, zorder=0)

    fmsi = silhouette_score(X_2D, centers)
    ri   = get_ri(X_pool, centers, labels)
    axs[1].set_title(f"{encoder}: FM-SI = {fmsi:.4f} | RI = {ri:.4f}")
    plt.tight_layout()

    path_save = "./local_data/tsne/millab"
    os.makedirs(path_save, exist_ok=True)
    plt.savefig(os.path.join(path_save, f"tsne_{encoder}.png"))
    print(f"[INFO] t-SNE guardado → FM-SI = {fmsi:.4f} | RI = {ri:.4f}")


def _cpu_train_epoch(model, optimizer, criterion, scheduler,
                     train_data, train_labels, test_data, test_labels, ep):
    model.train()
    run_train_acc, run_test_acc   = 0.0, 0.0
    run_train_loss, run_test_loss = 0.0, 0.0

    for it, batch in enumerate(train_data):
        optimizer.zero_grad()
        batch  = torch.tensor(batch, dtype=torch.float32).unsqueeze(0)
        output = model(batch)
        train_logits = get_logits(output).squeeze(0)
        loss = criterion(train_logits.unsqueeze(0),
                         torch.tensor([train_labels[it]], dtype=torch.long))
        loss.backward()
        optimizer.step()
        run_train_acc  += (train_logits.softmax(dim=0).argmax(dim=0).item() == train_labels[it])
        run_train_loss += loss.item()

    train_acc  = run_train_acc  / len(train_data)
    train_loss = run_train_loss / len(train_data)
    scheduler.step()

    model.eval()
    with torch.no_grad():
        for it, batch in enumerate(test_data):
            batch  = torch.tensor(batch, dtype=torch.float32).unsqueeze(0)
            output = model(batch)
            test_logits = get_logits(output).squeeze(0)
            test_loss   = criterion(test_logits.unsqueeze(0),
                                    torch.tensor([test_labels[it]], dtype=torch.long))
            run_test_acc  += (test_logits.softmax(dim=0).argmax(dim=0).item() == test_labels[it])
            run_test_loss += test_loss.item()

    test_acc  = run_test_acc  / len(test_data)
    test_loss = run_test_loss / len(test_data)
    print(f'Epoch {ep+1} | Train Loss={train_loss:.4f} | Val Loss={test_loss:.4f} '
          f'| Train ACC={train_acc:.4f} | Val ACC={test_acc:.4f}')
    return train_acc, test_acc, train_loss, test_loss


def _cpu_validate_model(model, test_data, test_labels):
    model.eval()
    preds = []
    with torch.no_grad():
        for batch in test_data:
            batch  = torch.tensor(batch, dtype=torch.float32).unsqueeze(0)
            output = model(batch)
            logits = get_logits(output).squeeze(0)
            preds.append(logits.softmax(dim=0).argmax(dim=0).item())
    return sk_metrics.confusion_matrix(test_labels, np.array(preds))


def run_experiment(model_name, run_name, X, Y, folds, n_classes, pretrained_label):
    print(f"\n{'='*60}")
    print(f"EXPERIMENTO: {run_name}")
    print(f"Modelo: {model_name} | Pesos: {pretrained_label}")
    print(f"{'='*60}")

    list_cm_val = []
    for fold in np.unique(folds):
        print(f"\n########## K = {fold} ##########")
        run_name_k = f"{run_name}_k{fold}"

        train_idx = np.where(folds != fold)[0]
        val_idx   = np.where(folds == fold)[0]
        X_train   = [X[i] for i in train_idx]
        X_val     = [X[i] for i in val_idx]
        Y_train   = Y[train_idx]
        Y_val     = Y[val_idx]

        model = create_model(model_name, num_classes=n_classes)
        model = model.to(device)

        optimizer, criterion, scheduler = get_hyperparams(
            args.lr, Y_train, args.epochs, model)
        criterion = criterion.cpu()

        from utils.trainer import train_model
        metrics_fold = train_model(
            model, optimizer, criterion, scheduler,
            X_train, Y_train, X_val, Y_val,
            args.epochs, run_name_k
        )
        plot_figures(metrics_fold, run_name_k, model="ABMIL_MILLab", encoder=args.encoder)

        val_cm = _cpu_validate_model(model, X_val, Y_val)
        plot_confmx(val_cm, run_name_k, model="ABMIL_MILLab", encoder=args.encoder)
        list_cm_val.append(val_cm)

    cfmx_val = np.sum(np.stack(list_cm_val), axis=0)
    plot_confmx(cfmx_val, run_name, model="ABMIL_MILLab", encoder=args.encoder)

    bacc = np.mean([cfmx_val[i, i] / cfmx_val[i].sum() for i in range(n_classes)])
    print(f"\n[RESULTADO] {run_name} → BACC = {bacc:.4f}")
    return bacc


# =========================
# CARGAR DATOS
# =========================
_t.train_epoch = _cpu_train_epoch

X, Y, patients, centers, subtypes, folds = load_data(
    encoder=args.encoder, folder=args.folder)
n_classes = len(np.unique(Y))
print(f"[INFO] Encoder: {args.encoder} | n_classes={n_classes} | device={device}")

# =========================
# t-SNE y FM-SI (opcional)
# =========================
if args.get_fmsi:
    print("\n[INFO] Generando t-SNE y FM-SI...")
    get_fmsi(X, centers, Y, args.encoder)

# =========================
# EXPERIMENTO 1a: MIL-Lab random init
# =========================
bacc_random = run_experiment(
    model_name       = ENCODER_MAP[args.encoder]['random'],
    run_name         = f"ABMIL_MILLab_randinit_{args.encoder}",
    X=X, Y=Y, folds=folds, n_classes=n_classes,
    pretrained_label = "Random init"
)

# =========================
# EXPERIMENTO 1b: MIL-Lab pretrained (FEATHER)
# =========================
bacc_pretrained = run_experiment(
    model_name       = ENCODER_MAP[args.encoder]['pretrained'],
    run_name         = f"ABMIL_MILLab_pretrained_{args.encoder}",
    X=X, Y=Y, folds=folds, n_classes=n_classes,
    pretrained_label = "PC-108 pretrained"
)

# =========================
# RESUMEN FINAL
# =========================
print(f"\n{'='*60}")
print(f"RESUMEN — Encoder: {args.encoder}")
print(f"{'='*60}")
print(f"ABMIL AI4SkIN (random init)       → ver resultados previos")
print(f"ABMIL MIL-Lab (random init)       → BACC = {bacc_random:.4f}")
print(f"ABMIL MIL-Lab (PC-108 pretrained) → BACC = {bacc_pretrained:.4f}")
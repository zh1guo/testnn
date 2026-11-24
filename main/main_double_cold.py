import argparse
import numpy as np
import random
import torch
from sklearn.metrics import roc_auc_score, precision_recall_curve
from sklearn.metrics import auc as auc3
import os
import sklearn
from model import Drugcell


def per_group_macro_auc(test_index_np, y_score, group_col):

    test_index_np = np.asarray(test_index_np, dtype=int)
    y_score = np.asarray(y_score, dtype=float)

    group_ids = np.unique(test_index_np[:, group_col])
    auc_values = []

    for group_id in group_ids:
        mask = test_index_np[:, group_col] == group_id
        y_true_group = test_index_np[mask, 2]
        y_score_group = y_score[mask]

        if len(np.unique(y_true_group)) < 2:
            continue

        auc_values.append(
            roc_auc_score(y_true_group, y_score_group)
        )

    if len(auc_values) == 0:
        return np.nan

    return float(np.mean(auc_values))


device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('--epoch', type=int, default=500)
    parser.add_argument('--node_dim', type=int, default=36)
    parser.add_argument('--lr', type=float, default=5e-4)
    parser.add_argument('--weight_decay', type=float, default=1e-7)

    args = parser.parse_args()

    def seed_torch(seed=42):
        random.seed(seed)
        os.environ['PYTHONHASHSEED'] = str(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.enabled = False
    seed_torch()

    def preprocess(sensitive, resistant):
        s_pair = sensitive[:, :2].astype(int)
        r_pair = resistant[:, :2].astype(int)
        if len(np.unique(s_pair, axis=0)) < len(s_pair):
            _, idx = np.unique(s_pair, axis=0, return_index=True)
            sensitive = sensitive[np.sort(idx)]
        if len(np.unique(r_pair, axis=0)) < len(r_pair):
            _, idx = np.unique(r_pair, axis=0, return_index=True)
            resistant = resistant[np.sort(idx)]
        return sensitive, resistant

    rna_seq = np.load('../cell_data/rna.npy', allow_pickle=True).astype(float)
    rna_seq = sklearn.preprocessing.scale(rna_seq, with_mean=True, with_std=True, axis=0)
    rna_seq = torch.as_tensor(rna_seq, dtype=torch.float32).to(device).transpose(0, 1)

    gene_cnv = np.load('../cell_data/cnv.npy', allow_pickle=True).astype(float)
    gene_cnv = torch.as_tensor(gene_cnv, dtype=torch.float32).to(device).transpose(0, 1)

    sensitive = np.load('../data/sensitivity.npy', allow_pickle=True)
    resistant = np.load('../data/resistant.npy', allow_pickle=True)

    sensitive, resistant = preprocess(sensitive, resistant)

    all_data = np.vstack((sensitive, resistant)).astype(int)
    unique_cells = np.asarray(
        sorted(np.unique(all_data[:, 0]).astype(int).tolist()),
        dtype=int
    )

    rng_cells = np.random.RandomState(42)
    rng_cells.shuffle(unique_cells)
    n_cells = len(unique_cells)
    train_cells = unique_cells[:int(n_cells * 0.8)]
    val_cells = unique_cells[int(n_cells * 0.8):int(n_cells * 0.9)]
    test_cells = unique_cells[int(n_cells * 0.9):]
    unique_drugs = np.asarray(
        sorted(np.unique(all_data[:, 1]).astype(int).tolist()),
        dtype=int
    )
    rng_drugs = np.random.RandomState(42)
    rng_drugs.shuffle(unique_drugs)
    n_drugs = len(unique_drugs)
    train_drugs = unique_drugs[:int(n_drugs * 0.8)]
    val_drugs = unique_drugs[int(n_drugs * 0.8):int(n_drugs * 0.9)]
    test_drugs = unique_drugs[int(n_drugs * 0.9):]

    def select_double_cold_block(cells, drugs):
        mask = (
            np.isin(all_data[:, 0], cells)
            & np.isin(all_data[:, 1], drugs)
        )
        return all_data[mask].astype(int)

    train_index = select_double_cold_block(train_cells, train_drugs)
    val_index = select_double_cold_block(val_cells, val_drugs)
    test_index = select_double_cold_block(test_cells, test_drugs)

    used_pairs = len(train_index) + len(val_index) + len(test_index)
    unused_pairs = len(all_data) - used_pairs

    train_cells_set = set(train_cells.tolist())
    val_cells_set = set(val_cells.tolist())
    test_cells_set = set(test_cells.tolist())

    train_drugs_set = set(train_drugs.tolist())
    val_drugs_set = set(val_drugs.tolist())
    test_drugs_set = set(test_drugs.tolist())

    assert train_cells_set.isdisjoint(val_cells_set)
    assert train_cells_set.isdisjoint(test_cells_set)
    assert val_cells_set.isdisjoint(test_cells_set)

    assert train_drugs_set.isdisjoint(val_drugs_set)
    assert train_drugs_set.isdisjoint(test_drugs_set)
    assert val_drugs_set.isdisjoint(test_drugs_set)

    train_actual_cells = set(train_index[:, 0].tolist())
    val_actual_cells = set(val_index[:, 0].tolist())
    test_actual_cells = set(test_index[:, 0].tolist())

    train_actual_drugs = set(train_index[:, 1].tolist())
    val_actual_drugs = set(val_index[:, 1].tolist())
    test_actual_drugs = set(test_index[:, 1].tolist())

    assert train_actual_cells.isdisjoint(val_actual_cells)
    assert train_actual_cells.isdisjoint(test_actual_cells)
    assert val_actual_cells.isdisjoint(test_actual_cells)

    assert train_actual_drugs.isdisjoint(val_actual_drugs)
    assert train_actual_drugs.isdisjoint(test_actual_drugs)
    assert val_actual_drugs.isdisjoint(test_actual_drugs)

    train_pairs = set(map(tuple, train_index[:, :2].tolist()))
    val_pairs = set(map(tuple, val_index[:, :2].tolist()))
    test_pairs = set(map(tuple, test_index[:, :2].tolist()))

    assert train_pairs.isdisjoint(val_pairs)
    assert train_pairs.isdisjoint(test_pairs)
    assert val_pairs.isdisjoint(test_pairs)

    if len(train_index) == 0 or len(val_index) == 0 or len(test_index) == 0:
        raise RuntimeError('Double-cold produced an empty Train/Val/Test split.')

    for split_name, arr in [
        ('Train', train_index),
        ('Val', val_index),
        ('Test', test_index),
    ]:
        if len(np.unique(arr[:, 2])) < 2:
            raise RuntimeError(
                f'Double-cold {split_name} contains only one class.'
            )


    test_index_np = test_index.copy()

    train_target = torch.from_numpy(train_index[:, 2]).to(device)
    val_target = torch.from_numpy(val_index[:, 2]).to(device)
    test_target = torch.from_numpy(test_index[:, 2]).to(device)

    train_index = torch.from_numpy(train_index).to(device)
    val_index = torch.from_numpy(val_index).to(device)
    test_index = torch.from_numpy(test_index).to(device)

    drug_fea = np.load('../drug_data/drug_fea.npy', allow_pickle=True)
    drug_fea = [torch.as_tensor(df).to(device) for df in drug_fea]

    drug_adj = np.load('../drug_data/dict.npy', allow_pickle=True).item()
    drug_adj = {k: torch.from_numpy(v).to(device) for k, v in drug_adj.items()}

    drug_graphs = torch.load("../drug_data/drug_graphs.pt", weights_only=False)

    model = Drugcell(
        num_tpm=rna_seq.shape[1],
        num_genecnv=gene_cnv.shape[1],
        node_dim=args.node_dim,
        drug_feat=75
    ).to(device)


    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=100, eta_min=1e-6)

    best_val_auc = 0
    best_epoch = 0
    saved_once = False

    os.makedirs("../save_model", exist_ok=True)
    save_path = "../save_model/best_model_double_cold.pt"

    for epoch in range(args.epoch):
        print(f"Epoch: {epoch + 1:03d}")

        model.train()
        optimizer.zero_grad()

        loss, y, target = model(rna_seq, gene_cnv, drug_fea, drug_adj, drug_graphs, train_index, train_target)
        loss.backward()
        optimizer.step()
        scheduler.step()

        acc = (y.argmax(dim=1) == target).float().mean()
        auc = roc_auc_score(target.cpu().numpy(), y[:, 1].detach().cpu().numpy())
        precision, recall, _ = precision_recall_curve(target.cpu().numpy(), y[:, 1].detach().cpu().numpy())
        aupr = auc3(recall, precision)
        print(f"Train loss: {loss.item():.4f} | AUC: {auc:.4f} | AUPR: {aupr:.4f} | Acc: {acc.item():.4f}")

        model.eval()
        with torch.no_grad():
            val_loss, y_val, val_target = model(
                rna_seq, gene_cnv, drug_fea, drug_adj, drug_graphs, val_index, val_target
            )

            val_pred = y_val[:, 1].detach().cpu().numpy()
            val_true = val_target.cpu().numpy()

            val_auc = roc_auc_score(val_true, val_pred)
            precision, recall, _ = precision_recall_curve(val_true, val_pred)
            val_aupr = auc3(recall, precision)
            val_acc = (y_val.argmax(dim=1) == val_target).float().mean().item()

            print(f"Val loss: {val_loss.item():.4f} | AUC: {val_auc:.4f} | AUPR: {val_aupr:.4f} | Acc: {val_acc:.4f}")

            if val_auc > best_val_auc:
                best_val_auc = val_auc
                best_epoch = epoch
                torch.save(model.state_dict(), save_path)
                print("✅ Best model updated.")

    model.load_state_dict(torch.load(save_path, map_location=device))
    model.eval()
    with torch.no_grad():

        test_loss, y_test, test_target = model(rna_seq, gene_cnv, drug_fea, drug_adj, drug_graphs, test_index, test_target)

        acc = (y_test.argmax(dim=1) == test_target).float().mean()
        auc = roc_auc_score(test_target.cpu().numpy(), y_test[:, 1].cpu().numpy())
        precision, recall, _ = precision_recall_curve(test_target.cpu().numpy(), y_test[:, 1].cpu().numpy())
        aupr = auc3(recall, precision)

        test_prob = y_test[:, 1].detach().cpu().numpy()

        per_drug_macro_auc = per_group_macro_auc(
            test_index_np,
            test_prob,
            group_col=1,
        )

        per_cell_macro_auc = per_group_macro_auc(
            test_index_np,
            test_prob,
            group_col=0,
        )

        print(f"\n🧪 Final Test Results:")
        print(
            f"AUC: {auc:.4f} | "
            f"AUPR: {aupr:.4f} | "
            f"Accuracy: {acc.item():.4f} | "
            f"Per-drug Macro AUC: {per_drug_macro_auc:.4f} | "
            f"Per-cell Macro AUC: {per_cell_macro_auc:.4f}"
        )


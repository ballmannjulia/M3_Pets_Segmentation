import os
import glob
import random

import numpy as np
import cv2
from sklearn.cluster import KMeans
from tqdm import tqdm

IMG_SIZE = 256  # tamanho fixo para redimensionar imagens/máscaras


def list_image_mask_pairs(root_dir):
    """
    Lista pares (imagem, máscara) no formato do Oxford-IIIT Pet.

    Espera:
      root_dir/images/*.jpg
      root_dir/annotations/trimaps/*.png
    """
    img_dir = os.path.join(root_dir, "images")
    mask_dir = os.path.join(root_dir, "annotations", "trimaps")

    img_paths = sorted(glob.glob(os.path.join(img_dir, "*.jpg")))
    pairs = []

    for img_path in img_paths:
        fname = os.path.splitext(os.path.basename(img_path))[0]
        mask_path = os.path.join(mask_dir, fname + ".png")
        if os.path.exists(mask_path):
            pairs.append((img_path, mask_path))

    if not pairs:
        raise RuntimeError(
            f"Nenhum par imagem/máscara encontrado em {root_dir}. "
            f"Verifique se existem 'images/*.jpg' e 'annotations/trimaps/*.png'."
        )
    return pairs


def load_image_and_mask(img_path, mask_path, size=IMG_SIZE):
    """
    Carrega imagem BGR e máscara trimap, redimensiona e
    converte a máscara para binária (pet vs fundo).

    Trimap Oxford-IIIT Pet:
      1 = pet
      2 = fundo
      3 = borda (ambígua)

    Aqui, consideramos pet = {1, 3}, fundo = 2.
    """
    img = cv2.imread(img_path, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Não consegui ler a imagem: {img_path}")

    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise ValueError(f"Não consegui ler a máscara: {mask_path}")

    # Redimensiona imagem e máscara
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    mask = cv2.resize(mask, (size, size), interpolation=cv2.INTER_NEAREST)

    # Máscara binária: 1 = pet (corpo + borda), 0 = fundo
    bin_mask = np.zeros_like(mask, dtype=np.uint8)
    bin_mask[(mask == 1) | (mask == 3)] = 1

    return img, bin_mask


def kmeans_segmentation(img_bgr, k=3):
    """
    Segmentação não supervisionada com K-Means no espaço de cores Lab.

    Retorna:
      labels_img: matriz (H, W) com rótulos de 0 a k-1.
    """
    h, w, _ = img_bgr.shape

    # Converte BGR -> Lab, que é mais "perceptual" para cores
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    X = lab.reshape(-1, 3).astype(np.float32)

    # K-Means
    kmeans = KMeans(n_clusters=k, random_state=0, n_init=3)
    labels = kmeans.fit_predict(X)

    labels_img = labels.reshape(h, w)
    return labels_img


def choose_pet_cluster_from_gt(cluster_labels, gt_mask):
    """
    Dado o mapa de clusters (0..k-1) e a máscara ground-truth,
    escolhe o cluster que melhor representa o pet usando IoU.
    """
    k = int(cluster_labels.max()) + 1
    ious = []

    for c in range(k):
        pred_c = (cluster_labels == c).astype(np.uint8)
        inter = np.logical_and(pred_c == 1, gt_mask == 1).sum()
        union = np.logical_or(pred_c == 1, gt_mask == 1).sum()

        if union == 0:
            iou = 0.0
        else:
            iou = inter / union

        ious.append(iou)

    pet_cluster = int(np.argmax(ious))
    return pet_cluster, ious


def postprocess_mask(mask_bin):
    """
    Pós-processamento morfológico simples:
      - abertura para remover ruídos
      - fechamento para preencher pequenos buracos
    """
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask_bin.astype(np.uint8),
                            cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    return mask


def compute_iou_dice(pred, gt):
    """
    Calcula IoU e Dice entre máscara prevista e ground-truth.
    """
    pred = pred.astype(bool)
    gt = gt.astype(bool)

    inter = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()

    if union == 0:
        iou = 1.0
    else:
        iou = inter / union

    denom = pred.sum() + gt.sum()
    if denom == 0:
        dice = 1.0
    else:
        dice = 2 * inter / denom

    return iou, dice


def save_overlay(img_bgr, gt_mask, pred_mask, out_path):
    """
    Salva uma imagem lado a lado:
      [original | GT (verde) | Pred (vermelho)]
    """
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    color_gt = img_rgb.copy()
    color_pred = img_rgb.copy()

    gt_bool = gt_mask.astype(bool)
    pred_bool = pred_mask.astype(bool)

    # GT em verde
    color_gt[gt_bool] = [0, 255, 0]
    # Pred em vermelho
    color_pred[pred_bool] = [255, 0, 0]

    concat = np.concatenate([img_rgb, color_gt, color_pred], axis=1)
    concat_bgr = cv2.cvtColor(concat, cv2.COLOR_RGB2BGR)
    cv2.imwrite(out_path, concat_bgr)


def main(data_root, out_dir, num_images=None):
    os.makedirs(out_dir, exist_ok=True)

    pairs = list_image_mask_pairs(data_root)

    if num_images is not None:
        pairs = pairs[:num_images]

    random.seed(42)
    random.shuffle(pairs)

    n = len(pairs)
    n_train = int(0.7 * n)
    n_val = int(0.15 * n)

    train_pairs = pairs[:n_train]
    val_pairs = pairs[n_train:n_train + n_val]
    test_pairs = pairs[n_train + n_val:]

    print(f"Total de imagens: {n}")
    print(f"Train: {len(train_pairs)}, Val: {len(val_pairs)}, Test: {len(test_pairs)}")

    all_iou = []
    all_dice = []

    print("\nRodando baseline K-Means no conjunto de TESTE...")
    for i, (img_path, mask_path) in enumerate(tqdm(test_pairs, desc="Test images")):
        img, gt = load_image_and_mask(img_path, mask_path)

        cluster_labels = kmeans_segmentation(img, k=3)
        pet_cluster, ious = choose_pet_cluster_from_gt(cluster_labels, gt)

        pred = (cluster_labels == pet_cluster).astype(np.uint8)
        pred = postprocess_mask(pred)

        iou, dice = compute_iou_dice(pred, gt)
        all_iou.append(iou)
        all_dice.append(dice)

        # Salva algumas visualizações
        if i < 10:
            fname = os.path.splitext(os.path.basename(img_path))[0]
            out_path = os.path.join(out_dir, f"{fname}_viz.png")
            save_overlay(img, gt, pred, out_path)

    print(f"\nResultados no TESTE (baseline K-Means):")
    print(f"mIoU : {np.mean(all_iou):.3f}")
    print(f"Dice: {np.mean(all_dice):.3f}")
    print(f"Algumas visualizações foram salvas em: {out_dir}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data_root",
        type=str,
        default="data",
        help="Pasta raiz com 'images/' e 'annotations/trimaps/'."
    )

    parser.add_argument(
        "--out_dir",
        type=str,
        default="outputs",
        help="Pasta para salvar visualizações."
    )

    parser.add_argument(
        "--num_images",
        type=int,
        default=None,
        help="Limitar nº total de imagens usadas (para testar mais rápido)."
    )

    args = parser.parse_args()
    main(args.data_root, args.out_dir, args.num_images)

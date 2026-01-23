import os
import cv2
import numpy as np
import skfuzzy as fuzz
from glob import glob
from tqdm import tqdm
import time
import pandas as pd
import random

# --- KONFIGURACJA ---
DATASET_ROOT = "brisc2025/segmentation_task/train"
output_dir = "fcm_tuning_results"
os.makedirs(output_dir, exist_ok=True)

random.seed(42)


# --- 1. ŁADOWANIE DANYCH ---

def get_balanced_dataset(dataset_root, split='train', samples_per_view=100):
    images_dir = os.path.join(dataset_root, 'images')

    view_patterns = {
        'Axial': 'ax',
        'Coronal': 'co',
        'Sagittal': 'sa'
    }

    selected_paths = []

    print(f"--- Kompletowanie zbioru danych ({samples_per_view} na perspektywę) ---")

    for view_name, keyword in view_patterns.items():
        pattern = os.path.join(images_dir, f"brisc2025_{split}_*.jpg")
        all_files = glob(pattern)

        view_files = [f for f in all_files if keyword in os.path.basename(f).lower()]

        count = len(view_files)
        if count == 0:
            print(f"⚠️ OSTRZEŻENIE: Nie znaleziono plików dla {view_name} ({keyword})!")
            continue

        if count > samples_per_view:
            sampled_files = random.sample(view_files, samples_per_view)
        else:
            sampled_files = view_files

        for p in sampled_files:
            # Zapisujemy TUPLĘ: (ścieżka, nazwa_perspektywy)
            selected_paths.append((p, view_name))

        print(f" -> {view_name}: Pobrano {len(sampled_files)} (z dostępnych {count})")

    return selected_paths


def load_image_from_path(img_path):
    masks_dir = img_path.replace('images', 'masks').rsplit(os.sep, 1)[0]
    filename = os.path.basename(img_path)
    mask_filename = filename.replace('.jpg', '.png')
    mask_path = os.path.join(masks_dir, mask_filename)

    image = cv2.imread(img_path, 0)
    mask = cv2.imread(mask_path, 0)
    return image, mask


# --- 2. MINIMALNY PREPROCESSING ---

def get_head_contour_mask(image):
    ret, thresh = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours: return image, np.zeros_like(image)

    largest_contour = max(contours, key=cv2.contourArea)
    hull = cv2.convexHull(largest_contour)

    head_mask = np.zeros_like(image)
    cv2.drawContours(head_mask, [hull], -1, 255, thickness=cv2.FILLED)
    head_only_image = cv2.bitwise_and(image, image, mask=head_mask)

    return head_only_image, head_mask



def preprocessing_pipeline(original_image):
    head_only_raw, head_mask_binary = get_head_contour_mask(original_image)

    return head_only_raw, head_mask_binary


# --- 3. EKSTRAKCJA CECH ---

def extract_features(image, mask, weights):
    # Tutaj weights są już przekazywane konkretne dla danej perspektywy

    img_float = image.astype(float) / 255.0
    valid_pixels = img_float[mask > 0]
    mean_val = np.mean(valid_pixels) if len(valid_pixels) > 0 else 0.5

    # 1. Deviation
    feature_deviation = np.abs(img_float - mean_val)
    feature_deviation = cv2.normalize(feature_deviation, None, 0, 1, cv2.NORM_MINMAX)
    feature_deviation = feature_deviation.reshape(-1) * weights['deviation']

    # 2. Gradient
    sobelx = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=3)
    feature_gradient = np.sqrt(sobelx ** 2 + sobely ** 2)
    feature_gradient = cv2.normalize(feature_gradient, None, 0, 1, cv2.NORM_MINMAX)
    feature_gradient = feature_gradient.reshape(-1) * weights['gradient']

    # 3. Texture
    mean = cv2.blur(image.astype(float), (5, 5))
    mean_sq = cv2.blur(image.astype(float) ** 2, (5, 5))
    variance = mean_sq - mean ** 2
    variance[variance < 0] = 0
    feature_texture = np.sqrt(variance)
    feature_texture = cv2.normalize(feature_texture, None, 0, 1, cv2.NORM_MINMAX)
    feature_texture = feature_texture.reshape(-1) * weights['texture']

    # 4. Współrzędne
    rows, cols = image.shape
    y_coords, x_coords = np.mgrid[0:rows, 0:cols]
    feature_y = (y_coords / float(rows)).reshape(-1) * weights['y']
    feature_x = (x_coords / float(cols)).reshape(-1) * weights['x']

    features_matrix = np.stack([
        feature_deviation, feature_gradient, feature_texture, feature_y, feature_x
    ], axis=1)

    return features_matrix


def calculate_metrics(mask_pred, mask_gt):
    intersection = np.sum((mask_pred > 0) & (mask_gt > 0))
    vol_sum = np.sum(mask_pred > 0) + np.sum(mask_gt > 0)
    if vol_sum == 0: return 1.0, 1.0
    dice = (2.0 * intersection) / vol_sum
    return dice, 0.0


# --- 4. FCM ---

def segment_fcm_masked(pixel_features, mask, original_shape, n_clusters, m, max_iter=30):
    mask_flat = mask.reshape(-1)
    tissue_indices = np.where(mask_flat > 0)[0]

    if len(tissue_indices) == 0:
        return np.zeros(original_shape), None

    tissue_features = pixel_features[tissue_indices].T

    try:
        cntr, u, _, _, _, _, _ = fuzz.cluster.cmeans(
            tissue_features, c=n_clusters, m=m, error=0.005, maxiter=max_iter, init=None
        )
    except Exception:
        return np.zeros(original_shape), None

    cluster_labels = np.argmax(u, axis=0)
    final_labels_flat = np.full(mask_flat.shape, -1, dtype=int)
    final_labels_flat[tissue_indices] = cluster_labels

    return final_labels_flat.reshape(original_shape), u


# --- 5. TUNING Z DYNAMICZNYMI WAGAMI ---

def run_multi_perspective_tuning(dataset_root, samples_per_view=100):
    # Parametry Grid Search (C i M)
    c_candidates = [2, 3, 4, 5, 6]
    m_candidates = [1.5, 1.8, 2.0, 2.2, 2.5]

    # --- DEFINICJA WAG DLA POSZCZEGÓLNYCH PERSPEKTYW ---
    perspective_weights = {
        'Axial': {'deviation': 2.5, 'gradient': 0.6, 'texture': 1.0, 'y': 0.0, 'x': 0.0},
        'Coronal': {'deviation': 4.5, 'gradient': 0.6, 'texture': 1.0, 'y': 0.0, 'x': 0.0},
        'Sagittal': {'deviation': 3.0, 'gradient': 0.6, 'texture': 1.0, 'y': 0.0, 'x': 0.0}
    }

    # 1. Pobieranie danych
    dataset = get_balanced_dataset(dataset_root, samples_per_view=samples_per_view)

    if not dataset:
        print("Brak danych. Koniec.")
        return

    full_results = []
    total_iterations = len(c_candidates) * len(m_candidates)

    print(f"\n--- START TUNINGU FCM Z RÓŻNYMI WAGAMI (Total images: {len(dataset)}) ---")

    comb_counter = 0
    for n_clusters in c_candidates:
        for m in m_candidates:
            comb_counter += 1
            print(f"[{comb_counter}/{total_iterations}] Parametry: C={n_clusters}, M={m} ...")

            start_time = time.time()

            # Iterujemy po obrazach. Zmienna view_type mówi nam, czy to Axial/Coronal/Sagittal
            for img_path, view_type in tqdm(dataset, leave=False, desc="Processing batch"):
                image, mask_gt = load_image_from_path(img_path)
                if image is None: continue

                # A. Pipeline
                final_img, final_mask = preprocessing_pipeline(image)

                # B. Cechy - DOBIERAMY WAGI NA PODSTAWIE PERSPEKTYWY
                current_weights = perspective_weights.get(view_type)

                # Zabezpieczenie na wypadek błędu w nazewnictwie
                if current_weights is None:
                    # Domyślne (fallback)
                    current_weights = {'deviation': 3.0, 'gradient': 0.5, 'texture': 1.0, 'y': 0.0, 'x': 0.0}

                features = extract_features(final_img, final_mask, weights=current_weights)

                # C. Segmentacja
                seg_labels, _ = segment_fcm_masked(
                    features, final_mask, final_img.shape,
                    n_clusters=n_clusters, m=m
                )

                if seg_labels is None: continue

                # D. Ewaluacja (Oracle)
                best_dice = 0
                for k in range(n_clusters):
                    cluster_mask = (seg_labels == k).astype(np.uint8) * 255
                    dice, _ = calculate_metrics(cluster_mask, mask_gt)
                    if dice > best_dice:
                        best_dice = dice

                # Zapisujemy wynik
                full_results.append({
                    'View': view_type,
                    'Clusters (c)': n_clusters,
                    'Fuzziness (m)': m,
                    'Dice': best_dice,
                    # Opcjonalnie zapiszmy użyte wagi dla pewności
                    'Used Weight Dev': current_weights['deviation']
                })

            elapsed = time.time() - start_time

    # --- ANALIZA WYNIKÓW ---
    print("\n" + "=" * 50)
    print(" ANALIZA WYNIKÓW PO PERSPEKTYWACH (WEIGHTED) ")
    print("=" * 50)

    df = pd.DataFrame(full_results)

    # Grupowanie po Perspektywie i Parametrach
    grouped = df.groupby(['View', 'Clusters (c)', 'Fuzziness (m)'])['Dice'].mean().reset_index()

    perspectives = df['View'].unique()

    for view in perspectives:
        view_data = grouped[grouped['View'] == view]
        best_row = view_data.loc[view_data['Dice'].idxmax()]

        best_c = int(best_row['Clusters (c)'])
        best_m = best_row['Fuzziness (m)']
        best_dice = best_row['Dice']

        print(f"\n🔹 {view.upper()} (Waga Deviation: {perspective_weights[view]['deviation']}):")
        print(f"   Najlepsze: Clusters = {best_c}, M = {best_m}")
        print(f"   Średni Dice: {best_dice:.4f}")

        print("   Top 3 konfiguracje:")
        top3 = view_data.sort_values(by='Dice', ascending=False).head(3)
        print(top3.to_string(index=False))

    csv_path = os.path.join(output_dir, 'tuning_results_weighted.csv')
    grouped.to_csv(csv_path, index=False)
    print(f"\nPełne wyniki zapisano w: {csv_path}")


if __name__ == "__main__":
    run_multi_perspective_tuning(DATASET_ROOT, samples_per_view=100)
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
DATASET_ROOT = "brisc2025/segmentation_task/train"  # Upewnij się, że ścieżka jest poprawna
output_dir = "fcm_tuning_results"
os.makedirs(output_dir, exist_ok=True)


# --- 1. ŁADOWANIE DANYCH ---

def get_perspective_image_paths(dataset_root, split='train', keyword='ax'):
    images_dir = os.path.join(dataset_root, 'images')
    pattern = os.path.join(images_dir, f"brisc2025_{split}_*.jpg")
    all_paths = sorted(glob(pattern))

    # Szukamy słowa kluczowego w nazwie pliku
    axial_paths = [p for p in all_paths if keyword.lower() in os.path.basename(p).lower()]

    if not axial_paths:
        print(f"UWAGA: Nie znaleziono plików z '{keyword}'. Zwracam wszystkie.")
        return all_paths

    print(f"Znaleziono {len(axial_paths)} obrazów dla perspektywy '{keyword}'.")
    return axial_paths


def load_image_from_path(img_path):
    """Ładuje parę obraz + maska z konkretnej ścieżki."""
    # Zakładamy strukturę folderów .../images/plik.jpg oraz .../masks/plik.png
    masks_dir = img_path.replace('images', 'masks').rsplit(os.sep, 1)[0]

    filename = os.path.basename(img_path)
    # Czasem maski są .png, czasem .jpg - bezpieczna zamiana
    mask_filename = filename.replace('.jpg', '.png')
    mask_path = os.path.join(masks_dir, mask_filename)

    image = cv2.imread(img_path, 0)
    mask = cv2.imread(mask_path, 0)
    return image, mask


# --- 2. PRZETWARZANIE OBRAZU ---

def get_head_contour_mask(image):
    """
    Tworzy maskę binarną obejmującą całą głowę (czaszka + środek),
    odcinając jedynie czarne tło.
    """
    # 1. Binaryzacja
    ret, thresh = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # 2. Znajdowanie konturów
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        # Zabezpieczenie na wypadek całkiem czarnego obrazu
        return image, np.zeros_like(image)

    # 3. Znajdź największy kontur (zakładamy, że to głowa)
    largest_contour = max(contours, key=cv2.contourArea)

    # 4. Otoczka wypukła (Convex Hull)
    # Wygładza kształt i łata ewentualne dziury przy krawędzi czaszki
    hull = cv2.convexHull(largest_contour)

    # 5. Rysowanie pełnej maski
    head_mask = np.zeros_like(image)
    cv2.drawContours(head_mask, [hull], -1, 255, thickness=cv2.FILLED)

    # 6. Nałożenie maski na obraz (tło staje się idealnie czarne)
    head_only_image = cv2.bitwise_and(image, image, mask=head_mask)

    return head_only_image, head_mask


def skull_strip_contour(image, debug_mode=False):
    """
    WERSJA NAPRAWIONA: Hulling + Peeling (Obieranie).
    1. Naprawiamy czaszkę (Hulling).
    2. Tworzymy pełną maskę głowy.
    3. Agresywnie erodujemy ("obieramy"), żeby usunąć czaszkę i zostawić mózg.
    """

    # 1. Binaryzacja (Otsu)
    ret, thresh = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # 2. HULLING (Tworzenie maski CAŁEJ GŁOWY)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours: return image, np.zeros_like(image)

    largest_contour = max(contours, key=cv2.contourArea)
    hull = cv2.convexHull(largest_contour)

    # Tworzymy litą maskę głowy (Mózg + Czaszka razem)
    head_mask = np.zeros_like(image)
    cv2.drawContours(head_mask, [hull], -1, 255, thickness=cv2.FILLED)

    # 3. OBIERANIE (PEELING)
    peeling_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))

    # 10 iteracji x 2 piksele (promień kernela) = ok. 20 pikseli redukcji z każdej strony.
    brain_seed = cv2.erode(head_mask, peeling_kernel, iterations=10)

    # 4. Znajdowanie "pestki" mózgu
    contours_brain, _ = cv2.findContours(brain_seed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Fallback: Jeśli erozja zjadła wszystko (np. mała głowa), zmniejszamy siłę.
    if not contours_brain:
        brain_seed = cv2.erode(head_mask, peeling_kernel, iterations=5)
        contours_brain, _ = cv2.findContours(brain_seed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours_brain: return image, head_mask  # Ostateczność

    largest_brain_contour = max(contours_brain, key=cv2.contourArea)
    brain_seed_mask = np.zeros_like(image)
    cv2.drawContours(brain_seed_mask, [largest_brain_contour], -1, 255, thickness=cv2.FILLED)

    final_brain_mask = cv2.bitwise_and(brain_seed_mask, thresh)

    # Wypełnienie dziur w środku (komory)
    contours_final, _ = cv2.findContours(final_brain_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours_final:
        max_c = max(contours_final, key=cv2.contourArea)
        cv2.drawContours(final_brain_mask, [max_c], -1, 255, thickness=cv2.FILLED)


    skull_stripped = cv2.bitwise_and(image, image, mask=final_brain_mask)
    return skull_stripped, final_brain_mask


def use_gaussian_blur(image_to_blur):
    return cv2.GaussianBlur(image_to_blur, (5, 5), 0)


def preprocess_for_analysis(brain_image, brain_mask, threshold=30):
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    img_clahe = clahe.apply(brain_image)

    # Czyszczenie tła
    img_clahe = cv2.bitwise_and(img_clahe, img_clahe, mask=brain_mask)

    # Normalizacja
    img_norm = cv2.normalize(img_clahe, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX)

    ret, tissue_mask = cv2.threshold(img_norm, threshold, 255, cv2.THRESH_BINARY)
    # Usuwamy komory TYLKO wewnątrz mózgu
    refined_mask = cv2.bitwise_and(brain_mask, tissue_mask)

    kernel = np.ones((3, 3), np.uint8)
    refined_mask = cv2.morphologyEx(refined_mask, cv2.MORPH_OPEN, kernel, iterations=1)

    return img_norm, refined_mask


def preprocessing_pipeline(original_image):
    img_blurred = use_gaussian_blur(original_image)

    brain_only_raw, brain_mask_binary = skull_strip_contour(img_blurred)

    # head_only_raw, head_mask_binary = get_head_contour_mask(img_blurred)

    final_image_for_clustering, final_mask = preprocess_for_analysis(brain_only_raw, brain_mask_binary)

    return img_blurred, brain_only_raw, final_mask, final_image_for_clustering


# --- 3. EKSTRAKCJA CECH I METRYKI ---

def extract_features(image, mask, weights=None):
    if weights is None:
        weights = {'deviation': 1.0, 'gradient': 0.5, 'texture': 1.0, 'y': 0.05, 'x': 0.05}

    img_float = image.astype(float) / 255.0

    # Obliczamy średnią tylko z pikseli wewnątrz głowy
    brain_pixels = img_float[mask > 0]
    if len(brain_pixels) > 0:
        mean_val = np.mean(brain_pixels)
    else:
        mean_val = 0.5

    # 1. Odchylenie
    feature_deviation = np.abs(img_float - mean_val)
    feature_deviation = cv2.normalize(feature_deviation, None, 0, 1, cv2.NORM_MINMAX)
    feature_deviation = feature_deviation.reshape(-1) * weights['deviation']

    # 2. Gradienty
    sobelx = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=3)
    feature_gradient = np.sqrt(sobelx ** 2 + sobely ** 2)
    feature_gradient = cv2.normalize(feature_gradient, None, 0, 1, cv2.NORM_MINMAX)
    feature_gradient = feature_gradient.reshape(-1) * weights['gradient']

    # 3. Tekstura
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
    vol_pred = int(np.sum(mask_pred > 0))
    vol_gt = int(np.sum(mask_gt > 0))
    volume_sum = vol_pred + vol_gt

    if volume_sum == 0: return 1.0, 1.0  # Oba puste
    dice = (2.0 * intersection) / volume_sum
    return dice, 0.0  # IoU pomijam dla czytelności


# --- 4. ALGORYTM FCM ---

def segment_fcm_masked(pixel_features, mask, original_shape, n_clusters=4, m=2.0, max_iter=100):
    mask_flat = mask.reshape(-1)
    tissue_indices = np.where(mask_flat > 0)[0]

    if len(tissue_indices) == 0: return np.zeros(original_shape), None, None

    tissue_features = pixel_features[tissue_indices]
    data_for_fcm = tissue_features.T

    try:
        cntr, u, _, _, _, _, _ = fuzz.cluster.cmeans(
            data_for_fcm, c=n_clusters, m=m, error=0.005, maxiter=max_iter, init=None
        )
    except Exception:
        return np.zeros(original_shape), None, None

    cluster_labels = np.argmax(u, axis=0)
    final_labels_flat = np.full(mask_flat.shape, -1, dtype=int)
    final_labels_flat[tissue_indices] = cluster_labels
    segmented_mask = final_labels_flat.reshape(original_shape)

    return segmented_mask, u, cntr


# --- 5. LOGIKA TUNINGU (GRID SEARCH) ---

def run_axial_tuning(dataset_root, sample_size=30):
    # --- USTAWIENIA TUNINGU ---
    c_candidates = [2, 3, 4, 5, 6]
    m_candidates = [1.5, 1.8, 2.0, 2.2, 2.5]

    # Wagi pod Axial
    axial_weights = {'deviation': 7.5, 'gradient': 0.5, 'texture': 1.0, 'y': 0.0, 'x': 0.0}

    axial_paths = get_perspective_image_paths(dataset_root, keyword='ax')

    if len(axial_paths) > sample_size:
        print(f"Losowanie {sample_size} próbek z {len(axial_paths)} dostępnych...")
        test_paths = random.sample(axial_paths, sample_size)
    else:
        test_paths = axial_paths

    results = []
    print(f"\n--- START TUNINGU FCM NA {len(test_paths)} OBRAZACH AX ---")

    total_combinations = len(c_candidates) * len(m_candidates)
    curr_comb = 0

    for n_clusters in c_candidates:
        for m in m_candidates:
            curr_comb += 1
            print(f"[{curr_comb}/{total_combinations}] Parametry: C={n_clusters}, M={m} ...")

            dice_scores = []
            start_time = time.time()

            for img_path in tqdm(test_paths, leave=False):
                image, mask_gt = load_image_from_path(img_path)
                if image is None: continue

                # A. Preprocessing (Head Contour Mask)
                _, _, final_mask, final_img = preprocessing_pipeline(image)

                # B. Cechy
                features = extract_features(final_img, final_mask, weights=axial_weights)

                # C. Segmentacja (Tylko wewnątrz maski)
                seg_labels, _, _ = segment_fcm_masked(
                    features, final_mask, final_img.shape,
                    n_clusters=n_clusters, m=m, max_iter=30
                )

                # D. Ewaluacja
                best_dice_local = 0
                for k in range(n_clusters):
                    cluster_mask = (seg_labels == k).astype(np.uint8) * 255
                    dice, _ = calculate_metrics(cluster_mask, mask_gt)
                    if dice > best_dice_local:
                        best_dice_local = dice

                dice_scores.append(best_dice_local)

            avg_dice = np.mean(dice_scores) if dice_scores else 0
            elapsed = time.time() - start_time

            results.append({
                'Clusters (c)': n_clusters,
                'Fuzziness (m)': m,
                'Avg Dice': round(avg_dice, 4),
                'Time (s)': round(elapsed, 1)
            })

            print(f"   -> Średni Dice: {avg_dice:.4f}")

    df = pd.DataFrame(results)
    df = df.sort_values(by='Avg Dice', ascending=False)

    print("\n" + "=" * 40)
    print(" WYNIKI TUNINGU (AX) ")
    print("=" * 40)
    print(df.to_string(index=False))

    best_params = df.iloc[0]
    print("\n" + "=" * 40)
    print(f"🏆 NAJLEPSZE: Clusters={int(best_params['Clusters (c)'])}, M={best_params['Fuzziness (m)']}")
    print("=" * 40)

    df.to_csv(os.path.join(output_dir, 'tuning_results_axial_contour.csv'), index=False)


if __name__ == "__main__":
    # Upewnij się, że ścieżka jest poprawna
    run_axial_tuning(DATASET_ROOT, sample_size=100)
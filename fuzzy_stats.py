import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from glob import glob
import skfuzzy as fuzz
from tqdm import tqdm  # Pasek postępu

# --- KONFIGURACJA ---
DATASET_ROOT = "brisc2025/segmentation_task/train"


# --- 1. FUNKCJE POMOCNICZE DO PLIKÓW ---

def get_file_paths(dataset_root, keyword='ax'):
    """Pobiera wszystkie ścieżki do obrazów i filtruje tylko te z 'keyword'."""
    images_dir = os.path.join(dataset_root, 'images')
    # Pobieramy wszystko
    pattern = os.path.join(images_dir, "brisc2025_train_*.jpg")
    all_files = sorted(glob(pattern))

    # Filtrowanie: tylko te, które mają 'keyword' w nazwie (bez względu na wielkość liter)
    axial_files = [f for f in all_files if keyword in os.path.basename(f).lower()]

    if not axial_files:
        raise FileNotFoundError("Nie znaleziono plików AXIAL.")

    return axial_files


def load_image_pair_from_path(img_path, dataset_root):
    """Ładuje obraz i maskę na podstawie konkretnej ścieżki do pliku jpg."""
    masks_dir = os.path.join(dataset_root, 'masks')

    filename = os.path.basename(img_path)
    mask_filename = filename.replace('.jpg', '.png')
    mask_path = os.path.join(masks_dir, mask_filename)

    if not os.path.exists(mask_path):
        return None, None, filename  # Brak maski GT

    image = cv2.imread(img_path, 0)
    mask = cv2.imread(mask_path, 0)

    return image, mask, filename


# --- 2. PREPROCESSING I ALGORYTMY ---

def skull_strip_contour(image):
    ret, thresh = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours: return image, np.zeros_like(image)

    largest_contour = max(contours, key=cv2.contourArea)
    hull = cv2.convexHull(largest_contour)

    head_mask = np.zeros_like(image)
    cv2.drawContours(head_mask, [hull], -1, 255, thickness=cv2.FILLED)

    peeling_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    brain_seed = cv2.erode(head_mask, peeling_kernel, iterations=10)

    contours_brain, _ = cv2.findContours(brain_seed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours_brain:
        brain_seed = cv2.erode(head_mask, peeling_kernel, iterations=5)
        contours_brain, _ = cv2.findContours(brain_seed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours_brain: return image, head_mask

    largest_brain_contour = max(contours_brain, key=cv2.contourArea)
    brain_seed_mask = np.zeros_like(image)
    cv2.drawContours(brain_seed_mask, [largest_brain_contour], -1, 255, thickness=cv2.FILLED)

    final_brain_mask = cv2.bitwise_and(brain_seed_mask, thresh)

    contours_final, _ = cv2.findContours(final_brain_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours_final:
        max_c = max(contours_final, key=cv2.contourArea)
        cv2.drawContours(final_brain_mask, [max_c], -1, 255, thickness=cv2.FILLED)

    skull_stripped = cv2.bitwise_and(image, image, mask=final_brain_mask)
    return skull_stripped, final_brain_mask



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


def extract_features(image, mask, weights=None):
    if weights is None:
        weights = {'deviation': 7.5, 'gradient': 0.5, 'texture': 1.0, 'y': 0.0, 'x': 0.0}

    img_float = image.astype(float) / 255.0
    brain_pixels = img_float[mask > 0]

    if len(brain_pixels) > 0:
        mean_brain_val = np.mean(brain_pixels)
    else:
        mean_brain_val = 0.5

    feature_deviation = np.abs(img_float - mean_brain_val)
    feature_deviation = cv2.normalize(feature_deviation, None, 0, 1, cv2.NORM_MINMAX)
    feature_deviation = feature_deviation.reshape(-1) * weights['deviation']

    sobelx = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=3)
    feature_gradient = np.sqrt(sobelx ** 2 + sobely ** 2)
    feature_gradient = cv2.normalize(feature_gradient, None, 0, 1, cv2.NORM_MINMAX)
    feature_gradient = feature_gradient.reshape(-1) * weights['gradient']

    mean = cv2.blur(image.astype(float), (5, 5))
    mean_sq = cv2.blur(image.astype(float) ** 2, (5, 5))
    variance = mean_sq - mean ** 2
    variance[variance < 0] = 0
    feature_texture = np.sqrt(variance)
    feature_texture = cv2.normalize(feature_texture, None, 0, 1, cv2.NORM_MINMAX)
    feature_texture = feature_texture.reshape(-1) * weights['texture']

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
    union = vol_pred + vol_gt - intersection

    dice = (2.0 * intersection) / volume_sum if volume_sum > 0 else 0.0
    iou = intersection / union if union > 0 else 0.0

    if volume_sum == 0:
        dice = 1.0
        iou = 1.0

    return dice, iou


def use_gaussian_blur(image_to_blur):
    return cv2.GaussianBlur(image_to_blur, (5, 5), 0)


def preprocess_for_analysis(brain_image, brain_mask, threshold=30):
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    img_clahe = clahe.apply(brain_image)
    img_clahe = cv2.bitwise_and(img_clahe, img_clahe, mask=brain_mask)
    img_norm = cv2.normalize(img_clahe, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX)
    ret, tissue_mask = cv2.threshold(img_norm, threshold, 255, cv2.THRESH_BINARY)
    refined_mask = cv2.bitwise_and(brain_mask, tissue_mask)
    kernel = np.ones((3, 3), np.uint8)
    refined_mask = cv2.morphologyEx(refined_mask, cv2.MORPH_OPEN, kernel, iterations=1)
    return img_norm, refined_mask


def preprocessing_pipeline(original_image):
    img_blurred = use_gaussian_blur(original_image)
    brain_only_raw, brain_mask_binary = skull_strip_contour(img_blurred)
    final_image_for_clustering, final_mask = preprocess_for_analysis(brain_only_raw, brain_mask_binary)
    return img_blurred, brain_only_raw, final_mask, final_image_for_clustering


def preprocessing_pipeline_light(original_image):
    head_only_raw, head_mask_binary = get_head_contour_mask(original_image)

    return head_only_raw, head_mask_binary


def segment_fcm_masked(pixel_features, mask, original_shape, n_clusters=4, m=1.5, max_iter=100):
    mask_flat = mask.reshape(-1)
    tissue_indices = np.where(mask_flat > 0)[0]

    if len(tissue_indices) == 0:
        return np.zeros(original_shape), None, None

    tissue_features = pixel_features[tissue_indices]
    data_for_fcm = tissue_features.T

    try:
        cntr, u, _, _, _, _, _ = fuzz.cluster.cmeans(
            data_for_fcm, c=n_clusters, m=m, error=0.005, maxiter=max_iter, init=None
        )
    except Exception:
        # Obsługa błędu gdy FCM nie zbiegnie lub dane są puste
        return np.zeros(original_shape), None, None

    cluster_labels = np.argmax(u, axis=0)
    final_labels_flat = np.full(mask_flat.shape, -1, dtype=int)
    final_labels_flat[tissue_indices] = cluster_labels
    segmented_mask = final_labels_flat.reshape(original_shape)

    probability_maps = np.zeros((original_shape[0], original_shape[1], n_clusters))
    for i in range(n_clusters):
        temp_map = np.zeros(mask_flat.shape)
        temp_map[tissue_indices] = u[i, :]
        probability_maps[:, :, i] = temp_map.reshape(original_shape)

    return segmented_mask, probability_maps, cntr


def postprocess_tumor_mask(mask_binary):
    kernel_noise = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask_clean = cv2.morphologyEx(mask_binary, cv2.MORPH_OPEN, kernel_noise, iterations=1)

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask_clean, connectivity=8)

    if num_labels < 2:
        return mask_clean

    largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    tumor_mask = np.zeros_like(mask_clean)
    tumor_mask[labels == largest_label] = 255

    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    tumor_mask = cv2.morphologyEx(tumor_mask, cv2.MORPH_CLOSE, kernel_close, iterations=8)
    tumor_mask = cv2.dilate(tumor_mask, kernel_noise, iterations=5)

    return tumor_mask


# --- GŁÓWNA FUNKCJA ---

def main_full_dataset_stats():
    # Ustawienia FCM
    # N_CLUSTERS = 4
    # FUZZINESS_M = 1.5
    # weights = {'deviation': 7.5, 'gradient': 0.5, 'texture': 1.0, 'y': 0.0, 'x': 0.0}

    perspective_configurations = {
        # 'OptAxial': {'keyword': 'ax', 'n_clusters': 4, 'fuzziness': 1.5, 'deviation': 7.5, 'gradient': 0.5, 'texture': 1.0, 'y': 0.0, 'x': 0.0},
        'Axial': {'keyword': 'ax', 'n_clusters': 5, 'fuzziness': 1.5, 'deviation': 2.5, 'gradient': 0.6, 'texture': 1.0, 'y': 0.0, 'x': 0.0},
        'Coronal': {'keyword': 'co', 'n_clusters': 6, 'fuzziness': 1.8, 'deviation': 4.5, 'gradient': 0.6, 'texture': 1.0, 'y': 0.0, 'x': 0.0},
        'Sagittal': {'keyword': 'sa', 'n_clusters': 6, 'fuzziness': 1.8, 'deviation': 3.0, 'gradient': 0.6, 'texture': 1.0, 'y': 0.0, 'x': 0.0}
    }

    for view_name, config in perspective_configurations.items():
        print("\n" + "#" * 50)
        print(f" PRZETWARZANIE: {view_name.upper()}")
        print(f" Params: C={config['n_clusters']}, M={config['fuzziness']}")
        print(f" Weights: Dev={config['deviation']}, Grad={config['gradient']}, Tex={config['texture']}")
        print("#" * 50)

        # 1. Pobierz pliki dla danej perspektywy
        files = get_file_paths(DATASET_ROOT, config['keyword'])
        if not files:
            continue

        print(f" -> Liczba obrazów: {len(files)}")

        # 2. Przygotuj wagi
        current_weights = {
            'deviation': config['deviation'],
            'gradient': config['gradient'],
            'texture': config['texture'],
            'y': config['y'],
            'x': config['x']
        }

        view_scores = []
        skipped_count = 0

        # 3. Pętla przetwarzania obrazów
        for img_path in tqdm(files, desc=f"Segmentacja {view_name}"):
            image, mask_gt, filename = load_image_pair_from_path(img_path, DATASET_ROOT)

            if image is None or mask_gt is None:
                skipped_count += 1
                continue

            try:
                if view_name == "OptAxial":
                    _, _, final_mask, final_img = preprocessing_pipeline(image)
                # A. Lekki Preprocessing (Tylko kontur)
                else:
                    final_img, final_mask = preprocessing_pipeline_light(image)

                if np.sum(final_mask) == 0:
                    view_scores.append(0.0)
                    continue

                # B. Ekstrakcja Cech (z wagami dla tej perspektywy)
                features = extract_features(final_img, final_mask, current_weights)

                # C. FCM
                seg_labels, _, _ = segment_fcm_masked(
                    features, final_mask, final_img.shape,
                    n_clusters=config['n_clusters'], m=config['fuzziness']
                )

                if seg_labels is None:
                    view_scores.append(0.0)
                    continue

                # D. Wybór najlepszego klastra (Oracle)
                best_dice = 0.0
                for i in range(config['n_clusters']):
                    raw_cluster_mask = (seg_labels == i).astype(np.uint8) * 255

                    # Post-processing (LCC)
                    processed_mask = postprocess_tumor_mask(raw_cluster_mask)

                    dice, _ = calculate_metrics(processed_mask, mask_gt)
                    if dice > best_dice:
                        best_dice = dice

                view_scores.append(best_dice)

            except Exception as e:
                print(f"Error {filename}: {e}")
                skipped_count += 1
                view_scores.append(0.0)

        # 4. Raport dla danej perspektywy
        if view_scores:
            scores_arr = np.array(view_scores)
            print(f"\n📊 WYNIKI: {view_name}")
            print(f"   Średnia: {np.mean(scores_arr):.4f}")
            print(f"   Mediana: {np.median(scores_arr):.4f}")
            print(f"   Max:     {np.max(scores_arr):.4f}")
            print(f"   Min:     {np.min(scores_arr):.4f}")
            print(f"   Std Dev: {np.std(scores_arr):.4f}")
            print(f"   Pominięte: {skipped_count}")
        else:
            print("   Brak wyników.")

    # # 1. Pobierz listę plików konkretnej perspektywy
    # try:
    #     axial_files = get_file_paths(DATASET_ROOT, 'ax')
    #     print(f"Znaleziono {len(axial_files)} obrazów typu AXIAL.")
    #     coronal_files = get_file_paths(DATASET_ROOT, 'co')
    #     print(f"Znaleziono {len(coronal_files)} obrazów typu CORONAL.")
    #     sagittal_files = get_file_paths(DATASET_ROOT, 'sa')
    #     print(f"Znaleziono {len(sagittal_files)} obrazów typu SAGITTAL.")
    # except Exception as e:
    #     print(e)
    #     return
    #
    # # Kontener na wyniki
    # all_dice_scores = []
    #
    # # Licznik błędów/pominięć
    # skipped_count = 0
    #
    #
    # print("Rozpoczynam przetwarzanie całego zbioru...")
    #
    # # Używamy tqdm do paska postępu
    # for img_path in tqdm(axial_files, desc="Segmentacja"):
    #
    #     # Ładowanie
    #     image, mask_gt, filename = load_image_pair_from_path(img_path, DATASET_ROOT)
    #
    #     if image is None or mask_gt is None:
    #         skipped_count += 1
    #         continue
    #
    #     # Pipeline
    #     try:
    #         img_blurred, brain_only_raw, brain_mask_binary, final_img = preprocessing_pipeline(image)
    #
    #         # Jeśli maska mózgu jest pusta, pomiń
    #         if np.sum(brain_mask_binary) == 0:
    #             all_dice_scores.append(0.0)
    #             continue
    #
    #         features = extract_features(final_img, brain_mask_binary, weights)
    #
    #         seg_labels, prob_maps, centers = segment_fcm_masked(
    #             features, brain_mask_binary, final_img.shape,
    #             n_clusters=N_CLUSTERS, m=FUZZINESS_M
    #         )
    #
    #         # Jeśli FCM zwrócił błąd
    #         if seg_labels is None:
    #             all_dice_scores.append(0.0)
    #             continue
    #
    #         # Wybór najlepszego klastra
    #         best_dice = 0.0
    #
    #         for i in range(N_CLUSTERS):
    #             raw_cluster_mask = (seg_labels == i).astype(np.uint8) * 255
    #             processed_mask = postprocess_tumor_mask(raw_cluster_mask)
    #             dice, _ = calculate_metrics(processed_mask, mask_gt)
    #
    #             if dice > best_dice:
    #                 best_dice = dice
    #
    #         # Zapisujemy najlepszy wynik dla tego obrazu
    #         all_dice_scores.append(best_dice)
    #
    #         # Opcjonalnie: Zapisz wizualizację (np. co 100 obrazów, żeby nie zapchać dysku)
    #         # if len(all_dice_scores) % 100 == 0:
    #         # ... kod do zapisywania plotów ...
    #
    #     except Exception as e:
    #         print(f"Błąd przy pliku {filename}: {e}")
    #         skipped_count += 1
    #         continue
    #
    # # --- PODSUMOWANIE STATYSTYCZNE ---
    #
    # if not all_dice_scores:
    #     print("Brak wyników do analizy.")
    #     return
    #
    # dice_array = np.array(all_dice_scores)
    #
    # mean_dice = np.mean(dice_array)
    # max_dice = np.max(dice_array)
    # min_dice = np.min(dice_array)
    # median_dice = np.median(dice_array)
    # std_dev = np.std(dice_array)
    #
    # print("\n" + "=" * 40)
    # print(f" WYNIKI DLA ZBIORU AXIAL ({len(dice_array)} obrazów)")
    # print("=" * 40)
    # print(f" Średnia (Mean):   {mean_dice:.4f}")
    # print(f" Mediana (Median): {median_dice:.4f}")
    # print(f" Max Dice:         {max_dice:.4f}")
    # print(f" Min Dice:         {min_dice:.4f}")
    # print(f" Odchylenie std:   {std_dev:.4f}")
    # print("-" * 40)
    # print(f" Pominięte pliki:  {skipped_count}")
    # print("=" * 40)


if __name__ == "__main__":
    main_full_dataset_stats()
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from glob import glob
import skfuzzy as fuzz
from tqdm import tqdm

# --- KONFIGURACJA ---
DATASET_ROOT = "brisc2025/segmentation_task/train"
output_dir = "fcm_test_all"
os.makedirs(output_dir, exist_ok=True)


def get_file_paths(dataset_root, keyword='ax'):
    """Pobiera wszystkie ścieżki do obrazów i filtruje tylko te z 'keyword'."""
    images_dir = os.path.join(dataset_root, 'images')
    # Pobieramy wszystko
    pattern = os.path.join(images_dir, "brisc2025_train_*.jpg")
    all_files = sorted(glob(pattern))

    # Filtrowanie: tylko te, które mają 'keyword' w nazwie (bez względu na wielkość liter)
    chosen_files = [f for f in all_files if keyword in os.path.basename(f).lower()]

    if not chosen_files:
        raise FileNotFoundError(f"Nie znaleziono plików '{keyword}'.")

    return chosen_files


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


def get_head_contour_mask(image):
    ret, thresh = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours: return image, np.zeros_like(image)

    largest_contour = max(contours, key=cv2.contourArea)
    # hull = cv2.convexHull(largest_contour)

    head_mask = np.zeros_like(image)
    # cv2.drawContours(head_mask, [hull], -1, 255, thickness=cv2.FILLED)
    cv2.drawContours(head_mask, [largest_contour], -1, 255, thickness=cv2.FILLED)
    head_only_image = cv2.bitwise_and(image, image, mask=head_mask)

    return head_only_image, head_mask


def extract_features(image, mask, weights=None):
    """
    Oblicza cechy dla każdego piksela.
    """
    if weights is None:
        weights = {'deviation': 7.5, 'gradient': 0.5, 'texture': 1.0, 'y': 0.0, 'x': 0.0}

    # 1. Odchylenie od średniej
    img_float = image.astype(float) / 255.0
    # feature_intensity = img_float.reshape(-1) * weights['intensity']

    brain_pixels = img_float[mask > 0]

    if len(brain_pixels) > 0:
        mean_brain_val = np.mean(brain_pixels)
    else:
        mean_brain_val = 0.5  # Fallback

    # Obliczamy odległość od średniej (wartość bezwzględna)
    feature_deviation = np.abs(img_float - mean_brain_val)
    feature_deviation = cv2.normalize(feature_deviation, None, 0, 1, cv2.NORM_MINMAX)
    feature_deviation = feature_deviation.reshape(-1) * weights['deviation']

    # 2. Gradienty (Sobel)
    sobelx = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=3)
    feature_gradient = np.sqrt(sobelx ** 2 + sobely ** 2)
    feature_gradient = cv2.normalize(feature_gradient, None, 0, 1, cv2.NORM_MINMAX)
    feature_gradient = feature_gradient.reshape(-1) * weights['gradient']

    # 3. Tekstura (Odchylenie standardowe)
    mean = cv2.blur(image.astype(float), (5, 5))
    mean_sq = cv2.blur(image.astype(float) ** 2, (5, 5))
    variance = mean_sq - mean ** 2
    variance[variance < 0] = 0
    feature_texture = np.sqrt(variance)
    feature_texture = cv2.normalize(feature_texture, None, 0, 1, cv2.NORM_MINMAX)
    feature_texture = feature_texture.reshape(-1) * weights['texture']

    # 4. Współrzędne (X, Y)
    rows, cols = image.shape
    y_coords, x_coords = np.mgrid[0:rows, 0:cols]

    feature_y = (y_coords / float(rows)).reshape(-1) * weights['y']
    feature_x = (x_coords / float(cols)).reshape(-1) * weights['x']

    # Złożenie macierzy
    features_matrix = np.stack([
        feature_deviation,
        feature_gradient,
        feature_texture,
        feature_y,
        feature_x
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

    # Jeśli obie maski są puste (idealny przypadek braku guza), to 1.0
    if volume_sum == 0:
        dice = 1.0
        iou = 1.0

    return dice, iou


def use_gaussian_blur(image_to_blur):
    img_blur = cv2.GaussianBlur(image_to_blur, (5, 5), 0)
    return img_blur


def preprocess_for_analysis(brain_image, brain_mask, threshold=30):
    # 1. CLAHE
    # Aplikujemy CLAHE na obrazie bez czaszki.
    # Dzięki temu algorytm skupi się na kontraście TKANKI, a nie kości.
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    img_clahe = clahe.apply(brain_image)

    # 2. Wyczyszczenie tła po CLAHE
    # CLAHE czasem podbija szum na czarnym tle (robi się szare).
    # Musimy ponownie nałożyć maskę, żeby tło było idealnie czarne (0).
    img_clahe = cv2.bitwise_and(img_clahe, img_clahe, mask=brain_mask)

    # 3. Normalizacja MinMax
    # Ważne: Chcemy normalizować tylko piksele mózgu, a nie tło.
    # Ale w uproszczeniu, jeśli tło to 0, a mózg to >0, zwykła normalizacja zadziała OK,
    # o ile mózg jest najjaśniejszym obiektem (a po usunięciu czaszki zazwyczaj jest).
    img_norm = cv2.normalize(img_clahe, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX)

    ret, tissue_mask = cv2.threshold(img_norm, threshold, 255, cv2.THRESH_BINARY)

    # Usuwamy komory TYLKO wewnątrz mózgu
    refined_mask = cv2.bitwise_and(brain_mask, tissue_mask)

    # Opcjonalne czyszczenie (morfologia)
    # Usuwa pojedyncze "martwe piksele" (szum), które mogły zostać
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


# --- NOWA FUNKCJA: Segmentacja Fuzzy C-Means ---
def segment_fcm_masked(pixel_features, mask, original_shape, n_clusters=4, m=1.5, max_iter=100):
    """
    Wykonuje algorytm Fuzzy C-Means.

    Argumenty:
    - n_clusters (c): Liczba spodziewanych klas
    - m: Współczynnik rozmycia (fuzziness). Im większy, tym bardziej rozmyte klastry.
    """
    # 1. Spłaszczenie maski i wybór tkanki
    mask_flat = mask.reshape(-1)
    tissue_indices = np.where(mask_flat > 0)[0]

    if len(tissue_indices) == 0:
        return np.zeros(original_shape), None

    # Wybieramy cechy tylko dla tkanki
    tissue_features = pixel_features[tissue_indices]

    # !!! WAŻNE !!! skfuzzy oczekuje danych w formacie (N_features, N_samples)
    # Twoja funkcja extract_features zwraca (N_samples, N_features), więc robimy transpozycję .T
    data_for_fcm = tissue_features.T

    # 2. Uruchomienie algorytmu FCM
    # cntr - centra klastrów
    # u - macierz przynależności (membership matrix) o wymiarach (n_clusters, n_samples)
    cntr, u, u0, d, jm, p, fpc = fuzz.cluster.cmeans(
        data_for_fcm, c=n_clusters, m=m, error=0.005, maxiter=max_iter, init=None
    )

    # 3. Defuzzification (Zamiana prawdopodobieństw na konkretne etykiety)
    # Dla każdego piksela wybieramy klaster z największą przynależnością
    cluster_labels = np.argmax(u, axis=0)

    # 4. Rekonstrukcja obrazu etykiet
    final_labels_flat = np.full(mask_flat.shape, -1, dtype=int)  # -1 to tło
    final_labels_flat[tissue_indices] = cluster_labels
    segmented_mask = final_labels_flat.reshape(original_shape)

    # 5. Rekonstrukcja map prawdopodobieństwa (opcjonalne, do wizualizacji)
    # Chcemy mieć mapę (H, W, n_clusters)
    probability_maps = np.zeros((original_shape[0], original_shape[1], n_clusters))
    for i in range(n_clusters):
        temp_map = np.zeros(mask_flat.shape)
        temp_map[tissue_indices] = u[i, :]  # i-ty wiersz to przynależność do i-tego klastra
        probability_maps[:, :, i] = temp_map.reshape(original_shape)

    return segmented_mask, probability_maps, cntr


def postprocess_tumor_mask(mask_binary):
    """
    Czyści maskę guza:
    1. Usuwa drobny szum (Otwarcie morfologiczne).
    2. Zostawia tylko największy obiekt (Guz).
    """
    # 1. Morfologia: Usuwanie szumu (małych kropek)
    # Kernel 3x3 lub 5x5 zależnie od wielkości szumu
    kernel_noise = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask_clean = cv2.morphologyEx(mask_binary, cv2.MORPH_OPEN, kernel_noise, iterations=1)

    # 2. Largest Connected Component (LCC)
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask_clean, connectivity=8)

    # Jeśli nie znaleziono żadnego obiektu (tylko tło), zwróć pustą maskę
    if num_labels < 2:
        return mask_clean

    # stats[label, AREA] -> pole powierzchni
    # Szukamy indeksu o największym polu (pomijając indeks 0, który jest tłem)
    largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])

    # Tworzymy nową maskę tylko z tym jednym obiektem
    tumor_mask = np.zeros_like(mask_clean)
    tumor_mask[labels == largest_label] = 255

    # Krok C: Wypełnianie dziur wewnątrz guza (Closing)
    # Jeśli FCM nie wykrył środka guza (bo był ciemny), to nam to naprawi.
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    tumor_mask = cv2.morphologyEx(tumor_mask, cv2.MORPH_CLOSE, kernel_close, iterations=8)

    # Krok D: Delikatna Dylatacja (Przywracanie rozmiaru)
    # Skoro na początku zrobiliśmy Otwarcie (które ma w sobie erozję),
    # teraz lekko "pompujemy" guza, żeby odzyskać granice.
    tumor_mask = cv2.dilate(tumor_mask, kernel_noise, iterations=5)

    return tumor_mask


# --- GŁÓWNA PĘTLA TESTOWA (Zmodyfikowana pod FCM) ---
def main_fcm_pipeline():
    # Ustawienia FCM
    # N_CLUSTERS = 4  # Ile klas tkanek przewidujemy (np. istota biała, szara, płyn, guz)
    # FUZZINESS_M = 1.5 # Stopień rozmycia

    N_IMAGES = 10

    perspective_configurations = {
        'Axial': {'keyword': 'ax', 'n_clusters': 5, 'fuzziness': 1.5, 'deviation': 2.5, 'gradient': 0.6, 'texture': 1.0,
                  'y': 0.0, 'x': 0.0},
        'Coronal': {'keyword': 'co', 'n_clusters': 6, 'fuzziness': 1.8, 'deviation': 4.5, 'gradient': 0.6,
                    'texture': 1.0, 'y': 0.0, 'x': 0.0},
        'Sagittal': {'keyword': 'sa', 'n_clusters': 6, 'fuzziness': 1.8, 'deviation': 3.0, 'gradient': 0.6,
                     'texture': 1.0, 'y': 0.0, 'x': 0.0}
    }

    # Przetwarzamy każdą perspektywę po kolei
    for view_name, config in perspective_configurations.items():
        print("\n" + "#" * 50)
        print(f" GENEROWANIE PRZYKŁADÓW: {view_name.upper()}")
        print("#" * 50)

        # Przygotuj wagi
        current_weights = {
            'deviation': config['deviation'], 'gradient': config['gradient'],
            'texture': config['texture'], 'y': config['y'], 'x': config['x']
        }

        files = get_file_paths(DATASET_ROOT, config['keyword'])
        if not files:
            continue

        print(f" -> Liczba obrazów: {len(files)}")
        files = files[:N_IMAGES]
        print(f" -> Liczba obrazów przekazanych do analizy: {len(files)}")

        for img_path in tqdm(files, desc=f"Processing {view_name}"):
            # 1. Ładowanie (z filtrowaniem po keyword)
            image, mask_gt, filename = load_image_pair_from_path(img_path, DATASET_ROOT)

            if image is None: break

            try:
                # 2. Preprocessing
                if view_name == 'OptAxial':
                    _, _, final_mask, final_img = preprocessing_pipeline(image)
                else:
                    final_img, final_mask = preprocessing_pipeline_light(image)

                # 3. Cechy
                features = extract_features(final_img, final_mask, current_weights)

                # 4. FCM
                seg_labels, prob_maps, _ = segment_fcm_masked(
                    features, final_mask, final_img.shape,
                    n_clusters=config['n_clusters'], m=config['fuzziness']
                )

                if seg_labels is None: continue

                # 5. Wybór Klastra (Oracle)
                best_dice = 0
                best_cluster_idx = -1
                tumor_mask_pred = np.zeros_like(final_mask)

                for i in range(config['n_clusters']):
                    raw_cluster_mask = (seg_labels == i).astype(np.uint8) * 255
                    processed_mask = postprocess_tumor_mask(raw_cluster_mask)
                    dice, _ = calculate_metrics(processed_mask, mask_gt)

                    if dice > best_dice:
                        best_dice = dice
                        best_cluster_idx = i
                        tumor_mask_pred = processed_mask

                # 6. Wizualizacja i Zapis
                if config['n_clusters'] > 5:
                    plt.figure(figsize=(20, 10))
                else:
                    plt.figure(figsize=(24, 10))

                # Wiersz 1: Preprocessing i Wynik
                plt.subplot(2, max(5, config['n_clusters']), 1)
                plt.imshow(image, cmap='gray')
                plt.title("Oryginał")
                plt.subplot(2, max(5, config['n_clusters']), 2)
                plt.imshow(final_mask, cmap='gray')
                plt.title("Maska po preprocessingu")
                plt.subplot(2, max(5, config['n_clusters']), 3)
                plt.imshow(final_img, cmap='gray')
                plt.title("Input do FCM")
                plt.subplot(2, max(5, config['n_clusters']), 4)
                plt.imshow(tumor_mask_pred, cmap='gray')
                plt.title(f"Predykcja (Dice: {best_dice:.2f})")
                plt.subplot(2, max(5, config['n_clusters']), 5)
                plt.imshow(mask_gt, cmap='gray')
                plt.title("Ground Truth")

                # Wiersz 2: Mapy przynależności (Membership Maps)
                for i in range(config['n_clusters']):
                    plt.subplot(2, max(5, config['n_clusters']), max(5, config['n_clusters']) + i + 1)
                    plt.imshow(prob_maps[:, :, i], cmap='jet', vmin=0, vmax=1)
                    title = f"Klaster {i}"
                    if i == best_cluster_idx: title += " (GUZ)"
                    plt.title(title)
                    plt.axis('off')

                plt.suptitle(f"FCM Segmentation: {filename}", fontsize=16)
                plt.tight_layout()

                save_path = os.path.join(output_dir, f"fcm_{filename.replace('.jpg', '.png')}")
                plt.savefig(save_path)
                plt.show()
                plt.close()

            except Exception as e:
                print(f"Błąd przy {filename}: {e}")
                continue


    # weights = {'deviation': 7.5, 'gradient': 0.5, 'texture': 1.0, 'y': 0.0, 'x': 0.0}

    # Przetwarzamy kilka przykładowych obrazów
    # indices = list(range(25))
    #
    # for index in indices:
    #     print(f"--- Przetwarzanie obrazu indeks: {index} ---")
    #     image, mask_gt, filename = load_sample_pair(DATASET_ROOT, split='train', index=index)
    #     if image is None: break
    #
    #     # 1. Preprocessing (Twoja funkcja)
    #     # Zakładam, że preprocessing_pipeline jest zdefiniowana tak jak w Twoim kodzie
    #     img_blurred, brain_only_raw, brain_mask_binary, final_img = preprocessing_pipeline(image)
    #
    #     # 2. Ekstrakcja cech
    #     features = extract_features(final_img, brain_mask_binary, weights)
    #
    #     # 3. Segmentacja FCM
    #     print(f"Start FCM (c={N_CLUSTERS}, m={FUZZINESS_M})...")
    #     seg_labels, prob_maps, centers = segment_fcm_masked(
    #         features, brain_mask_binary, final_img.shape,
    #         n_clusters=N_CLUSTERS, m=FUZZINESS_M
    #     )
    #
    #     # 4. Wybór klastra reprezentującego guza
    #     # FCM nie wie, który klaster to guz (zwraca 0, 1, 2, 3).
    #     # Musimy znaleźć ten właściwy.
    #
    #     best_dice = 0
    #     best_cluster_idx = -1
    #
    #     # Pętla sprawdzająca każdy klaster
    #     for i in range(N_CLUSTERS):
    #         # 1. Wyciągnij surowy klaster
    #         raw_cluster_mask = (seg_labels == i).astype(np.uint8) * 255
    #
    #         # 2. ZASTOSUJ POST-PROCESSING (LCC + Morfologia)
    #         processed_mask = postprocess_tumor_mask(raw_cluster_mask)
    #
    #         # 4. Oblicz Dice z Ground Truth (GT)
    #         dice, iou = calculate_metrics(processed_mask, mask_gt)
    #
    #         if dice > best_dice:
    #             best_dice = dice
    #             best_cluster_idx = i
    #             tumor_mask_pred = processed_mask
    #
    #         # # Tworzymy maskę binarną dla klastra 'i'
    #         # current_cluster_mask = (seg_labels == i).astype(np.uint8) * 255
    #         #
    #         # # Obliczamy Dice z Ground Truth (dla treningu)
    #         # dice, iou = calculate_metrics(current_cluster_mask, mask_gt)
    #         #
    #         # # --- HEURYSTYKA (Opcjonalnie) ---
    #         # # Jeśli nie mamy GT (na produkcji), możemy sprawdzać jasność centrum klastra:
    #         # # intensity_center = centers[i][0] # Zakładając, że cecha 0 to intensywność
    #         #
    #         # if dice > best_dice:
    #         #     best_dice = dice
    #         #     best_cluster_idx = i
    #
    #     print(f"Obraz {filename}: Najlepszy klaster to {best_cluster_idx} z Dice: {best_dice:.4f}")
    #
    #     # Finalna maska guza
    #     # tumor_mask_pred = (seg_labels == best_cluster_idx).astype(np.uint8) * 255
    #
    #     # 5. Wizualizacja
    #     plt.figure(figsize=(20, 10))
    #
    #     # Wiersz 1: Preprocessing i Wynik
    #     plt.subplot(2, 5, 1)
    #     plt.imshow(image, cmap='gray')
    #     plt.title("Oryginał")
    #     plt.subplot(2, 5, 2)
    #     plt.imshow(brain_mask_binary, cmap='gray')
    #     plt.title("Maska po preprocessingu")
    #     plt.subplot(2, 5, 3)
    #     plt.imshow(final_img, cmap='gray')
    #     plt.title("Input do FCM")
    #     plt.subplot(2, 5, 4)
    #     plt.imshow(tumor_mask_pred, cmap='gray')
    #     plt.title(f"Predykcja (Dice: {best_dice:.2f})")
    #     plt.subplot(2, 5, 5)
    #     plt.imshow(mask_gt, cmap='gray')
    #     plt.title("Ground Truth")
    #
    #     # Wiersz 2: Mapy przynależności (Membership Maps)
    #     for i in range(min(5, N_CLUSTERS)):
    #         plt.subplot(2, 5, 6 + i)
    #         plt.imshow(prob_maps[:, :, i], cmap='jet', vmin=0, vmax=1)
    #         title = f"Klaster {i}"
    #         if i == best_cluster_idx: title += " (GUZ)"
    #         plt.title(title)
    #         plt.axis('off')
    #
    #     plt.suptitle(f"FCM Segmentation: {filename}", fontsize=16)
    #     plt.tight_layout()
    #
    #     save_path = os.path.join(output_dir, f"fcm_{filename.replace('.jpg', '.png')}")
    #     plt.savefig(save_path)
    #     plt.show()
    #     plt.close()


# Uruchomienie (zakładając, że reszta funkcji jest w pamięci)
if __name__ == "__main__":
    main_fcm_pipeline()
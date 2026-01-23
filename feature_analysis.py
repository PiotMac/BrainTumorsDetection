import numpy as np
import matplotlib.pyplot as plt
import os
import cv2
from glob import glob
from tqdm import tqdm


# --- KONFIGURACJA ---
DATASET_ROOT = "brisc2025/segmentation_task/train"
output_dir = "fcm_test_no_skull_stripping"
os.makedirs(output_dir, exist_ok=True)


def load_sample_pair(dataset_root, split='train', index=0):
    images_dir = os.path.join(dataset_root, 'images')
    masks_dir = os.path.join(dataset_root, 'masks')
    pattern = os.path.join(images_dir, f"brisc2025_{split}_*.jpg")
    image_paths = sorted(glob(pattern))

    if not image_paths:
        raise FileNotFoundError("Nie znaleziono plików. Sprawdź ścieżkę DATASET_ROOT.")

    if index >= len(image_paths):
        return None, None, None  # Koniec plików

    img_path = image_paths[index]
    filename = os.path.basename(img_path)
    mask_filename = filename.replace('.jpg', '.png')
    mask_path = os.path.join(masks_dir, mask_filename)

    image = cv2.imread(img_path, 0)
    mask = cv2.imread(mask_path, 0)

    return image, mask, filename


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

    # --- WIZUALIZACJA DEBUGOWA ---
    if debug_mode:
        plt.figure(figsize=(16, 6))
        plt.subplot(1, 4, 1)
        plt.imshow(image, cmap='gray')
        plt.title("1. Oryginał")
        plt.subplot(1, 4, 2)
        plt.imshow(head_mask, cmap='gray')
        plt.title("2. Head Mask (Hull)")
        plt.subplot(1, 4, 3)
        plt.imshow(brain_seed, cmap='gray')
        plt.title("3. Pestka (Po Erozji x10)")
        plt.subplot(1, 4, 4)
        plt.imshow(final_brain_mask, cmap='gray')
        plt.title("4. Finalna Maska")
        plt.show()

    skull_stripped = cv2.bitwise_and(image, image, mask=final_brain_mask)
    return skull_stripped, final_brain_mask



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
    # img_blurred = use_gaussian_blur(original_image)
    # brain_only_raw, brain_mask_binary = skull_strip_contour(original_image)
    head_only_raw, head_mask_binary = get_head_contour_mask(original_image)

    # final_image_for_clustering, final_mask = preprocess_for_analysis(head_only_raw, head_mask_binary)
    # final_image_for_clustering, final_mask = preprocess_for_analysis(brain_only_raw, brain_mask_binary)

    # return img_blurred, brain_only_raw, final_mask, final_image_for_clustering
    # return head_only_raw, head_mask_binary, final_mask, final_image_for_clustering
    return head_only_raw, head_mask_binary, head_mask_binary, head_only_raw


# --- Zmodyfikowana funkcja ekstrakcji (zwraca surowe wartości bez wag) ---
def get_raw_features_for_analysis(image, mask_brain):
    """
    Zwraca słownik z wektorami cech dla wszystkich pikseli w masce mózgu.
    Wartości są znormalizowane 0-1, ale NIE przemnożone przez wagi.
    """
    img_float = image.astype(float) / 255.0

    # 1. Deviation (Odchylenie od średniej tkanki)
    brain_pixels = img_float[mask_brain > 0]
    if len(brain_pixels) > 0:
        mean_brain_val = np.mean(brain_pixels)
    else:
        mean_brain_val = 0.5

    feature_deviation = np.abs(img_float - mean_brain_val)
    feature_deviation = cv2.normalize(feature_deviation, None, 0, 1, cv2.NORM_MINMAX)

    # 2. Gradient (Sobel)
    sobelx = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=3)
    feature_gradient = np.sqrt(sobelx ** 2 + sobely ** 2)
    feature_gradient = cv2.normalize(feature_gradient, None, 0, 1, cv2.NORM_MINMAX)

    # 3. Texture (Variance/StdDev)
    mean = cv2.blur(image.astype(float), (5, 5))
    mean_sq = cv2.blur(image.astype(float) ** 2, (5, 5))
    variance = mean_sq - mean ** 2
    variance[variance < 0] = 0
    feature_texture = np.sqrt(variance)
    feature_texture = cv2.normalize(feature_texture, None, 0, 1, cv2.NORM_MINMAX)

    # Zwracamy pełne obrazy cech, maskowanie zrobimy w pętli głównej
    return {
        'deviation': feature_deviation,
        'gradient': feature_gradient,
        'texture': feature_texture
    }


def analyze_axial_features(num_samples=100):
    # Kontenery na dane
    data_tumor = {'deviation': [], 'gradient': [], 'texture': []}
    data_healthy = {'deviation': [], 'gradient': [], 'texture': []}

    # 1. Pobieramy wszystkie ścieżki i filtrujemy tylko AXIAL
    images_dir = os.path.join(DATASET_ROOT, 'images')
    masks_dir = os.path.join(DATASET_ROOT, 'masks')

    all_files = sorted(glob(os.path.join(images_dir, "brisc2025_train_*.jpg")))

    # FILTRACJA: Szukamy 'ax' w nazwie pliku
    axial_files = [f for f in all_files if 'co' in os.path.basename(f)]
    #
    # if not axial_files:
    #     print("Błąd: Nie znaleziono żadnych plików z 'ax' w nazwie!")
    #     return

    # Ograniczamy liczbę próbek do num_samples (lub mniej, jeśli plików jest mało)
    files_to_process = axial_files
    # files_to_process = all_files

    print(f"Znaleziono {len(axial_files)} obrazów Axial. Przetwarzam pierwsze {len(files_to_process)}...")
    # print(f"Znaleziono {len(all_files)} obrazów w zbiorze treningowym.")

    count_processed = 0

    for img_path in files_to_process:
        filename = os.path.basename(img_path)
        mask_filename = filename.replace('.jpg', '.png')
        mask_path = os.path.join(masks_dir, mask_filename)

        # Ładowanie bezpośrednie
        if not os.path.exists(mask_path):
            continue

        image = cv2.imread(img_path, 0)
        mask_gt = cv2.imread(mask_path, 0)

        # --- TWOJE PRZETWARZANIE ---
        # Używamy Twojego potoku z skull strippingiem
        try:
            _, _, brain_mask_binary, final_img = preprocessing_pipeline(image)
        except Exception as e:
            print(f"Błąd preprocessingu dla {filename}: {e}")
            continue

        # Sprawdzenie czy skull stripping nie zwrócił pustej maski
        if np.sum(brain_mask_binary) == 0:
            continue

        # --- EKSTRAKCJA CECH (BEZ WAG) ---
        raw_features = get_raw_features_for_analysis(final_img, brain_mask_binary)

        # Definiujemy obszary
        is_tumor = (mask_gt > 0)
        # Zdrowe to: Maska mózgu (bez czaszki) MINUS Guz
        is_healthy = (brain_mask_binary > 0) & (mask_gt == 0)

        # Pomijamy jeśli brak guza lub brak zdrowej tkanki na tym przekroju
        if np.sum(is_tumor) == 0 or np.sum(is_healthy) == 0:
            continue

        # Zbieranie danych
        for feature_name in raw_features:
            data_tumor[feature_name].append(raw_features[feature_name][is_tumor])
            data_healthy[feature_name].append(raw_features[feature_name][is_healthy])

        count_processed += 1
        print(f"\rPrzetworzono: {count_processed}/{len(files_to_process)}", end="")

    print("\nGenerowanie wykresów...")

    # Rysowanie
    plt.figure(figsize=(18, 6))
    feature_names = ['deviation', 'gradient', 'texture']
    colors = {'healthy': '#2ecc71', 'tumor': '#e74c3c'}  # Zielony / Czerwony

    for idx, fname in enumerate(feature_names):
        if not data_tumor[fname]: continue  # Zabezpieczenie przed pustymi danymi

        plt.subplot(1, 3, idx + 1)

        all_tumor = np.concatenate(data_tumor[fname])
        all_healthy = np.concatenate(data_healthy[fname])

        # Histogramy
        plt.hist(all_healthy, bins=60, density=True, alpha=0.6, color=colors['healthy'], label='Zdrowa tkanka')
        plt.hist(all_tumor, bins=60, density=True, alpha=0.6, color=colors['tumor'], label='Guz')

        # Obliczenie nakładania się (Intersection) - prosta heurystyka
        # Im mniejsze nakładanie, tym lepsza cecha.

        mean_h = np.mean(all_healthy)
        mean_t = np.mean(all_tumor)
        dist = abs(mean_h - mean_t)

        plt.title(f"Cecha: {fname.upper()}\nSeparacja (dystans średnich): {dist:.3f}")
        plt.xlabel("Wartość (0-1)")
        plt.ylabel("Gęstość")
        plt.legend()
        plt.grid(True, alpha=0.2)

    plt.suptitle(f"Analiza cech na {count_processed} przekrojach Coronal\nBez skull strippingu", fontsize=16)
    plt.tight_layout()
    plt.savefig("features_coronal.png")


def analyze_full_dataset_batched(n_bins=100):
    """
    Analizuje cały dataset bez zapychania pamięci RAM.
    Sumuje histogramy zamiast trzymać surowe dane.
    """

    # 1. Definicja koszyków (bins)
    # Zakładamy, że cechy są znormalizowane 0-1
    bin_edges = np.linspace(0, 1, n_bins + 1)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

    feature_names = ['deviation', 'gradient', 'texture']

    # 2. Inicjalizacja akumulatorów (liczniki dla każdego koszyka)
    # Słownik słowników: hist_counts['tumor']['gradient'] = tablica 100 zer
    hist_counts = {
        'tumor': {f: np.zeros(n_bins) for f in feature_names},
        'healthy': {f: np.zeros(n_bins) for f in feature_names}
    }

    # Liczniki pikseli (do normalizacji na końcu, żeby wykres był czytelny)
    total_pixels = {'tumor': 0, 'healthy': 0}

    # 3. Pobranie listy plików
    images_dir = os.path.join(DATASET_ROOT, 'images')
    masks_dir = os.path.join(DATASET_ROOT, 'masks')
    all_files = sorted(glob(os.path.join(images_dir, "brisc2025_train_*.jpg")))

    # Filtrujemy tylko AXIAL
    files_to_process = all_files

    print(f"Znaleziono {len(files_to_process)} plików. Rozpoczynam analizę...")

    # 4. Pętla przetwarzania (Batch = 1 obraz, bo od razu agregujemy)
    for img_path in tqdm(files_to_process, desc="Analiza obrazów"):

        # --- A. Ładowanie i Preprocessing ---
        filename = os.path.basename(img_path)
        mask_filename = filename.replace('.jpg', '.png')
        mask_path = os.path.join(masks_dir, mask_filename)

        if not os.path.exists(mask_path): continue

        image = cv2.imread(img_path, 0)
        mask_gt = cv2.imread(mask_path, 0)

        try:
            # Używamy Twojego pipeline'u (zakładam, że jest w pamięci)
            _, _, brain_mask_binary, final_img = preprocessing_pipeline(image)
        except Exception:
            continue

        if np.sum(brain_mask_binary) == 0: continue

        # --- B. Ekstrakcja Cech ---
        raw_features = get_raw_features_for_analysis(final_img, brain_mask_binary)

        # --- C. Maski Logiczne ---
        is_tumor = (mask_gt > 0)
        is_healthy = (brain_mask_binary > 0) & (mask_gt == 0)

        tumor_count = np.sum(is_tumor)
        healthy_count = np.sum(is_healthy)

        # Jeśli na zdjęciu nie ma guza lub mózgu, pomiń odpowiednią część
        has_tumor = tumor_count > 0
        has_healthy = healthy_count > 0

        if has_tumor:
            total_pixels['tumor'] += tumor_count
        if has_healthy:
            total_pixels['healthy'] += healthy_count

        # --- D. Agregacja Histogramów ---
        for fname in feature_names:
            feat_map = raw_features[fname]

            if has_tumor:
                vals_t = feat_map[is_tumor]
                # Oblicz histogram dla tego jednego obrazu
                counts, _ = np.histogram(vals_t, bins=bin_edges)
                # Dodaj do głównego licznika
                hist_counts['tumor'][fname] += counts

            if has_healthy:
                vals_h = feat_map[is_healthy]
                counts, _ = np.histogram(vals_h, bins=bin_edges)
                hist_counts['healthy'][fname] += counts

    # 5. Normalizacja i Rysowanie (zamiana liczby pikseli na gęstość prawdopodobieństwa)
    print("\nGenerowanie wykresów...")
    plt.figure(figsize=(18, 6))

    colors = {'healthy': 'green', 'tumor': 'red'}

    for idx, fname in enumerate(feature_names):
        plt.subplot(1, 3, idx + 1)

        # Normalizacja: dzielimy przez sumę, żeby pole pod wykresem = 1 (Density)
        # Dzięki temu porównujemy KSZTAŁT rozkładu, a nie liczbę pikseli
        # (bo zdrowych pikseli jest 100x więcej niż guza)

        y_healthy = hist_counts['healthy'][fname]
        sum_h = np.sum(y_healthy)
        if sum_h > 0: y_healthy = y_healthy / sum_h

        y_tumor = hist_counts['tumor'][fname]
        sum_t = np.sum(y_tumor)
        if sum_t > 0: y_tumor = y_tumor / sum_t

        # Rysowanie (używamy plot lub fill_between dla ładnego efektu)
        plt.plot(bin_centers, y_healthy, color=colors['healthy'], label='Zdrowa tkanka', linewidth=2)
        plt.fill_between(bin_centers, y_healthy, color=colors['healthy'], alpha=0.3)

        plt.plot(bin_centers, y_tumor, color=colors['tumor'], label='Guz', linewidth=2)
        plt.fill_between(bin_centers, y_tumor, color=colors['tumor'], alpha=0.3)

        # Obliczamy nakładanie się (Intersection) jako prostą metrykę jakości
        intersection = np.sum(np.minimum(y_healthy, y_tumor))
        score = 1.0 - intersection  # Im wyższy wynik (bliski 1), tym lepsza separacja

        plt.title(f"{fname.upper()}\nSeparacja Score: {score:.2f}")
        plt.xlabel("Wartość cechy (0-1)")
        plt.ylabel("Gęstość (Prawdopodobieństwo)")
        plt.legend()
        plt.grid(True, alpha=0.3)

    plt.suptitle(f"Analiza cech na {len(files_to_process)} obrazach (wszystkie rodzaje)\nBez skull strippingu", fontsize=16)
    plt.tight_layout()
    plt.savefig("features_all.png")


if __name__ == "__main__":
    analyze_axial_features(num_samples=100)
    # analyze_full_dataset_batched()
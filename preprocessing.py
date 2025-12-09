import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from glob import glob
from sklearn.cluster import DBSCAN

# --- KONFIGURACJA ---
DATASET_ROOT = "brisc2025/segmentation_task/train"
output_dir = "preprocessing_test"

os.makedirs(output_dir, exist_ok=True)


# --- 1. FUNKCJA WCZYTYWANIA  ---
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


# --- 2. FUNKCJA PREPROCESSINGU ---
def preprocess_mri(image):
    # Normalizacja
    img_norm = cv2.normalize(image, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX)
    img_norm = img_norm.astype(np.uint8)
    # Odszumianie (Gauss)
    img_blur = cv2.GaussianBlur(img_norm, (5, 5), 0)
    # CLAHE (Wyrównanie histogramu)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    img_clahe = clahe.apply(img_blur)

    return {
        'original': image,
        'normalized': img_norm,
        'blurred': img_blur,
        'clahe': img_clahe
    }



# --- 3. TWOJA FUNKCJA WIZUALIZACJI ---
def plot_preprocessing_steps(processed_data, mask, filename, save_dir):
    # fig = plt.figure(figsize=(15, 6))
    #
    # # 1. Oryginał
    # plt.subplot(1, 5, 1)
    # plt.imshow(processed_data['original'], cmap='gray')
    # plt.title("1. Oryginał")
    # plt.axis('off')
    #
    # # 2. Normalizacja
    # plt.subplot(1, 5, 2)
    # plt.imshow(processed_data['normalized'], cmap='gray')
    # plt.title(f"2. Normalizacja")
    # plt.axis('off')
    #
    # # 3. Filtr Gaussa
    # plt.subplot(1, 5, 3)
    # plt.imshow(processed_data['blurred'], cmap='gray')
    # plt.title("3. Filtr Gaussa")
    # plt.axis('off')
    #
    # # 4. CLAHE (Wynik)
    # plt.subplot(1, 5, 4)
    # plt.imshow(processed_data['clahe'], cmap='gray')
    # plt.title("4. CLAHE")
    # plt.axis('off')
    #
    # # 5. Maska (GT)
    # if mask is not None:
    #     plt.subplot(1, 5, 5)
    #     plt.imshow(mask, cmap='gray')
    #     plt.title("Maska (GT)")
    #     plt.axis('off')
    #
    # plt.suptitle(f"Preprocessing: {filename}", fontsize=14)
    # plt.tight_layout()

    # --- ZAPISYWANIE WYKRESU ---
    # plot_filename = f"plot_{filename.replace('.jpg', '.png')}"
    # save_path = os.path.join(save_dir, plot_filename)
    # plt.savefig(save_path)

    # --- ZAPISYWANIE SAMEGO OBRAZU PO CLAHE ---
    clahe_folder = "preprocessed/train"
    clahe_filename = f"preprocessed_{filename.replace('.jpg', '.png')}"
    clahe_path = os.path.join(clahe_folder, clahe_filename)
    cv2.imwrite(clahe_path, processed_data['clahe'])


def skull_strip_watershed(image):
    """
    Usuwa czaszkę z obrazu MRI, pozostawiając tylko tkankę mózgową.
    Używa algorytmu Watershed do znalezienia granicy mózgu.
    """
    # 1. Konwersja do 3 kanałów (wymóg OpenCV dla Watershed)
    # Mimo że mamy grayscale, Watershed w OpenCV działa na obrazach 3-kanałowych
    img_color = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    # 2. Progowanie (Otsu) - wstępna maska binarna
    # Znajdujemy przybliżony obszar "głowy"
    ret, thresh = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # 3. Usuwanie szumu (Noise removal)
    kernel = np.ones((3, 3), np.uint8)
    opening = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=3)

    # 4. Znalezienie pewnego tła (Sure Background)
    # Rozszerzamy obszar tła (dylatacja)
    sure_bg = cv2.dilate(opening, kernel, iterations=2)

    # 5. Znalezienie pewnego pierwszego planu (Sure Foreground)
    # Transformata odległościowa - im dalej od krawędzi, tym pewniejsi jesteśmy, że to mózg
    dist_transform = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
    ret, sure_fg = cv2.threshold(dist_transform, 0.5 * dist_transform.max(), 255, 0)

    # 6. Znalezienie obszaru nieznanego (Unknown region)
    sure_fg = np.uint8(sure_fg)
    unknown = cv2.subtract(sure_bg, sure_fg)

    # 7. Tworzenie markerów
    ret, markers = cv2.connectedComponents(sure_fg)
    # Dodajemy 1 do wszystkich markerów, aby tło było 1, a nie 0
    markers = markers + 1
    # Oznaczamy region nieznany jako 0
    markers[unknown == 255] = 0

    # 8. Uruchomienie Watershed
    markers = cv2.watershed(img_color, markers)

    # 9. Stworzenie finalnej maski mózgu
    # W markerach: -1 to granice, 1 to tło. Wszystko > 1 to obiekty (mózg)
    # Tworzymy maskę, gdzie mózg to 255, a reszta 0
    brain_mask = np.zeros_like(image)
    brain_mask[markers > 1] = 255

    # --- Poprawka na oponiaki (Meningioma) ---
    # Czasami Watershed może uciąć guz przy samej czaszce.
    # Warto nieco "rozszerzyć" maskę mózgu (dylatacja), żeby nie zgubić guzów brzeżnych.
    # brain_mask = cv2.dilate(brain_mask, kernel, iterations=1)

    # 10. Nałożenie maski na oryginalny obraz
    skull_stripped = cv2.bitwise_and(image, image, mask=brain_mask)

    return skull_stripped, brain_mask


def extract_features(image):
    """
    Oblicza cechy dla każdego piksela obrazu zgodnie z opisem projektu.
    Wejście: obraz 2D (po preprocessingu CLAHE).
    Wyjście: słownik z mapami cech (Intensywność, Krawędzie, Tekstura, Y, X).
    """

    # 1. Intensywność (znormalizowana do 0-1 dla spójności z innymi cechami)
    img_float = image.astype(float) / 255.0
    feature_intensity = img_float.reshape(-1)

    # 2. Gradienty (Sobel) - Wykrywanie krawędzi
    # Sobel X i Y
    sobelx = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=3)
    # Magnituda gradientu (siła krawędzi)
    feature_gradient = np.sqrt(sobelx ** 2 + sobely ** 2)
    # Normalizacja gradientu do 0-1
    feature_gradient = cv2.normalize(feature_gradient, None, 0, 1, cv2.NORM_MINMAX)
    feature_gradient = feature_gradient.reshape(-1)

    # 3. Tekstura (Lokalne odchylenie standardowe)
    # Obliczamy jako: sqrt(E[x^2] - (E[x])^2)
    mean = cv2.blur(image.astype(float), (5, 5))
    mean_sq = cv2.blur(image.astype(float) ** 2, (5, 5))
    variance = mean_sq - mean ** 2
    # Zabezpieczenie przed ujemnymi wartościami (błędy numeryczne)
    variance[variance < 0] = 0
    feature_texture = np.sqrt(variance)
    # Normalizacja do 0-1
    feature_texture = cv2.normalize(feature_texture, None, 0, 1, cv2.NORM_MINMAX)
    feature_texture = feature_texture.reshape(-1)

    # 4. Współrzędne przestrzenne (X, Y)
    # Tworzymy siatkę współrzędnych
    rows, cols = image.shape
    y_coords, x_coords = np.mgrid[0:rows, 0:cols]

    # Normalizacja współrzędnych do 0-1 (ważne dla klasteryzacji!)
    # feature_y = y_coords / float(rows)
    # feature_x = x_coords / float(cols)

    feature_y = (y_coords / float(rows)).reshape(-1)
    feature_x = (x_coords / float(cols)).reshape(-1)

    # return {
    #     'intensity': feature_intensity,
    #     'gradient': feature_gradient,
    #     'texture': feature_texture,
    #     'coord_y': feature_y,
    #     'coord_x': feature_x
    # }

    features_matrix = np.stack([
        feature_intensity,
        feature_gradient,
        feature_texture,
        feature_y,
        feature_x
    ], axis=1)

    return features_matrix


def segment_kmeans(pixel_features, original_shape, k=4):
    """
    Klasteryzacja metodą k-means.

    Argumenty:
    - pixel_features: macierz cech (N pikseli x 5 cech)
    - original_shape: wymiary obrazu (wysokość, szerokość)
    - k: liczba klastrów
    """

    # K-means w OpenCV wymaga typu float32
    data = np.float32(pixel_features)

    # Kryteria stopu (zatrzymaj jeśli epsilon < 0.2 lub osiągnięto 100 iteracji)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.2)

    # Uruchomienie algorytmu
    # labels: etykieta klastra dla każdego piksela (0, 1, 2...)
    _, labels, _ = cv2.kmeans(data, k, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)

    # Przekształcenie płaskiej listy etykiet z powrotem w obraz 2D
    segmented_mask = labels.reshape(original_shape)

    return segmented_mask


def segment_dbscan(pixel_features, original_shape, eps=0.05, min_samples=100):
    """
    Klasteryzacja metodą DBSCAN.

    Argumenty:
    - eps: Promień sąsiedztwa (dla danych znormalizowanych 0-1, małe wartości np. 0.05-0.2)
    - min_samples: Minimalna liczba pikseli, by uznać skupisko za region (nie szum)
    """

    # Tworzymy model DBSCAN
    # n_jobs=-1 wykorzystuje wszystkie rdzenie procesora, co przyspiesza obliczenia
    db = DBSCAN(eps=eps, min_samples=min_samples, metric='euclidean')

    # Dopasowanie modelu i predykcja etykiet
    # Etykieta -1 oznacza SZUM (punkty, które nie pasują do żadnego klastra)
    labels = db.fit_predict(pixel_features)

    # Przekształcenie płaskiej listy etykiet z powrotem w obraz 2D
    segmented_mask = labels.reshape(original_shape)

    # Sprawdzenie ile znaleziono klastrów (bez szumu -1)
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)

    return segmented_mask

# --- 4. GŁÓWNA PĘTLA TESTOWA (Dla 5 pierwszych obrazów) ---

print(f"Sprawdzam dane w: {DATASET_ROOT}")

for i in range(5):
    try:
        print(f"\n--- Przetwarzanie obrazu {i + 1}/5 ---")

        # 1. Wczytaj
        image, mask, filename = load_sample_pair(DATASET_ROOT, split='train', index=i)

        if image is None:
            print("Brak więcej obrazów lub błąd indeksu.")
            break

        # 2. Przetwórz
        processed_data = preprocess_mri(image)
        img_input = processed_data['clahe']

        img_brain_only, brain_mask = skull_strip_watershed(img_input)

        # 3. Wyświetl
        # plot_preprocessing_steps(processed_data, mask, filename, output_dir)

        # --- Wizualizacja Cech (Sprawdzenie czy działa) ---

        # Użyjemy ostatniego przetworzonego obrazu z Twojej pętli (z poprzedniego kroku)
        # Zakładam, że masz zmienną 'processed_data' z ostatniego obiegu pętli
        features = extract_features(img_brain_only)

        eps = 0.05
        min_samples = 425

        seg_result = segment_dbscan(features, img_brain_only.shape, eps=eps, min_samples=min_samples)

        # 5. Wizualizacja
        plt.figure(figsize=(12, 4))

        # Obraz wejściowy
        plt.subplot(1, 4, 1)
        plt.imshow(img_input, cmap='gray')
        plt.title(f"Wejście (CLAHE)\n{filename}")
        plt.axis('off')

        plt.subplot(1, 4, 2)
        plt.imshow(img_brain_only, cmap='gray')
        plt.title("Po Skull Stripping")
        plt.axis('off')

        # Wynik DBSCAN
        plt.subplot(1, 4, 3)
        # Używamy mapy, która dobrze pokazuje szum (często jako czarny lub fioletowy)
        plt.imshow(seg_result, cmap='nipy_spectral')
        plt.title(f"DBSCAN (eps={eps})")
        plt.axis('off')

        # Maska (Ground Truth)
        plt.subplot(1, 4, 4)
        plt.imshow(mask, cmap='gray')
        plt.title("Maska Referencyjna")
        plt.axis('off')

        plt.tight_layout()
        plt.show()

        # k_clusters = 5
        # seg_result = segment_kmeans(features, img_input.shape, k=k_clusters)
        #
        # # --- WIZUALIZACJA ---
        # plt.figure(figsize=(12, 4))
        #
        # # Obraz wejściowy
        # plt.subplot(1, 3, 1)
        # plt.imshow(img_input, cmap='gray')
        # plt.title(f"Wejście (CLAHE)\n{filename}")
        # plt.axis('off')
        #
        # # Wynik Segmentacji (Kolorowa mapa)
        # plt.subplot(1, 3, 2)
        # # Używamy mapy 'jet' lub 'tab10' żeby wyraźnie widzieć różnice klastrów
        # plt.imshow(seg_result, cmap='jet')
        # plt.title(f"Segmentacja K-means (k={k_clusters})")
        # plt.axis('off')
        #
        # # Prawdziwa maska (dla porównania)
        # plt.subplot(1, 3, 3)
        # plt.imshow(mask, cmap='gray')
        # plt.title("Oczekiwany Guz (GT)")
        # plt.axis('off')
        #
        # plt.tight_layout()
        # plt.show()

        # plt.figure(figsize=(15, 5))
        #
        # # Intensywność
        # plt.subplot(1, 4, 1)
        # plt.imshow(features['intensity'], cmap='gray')
        # plt.title("Cecha 1: Intensywność")
        # plt.axis('off')
        #
        # # Gradient
        # plt.subplot(1, 4, 2)
        # plt.imshow(features['gradient'], cmap='magma')
        # plt.title("Cecha 2: Gradient (Krawędzie)")
        # plt.axis('off')
        #
        # # Tekstura
        # plt.subplot(1, 4, 3)
        # plt.imshow(features['texture'], cmap='viridis')
        # plt.title("Cecha 3: Tekstura (Wariancja)")
        # plt.axis('off')
        #
        # # Współrzędne (wizualizacja X+Y jako gradientu barwnego)
        # plt.subplot(1, 4, 4)
        # plt.imshow(features['coord_x'] + features['coord_y'], cmap='cool')
        # plt.title("Cecha 4: Przestrzeń (X, Y)")
        # plt.axis('off')
        #
        # plt.suptitle("Ekstrakcja Cech do Segmentacji", fontsize=16)
        # plt.show()


    except Exception as e:
        print(f"Błąd przy obrazie {i}: {e}")
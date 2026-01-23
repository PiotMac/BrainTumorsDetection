import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from glob import glob
from sklearn.cluster import DBSCAN

# --- KONFIGURACJA ---
DATASET_ROOT = "brisc2025/segmentation_task/train"
output_dir = "preprocessing_test"
dbscan_dir = "dbscan_test"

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
    ret, sure_fg = cv2.threshold(dist_transform, 0.25 * dist_transform.max(), 255, 0)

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


# def skull_strip_contour(image, debug_mode=False):
#     """
#     Usuwanie czaszki przy użyciu konturów i morfologii.
#     1. Progowanie (Otsu).
#     2. Otwarcie morfologiczne (rozłączenie mózgu od czaszki).
#     3. Znalezienie największego konturu (zakładamy, że to mózg).
#     4. Stworzenie maski.
#     """
#
#     # 1. Binaryzacja (Otsu)
#     ret, thresh = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
#
#     # W przypadku kiedy na obrazie czaszka jest "niedomknięta", to sztucznie wypełniamy owal, aby domknąć czaszkę
#     contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
#     largest_contour = max(contours, key=cv2.contourArea)
#     hull = cv2.convexHull(largest_contour)
#     hull_outline = np.zeros_like(image)
#     cv2.drawContours(hull_outline, [hull], -1, 255, thickness=20)
#     thresh_repaired = cv2.bitwise_or(thresh, hull_outline)
#
#     # idk, idk2 = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
#     #
#     # viz_contours_otsu = np.zeros_like(thresh)
#     #
#     # # Rysujemy kontury.
#     # # thickness=2 oznacza, że rysujemy tylko linię o grubości 2 pikseli (nie wypełniamy).
#     # # To pozwoli nam zobaczyć, czy kontur jest zamknięty, czy otwarty.
#     # cv2.drawContours(viz_contours_otsu, idk, -1, 255, thickness=2)
#
#     # plt.figure(figsize=(12, 8))
#     # plt.imshow(thresh_repaired, cmap='gray')
#     # plt.title("idk")
#     # plt.axis('off')
#     # plt.show()
#
#     # 2. Operacje morfologiczne
#     # Musimy zerwać połączenia między czaszką a mózgiem.
#     # Używamy jądra eliptycznego lub prostokątnego.
#     kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))  # Rozmiar 7x7 jest zazwyczaj dobry dla MRI 256x256
#
#     # Opening = Erozja + Dylatacja. Usuwa małe obiekty i "wąskie gardła"
#     opening = cv2.morphologyEx(thresh_repaired, cv2.MORPH_OPEN, kernel, iterations=3)
#
#     # 3. Znajdowanie konturów
#     # RETR_EXTERNAL - szukamy tylko zewnętrznych obrysów obiektów
#     contours, hierarchy = cv2.findContours(opening, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
#
#     if not contours:
#         print("Błąd: Nie znaleziono konturów! Zwracam oryginał.")
#         return image, np.zeros_like(image)
#
#     # 4. Wybór największego konturu (Mózgu)
#     # Sortujemy kontury po powierzchni malejąco i bierzemy pierwszy (największy)
#     largest_contour = max(contours, key=cv2.contourArea)
#
#     # 5. Tworzenie maski
#     brain_mask = np.zeros_like(image)
#     cv2.drawContours(brain_mask, [largest_contour], -1, 255, thickness=cv2.FILLED)
#
#     # --- KROK OPCJONALNY: Poprawa maski ---
#     # Ponieważ wcześniej użyliśmy erozji (w ramach opening), maska może być nieco mniejsza niż mózg.
#     # Warto ją teraz lekko "napompować" (dylatacja), żeby nie uciąć krawędzi kory mózgowej lub guza przy czaszce.
#     dilate_kernel = np.ones((5, 5), np.uint8)
#     brain_mask = cv2.dilate(brain_mask, dilate_kernel, iterations=2)
#
#     # --- WIZUALIZACJA DEBUGOWA (Podgląd "pod maskę") ---
#     if debug_mode:
#         plt.figure(figsize=(16, 6))
#
#         plt.subplot(1, 4, 1)
#         plt.imshow(image, cmap='gray')
#         plt.title("1. Oryginał")
#         plt.axis('off')
#
#         # TO JEST KLUCZOWE: Obraz z dziurą w czaszce
#         plt.subplot(1, 4, 2)
#         plt.imshow(thresh_repaired, cmap='gray')
#         plt.title("2. Otsu i hulling")
#         plt.axis('off')
#
#         # TO JEST KLUCZOWE: Obraz po naprawie
#         plt.subplot(1, 4, 3)
#         plt.imshow(opening, cmap='gray')
#         plt.title(f"3. Po Otwarciu")
#         plt.axis('off')
#
#         # Sprawdzenie, czy mózg nadal jest oddzielony
#         plt.subplot(1, 4, 4)
#         plt.imshow(brain_mask, cmap='gray')
#         plt.title("4. Powstała maska")
#         plt.axis('off')
#
#         plt.tight_layout()
#         # plt.show() zatrzymuje kod, dopóki nie zamkniesz okna.
#         # Idealne do inspekcji.
#         plt.show()
#         # ---------------------------------------------------
#
#     # Ostateczne wycięcie: mnożenie obrazu przez maskę
#     skull_stripped = cv2.bitwise_and(image, image, mask=brain_mask)
#
#     return skull_stripped, brain_mask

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

    # 3. OBIERANIE (PEELING) - To jest kluczowa zmiana!
    # Zamiast 'opening', używamy silnej erozji, żeby "zjeść" czaszkę z zewnątrz.
    # Musimy przebić się przez grubość czaszki (ok. 15-20 pikseli).
    peeling_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))

    # 10 iteracji x 2 piksele (promień kernela) = ok. 20 pikseli redukcji z każdej strony.
    # To powinno wystarczyć, by usunąć kość.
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

    # 5. ODTWARZANIE KSZTAŁTU (Dylatacja z blokadą)
    # Teraz powiększamy mózg z powrotem, ale pilnujemy granic.
    # Ważne: Jako granicę ('thresh') używamy oryginalnego Otsu.
    # Mózg urośnie, ale zatrzyma się na czarnej dziurze (płynie) między mózgiem a czaszką.

    # Iteracje dylatacji nieco mniejsze niż erozji (np. 8 zamiast 10), dla bezpieczeństwa.
    # brain_mask = cv2.dilate(brain_seed_mask, peeling_kernel, iterations=8)

    # Maska finalna to część wspólna powiększonego mózgu i oryginalnej tkanki.
    # To zapobiega wyjściu maski na czaszkę.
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


# def extract_features(image):
#     """
#     Oblicza cechy dla każdego piksela obrazu zgodnie z opisem projektu.
#     Wejście: obraz 2D (po preprocessingu CLAHE).
#     Wyjście: słownik z mapami cech (Intensywność, Krawędzie, Tekstura, Y, X).
#     """
#
#     # 1. Intensywność (znormalizowana do 0-1 dla spójności z innymi cechami)
#     img_float = image.astype(float) / 255.0
#     feature_intensity = img_float.reshape(-1)
#
#     # 2. Gradienty (Sobel) - Wykrywanie krawędzi
#     # Sobel X i Y
#     sobelx = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=3)
#     sobely = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=3)
#     # Magnituda gradientu (siła krawędzi)
#     feature_gradient = np.sqrt(sobelx ** 2 + sobely ** 2)
#     # Normalizacja gradientu do 0-1
#     feature_gradient = cv2.normalize(feature_gradient, None, 0, 1, cv2.NORM_MINMAX)
#     feature_gradient = feature_gradient.reshape(-1)
#
#     # 3. Tekstura (Lokalne odchylenie standardowe)
#     # Obliczamy jako: sqrt(E[x^2] - (E[x])^2)
#     mean = cv2.blur(image.astype(float), (5, 5))
#     mean_sq = cv2.blur(image.astype(float) ** 2, (5, 5))
#     variance = mean_sq - mean ** 2
#     # Zabezpieczenie przed ujemnymi wartościami (błędy numeryczne)
#     variance[variance < 0] = 0
#     feature_texture = np.sqrt(variance)
#     # Normalizacja do 0-1
#     feature_texture = cv2.normalize(feature_texture, None, 0, 1, cv2.NORM_MINMAX)
#     feature_texture = feature_texture.reshape(-1)
#
#     # 4. Współrzędne przestrzenne (X, Y)
#     # Tworzymy siatkę współrzędnych
#     rows, cols = image.shape
#     y_coords, x_coords = np.mgrid[0:rows, 0:cols]
#
#     # Normalizacja współrzędnych do 0-1 (ważne dla klasteryzacji!)
#     # feature_y = y_coords / float(rows)
#     # feature_x = x_coords / float(cols)
#
#     feature_y = (y_coords / float(rows)).reshape(-1)
#     feature_x = (x_coords / float(cols)).reshape(-1)
#
#     # return {
#     #     'intensity': feature_intensity,
#     #     'gradient': feature_gradient,
#     #     'texture': feature_texture,
#     #     'coord_y': feature_y,
#     #     'coord_x': feature_x
#     # }
#
#     features_matrix = np.stack([
#         feature_intensity,
#         feature_gradient,
#         feature_texture,
#         feature_y,
#         feature_x
#     ], axis=1)
#
#     return features_matrix


def extract_features(image, mask, weights=None):
    """
    Oblicza cechy dla każdego piksela.
    Opcjonalnie stosuje wagi, aby nadać niektórym cechom większe znaczenie w DBSCAN.
    """
    if weights is None:
        # Domyślne wagi: Intensywność i Tekstura są najważniejsze.
        # Współrzędne (X, Y) mniej ważne, żeby klastry nie pękały od samej odległości.
        weights = {'deviation': 1.0, 'gradient': 1.0, 'texture': 1.0, 'y': 1.0, 'x': 1.0}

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



# def segment_dbscan(pixel_features, original_shape, eps=0.05, min_samples=100):
#     """
#     Klasteryzacja metodą DBSCAN.
#
#     Argumenty:
#     - eps: Promień sąsiedztwa (dla danych znormalizowanych 0-1, małe wartości np. 0.05-0.2)
#     - min_samples: Minimalna liczba pikseli, by uznać skupisko za region (nie szum)
#     """
#
#     # Tworzymy model DBSCAN
#     # n_jobs=-1 wykorzystuje wszystkie rdzenie procesora, co przyspiesza obliczenia
#     db = DBSCAN(eps=eps, min_samples=min_samples, metric='euclidean')
#
#     # Dopasowanie modelu i predykcja etykiet
#     # Etykieta -1 oznacza SZUM (punkty, które nie pasują do żadnego klastra)
#     labels = db.fit_predict(pixel_features)
#
#     # Przekształcenie płaskiej listy etykiet z powrotem w obraz 2D
#     segmented_mask = labels.reshape(original_shape)
#
#     # Sprawdzenie ile znaleziono klastrów (bez szumu -1)
#     n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
#
#     return segmented_mask

def segment_dbscan_masked(pixel_features, mask, original_shape, eps=0.05, min_samples=100):
    """
    Uruchamia DBSCAN tylko na pikselach wskazanych przez maskę (tkanka).
    Ignoruje tło i komory (tam gdzie maska == 0).
    """
    # 1. Spłaszczenie maski do 1D
    mask_flat = mask.reshape(-1)

    # 2. Wybór tylko tych pikseli, które są tkanką (maska > 0)
    tissue_indices = np.where(mask_flat > 0)[0]
    tissue_features = pixel_features[tissue_indices]

    # Zabezpieczenie: Jeśli maska jest pusta, zwróć pusty obraz
    if len(tissue_features) == 0:
        return np.full(original_shape, -1, dtype=int)

    # 3. Uruchomienie DBSCAN tylko na wycinku danych
    # To działa dużo szybciej (mniej punktów)
    db = DBSCAN(eps=eps, min_samples=min_samples, metric='euclidean', n_jobs=-1)
    tissue_labels = db.fit_predict(tissue_features)

    # 4. Rekonstrukcja obrazu 2D
    # Tworzymy pustą mapę etykiet wypełnioną -1 (szum/tło)
    final_labels_flat = np.full(mask_flat.shape, -1, dtype=int)

    # Wklejamy wyniki klastrowania w odpowiednie miejsca (tam gdzie była tkanka)
    final_labels_flat[tissue_indices] = tissue_labels

    # 5. Przywracamy kształt obrazu (Height, Width)
    segmented_mask = final_labels_flat.reshape(original_shape)

    return segmented_mask

# --- 4. GŁÓWNA PĘTLA TESTOWA (Dla 5 pierwszych obrazów) ---

def use_gaussian_blur(image_to_blur):
    img_blur = cv2.GaussianBlur(image_to_blur, (5, 5), 0)
    return img_blur


def preprocess_for_analysis(brain_image, brain_mask, threshold=40):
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


print(f"Sprawdzam dane w: {DATASET_ROOT}")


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


def evaluate_dbscan_parameters(mask_gt, features, brain_mask_binary, eps_values, min_samples_values):
    best_score = -1
    best_params = {}

    # Przekształcamy GT do 1D, żeby pasowało do logiki masked
    mask_gt_flat = mask_gt.reshape(-1)
    brain_mask_flat = brain_mask_binary.reshape(-1)

    # Wybieramy tylko piksele tkanki z GT (tak jak w DBSCAN)
    gt_tissue = mask_gt_flat[brain_mask_flat > 0]

    for eps in eps_values:
        for min_samples in min_samples_values:

            # 1. Uruchomienie DBSCAN (tylko na tkance!)
            db = DBSCAN(eps=eps, min_samples=min_samples, metric='euclidean', n_jobs=-1)
            # Uwaga: features muszą być wcześniej przefiltrowane maską!
            labels = db.fit_predict(features)

            # 2. Znalezienie klastra, który jest guzem
            # DBSCAN zwraca np. klastry [0, 1, 2, -1]. Nie wiemy który to guz.
            # Sprawdzamy każdy z nich i bierzemy ten z najwyższym Dice.
            unique_labels = set(labels)
            if -1 in unique_labels: unique_labels.remove(-1)  # Ignorujemy szum

            current_max_dice = 0.0
            current_max_iou = 0.0

            for label in unique_labels:
                # Tworzymy maskę binarną dla konkretnego klastra
                cluster_mask = (labels == label).astype(np.uint8)

                cluster_size = np.sum(cluster_mask)
                total_brain_size = len(labels)

                ratio = cluster_size / total_brain_size

                if ratio > 0.25:
                    dice, iou = 0.0, 0.0
                else:
                    dice, iou = calculate_metrics(cluster_mask, gt_tissue)

                if dice > current_max_dice:
                    current_max_dice = dice

                if iou > current_max_iou:
                    current_max_iou = iou

            # print(f"  eps={eps}, min={min_samples} -> Best Dice: {current_max_dice:.4f}")

            if current_max_dice > best_score:
                best_score = current_max_dice
                best_params = {'eps': eps, 'min_samples': min_samples}

    return best_score, best_params


# # --- GŁÓWNA PĘTLA STROJENIA ---
#
# # Definiujemy zakresy poszukiwań
# eps_range = [0.01, 0.02, 0.03, 0.04, 0.05]
# min_samples_range = [10, 25, 50, 100, 300]
#
# # Wagi do przetestowania (możesz dodać więcej zestawów)
# weight_scenarios = [
#     {'name': 'Deviation+', 'w': {'deviation': 0.5, 'gradient': 1.0, 'texture': 1.0, 'y': 1.0, 'x': 1.0}},
#     {'name': 'Balanced', 'w': {'deviation': 1.0, 'gradient': 1.0, 'texture': 1.0, 'y': 1.0, 'x': 1.0}},
#     {'name': 'Coords-', 'w': {'deviation': 1.0, 'gradient': 1.0, 'texture': 1.0, 'y': 0.5, 'x': 0.5}},
#     {'name': 'Coords--', 'w': {'deviation': 1.0, 'gradient': 1.0, 'texture': 1.0, 'y': 0.2, 'x': 0.2}},
#     {'name': 'Texture+', 'w': {'deviation': 1.0, 'gradient': 1.0, 'texture': 2.0, 'y': 0.3, 'x': 0.3}},
# ]
#
# print("Rozpoczynam strojenie parametrów...")
#
# no_tests = 10
#
# for scenario in weight_scenarios:
#     print(f"\n--- Testowanie scenariusza: {scenario['name']} ---")
#     weights = scenario['w']
#     total_dice = 0
#
#     # Testujemy na kilku obrazach (np. indeksy 0-4)
#     for i in range(no_tests):
#         image, mask_gt, filename = load_sample_pair(DATASET_ROOT, split='train', index=i)
#
#         # Preprocessing
#         img_blurred, brain_only_raw, brain_mask, img_proc = preprocessing_pipeline(image)
#
#         # Ekstrakcja cech z wagami
#         features_all = extract_features(img_proc, brain_mask, weights=weights)
#
#         # Filtracja cech (tylko tkanka)
#         mask_flat = brain_mask.reshape(-1)
#         tissue_indices = np.where(mask_flat > 0)[0]
#         if len(tissue_indices) == 0: continue
#         features_tissue = features_all[tissue_indices]
#
#         # Szukanie najlepszych parametrów dla TEGO obrazu
#         score, params = evaluate_dbscan_parameters(
#             mask_gt, features_tissue, brain_mask,
#             eps_range, min_samples_range
#         )
#
#         # seg_result = segment_dbscan_masked(features_all, brain_mask, img_proc.shape, eps=params['eps'],
#         #                                    min_samples=params['min_samples'])
#         #
#         # # Wynik DBSCAN
#         # plt.figure(figsize=(10, 4))
#         # plt.subplot(1, 2, 1)
#         # # Używamy mapy, która dobrze pokazuje szum (często jako czarny lub fioletowy)
#         # # plt.imshow(img_brain_only, cmap='nipy_spectral')
#         # plt.imshow(seg_result, cmap='nipy_spectral')
#         # plt.title(f"DBSCAN (eps={params['eps']}, min={params['min_samples']})")
#         # plt.axis('off')
#         #
#         # # Maska (Ground Truth)
#         # plt.subplot(1, 2, 2)
#         # plt.imshow(mask_gt, cmap='gray')
#         # plt.title("Maska Referencyjna")
#         # plt.axis('off')
#         # plt.show()
#
#         print(f"Obraz {filename}: Max Dice = {score:.4f} (eps={params['eps']}, min={params['min_samples']})")
#         total_dice += score
#
#     avg_dice = total_dice / no_tests
#     print(f">>> Średni wynik dla {scenario['name']}: {avg_dice:.4f}")

feature_weights = {'deviation': 1.0, 'gradient': 1.0, 'texture': 1.0, 'y': 0.1, 'x': 0.1}
eps_values = [0.03]
min_samples_values = [5, 10, 25, 50]
indices = list(range(1))
no_tests = len(indices)
total_dice = 0

for index in indices:
    # for min_samples in min_samples_values:
    #     for eps in eps_values:
    image, mask, filename = load_sample_pair(DATASET_ROOT, split='train', index=index)

    img_blurred, brain_only_raw, brain_mask_binary, final_image_for_clustering = preprocessing_pipeline(image)

    features = extract_features(final_image_for_clustering, brain_mask_binary, feature_weights)

    # Odzyskujemy wymiary obrazu do wyświetlania
    h, w = final_image_for_clustering.shape

    # Macierz 'features' ma kolumny: [0:Deviation, 1:Gradient, 2:Texture, 3:Y, 4:X]
    # Wyciągamy interesujące nas kolumny i zmieniamy kształt z 1D na 2D

    # 1. Deviation (Ważone)
    map_deviation = features[:, 0].reshape(h, w)

    # 2. Współrzędna Y (Ważona - zobaczysz gradient góra-dół)
    map_y = features[:, 1].reshape(h, w)

    # 3. Współrzędna X (Ważona - zobaczysz gradient lewo-prawo)
    map_x = features[:, 2].reshape(h, w)

    # Rysowanie
    plt.figure(figsize=(15, 5))

    plt.subplot(1, 3, 1)
    plt.imshow(map_deviation, cmap='hot')  # 'hot' dobrze pokazuje intensywność
    plt.colorbar(fraction=0.046, pad=0.04)
    plt.title(f"Cecha: Deviation\n(waga={feature_weights['deviation']})")
    plt.axis('off')

    plt.subplot(1, 3, 2)
    plt.imshow(map_y, cmap='hot')
    plt.colorbar(fraction=0.046, pad=0.04)
    plt.title(f"Cecha: Y Coord\n(waga={feature_weights['y']})")
    plt.axis('off')

    plt.subplot(1, 3, 3)
    plt.imshow(map_x, cmap='hot')
    plt.colorbar(fraction=0.046, pad=0.04)
    plt.title(f"Cecha: X Coord\n(waga={feature_weights['x']})")
    plt.axis('off')

    plt.suptitle(f"Feature Maps for DBSCAN input: {filename}", fontsize=14)
    plt.tight_layout()
    plt.show()  # Wyświetla okno (zablokuje pętlę dopóki nie zamkniesz) lub zapisz plt.savefig
    plt.close()

    mask_flat = brain_mask_binary.reshape(-1)
    tissue_indices = np.where(mask_flat > 0)[0]
    if len(tissue_indices) == 0: continue
    features_tissue = features[tissue_indices]

    # Szukanie najlepszych parametrów dla TEGO obrazu
    score, params = evaluate_dbscan_parameters(
        mask, features_tissue, brain_mask_binary,
        eps_values, min_samples_values
    )

    seg_result = segment_dbscan_masked(features, brain_mask_binary, final_image_for_clustering.shape,
                                       eps=params['eps'], min_samples=params['min_samples'])

    print(f"Obraz {filename}: Max Dice = {score:.4f} (eps={params['eps']}, min={params['min_samples']})")
    total_dice += score

    # avg_dice = total_dice / no_tests
    # print(f">>> Średni wynik dla {scenario['name']}: {avg_dice:.4f}")



    # 5. Wizualizacja
    plt.figure(figsize=(18, 4))

    # Obraz wejściowy
    plt.subplot(1, 6, 1)
    plt.imshow(image, cmap='gray')
    plt.title(f"Wejście (oryginał)\n{filename}")
    plt.axis('off')

    plt.subplot(1, 6, 2)
    plt.imshow(img_blurred, cmap='gray')
    plt.title(f"Szum Gaussowski\n{filename}")
    plt.axis('off')

    plt.subplot(1, 6, 3)
    plt.imshow(brain_only_raw, cmap='gray')
    plt.title("Skull Stripping")
    plt.axis('off')

    plt.subplot(1, 6, 4)
    plt.imshow(final_image_for_clustering, cmap='gray')
    plt.title("Dodatkowy preprocessing")
    plt.axis('off')

    # Wynik DBSCAN
    plt.subplot(1, 6, 5)
    plt.imshow(seg_result, cmap='nipy_spectral')
    plt.title(f"DBSCAN (eps={params['eps']}, min={params['min_samples']})")
    plt.axis('off')

    # Maska (Ground Truth)
    plt.subplot(1, 6, 6)
    plt.imshow(mask, cmap='gray')
    plt.title("Maska Referencyjna")
    plt.axis('off')

    plt.tight_layout()
    plot_dbscan_filename = f"dbscan_{params['eps']}_{params['min_samples']}_{filename.replace('.jpg', '.png')}"
    dbscan_and_index = os.path.join(dbscan_dir, str(index))
    os.makedirs(dbscan_and_index, exist_ok=True)
    dbscan_save_path = os.path.join(dbscan_and_index, plot_dbscan_filename)
    plt.savefig(dbscan_save_path)
    plt.close()

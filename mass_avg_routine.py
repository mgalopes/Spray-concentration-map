import cv2
import os
import numpy as np

# --- CONFIGURAÇÕES DE CAMINHO ---
ROOT_DIR = "/run/media/mglopes/MGL_SSD/HIGHSPEEDIMAG/"
OUTPUT_DIR = os.path.join(ROOT_DIR, "averaged results")

# Extensões de imagem permitidas
IMG_EXTENSIONS = ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')

def average_images(images):
    if len(images) == 0:
        return None
    average_img = np.zeros_like(images[0], dtype=np.float64)
    for img in images:
        average_img += img / len(images)
    return np.round(average_img).astype(np.uint8)

def filter_by_contour_distance(binary_image, max_distance):
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary_image, connectivity=8)
    if num_labels < 2:
        return binary_image

    main_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    main_mask = (labels == main_label).astype(np.uint8) * 255

    contours, _ = cv2.findContours(main_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return binary_image

    contour_mask = np.zeros_like(main_mask)
    cv2.drawContours(contour_mask, contours, -1, 255, thickness=1)

    dist_transform = cv2.distanceTransform(cv2.bitwise_not(contour_mask), cv2.DIST_L2, 5)

    filtered_mask = main_mask.copy()
    for label in range(1, num_labels):
        if label == main_label:
            continue
        component_mask = (labels == label).astype(np.uint8) * 255
        component_pixels = dist_transform[component_mask == 255]
        if component_pixels.size == 0:
            continue
        min_distance = np.min(component_pixels)
        if min_distance <= max_distance:
            filtered_mask = cv2.bitwise_or(filtered_mask, component_mask)

    return filtered_mask

def process_image(image, max_distance):
    original = image.copy()
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image.copy()
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    filtered_mask = filter_by_contour_distance(binary, max_distance)

    kernel = np.ones((5, 5), np.uint8)
    closed_mask = cv2.morphologyEx(filtered_mask, cv2.MORPH_CLOSE, kernel)

    mask_float = closed_mask.astype(np.float32) / 255.0
    if len(original.shape) == 3:
        mask_float = cv2.merge([mask_float, mask_float, mask_float])
    blended = (original.astype(np.float32) * mask_float).astype(np.uint8)

    return blended

def run_automated_averaging(max_distance=50):
    """
    Vasculha a estrutura de pastas buscando especificamente por 'subtracted_depth_cropped'
    e gera as imagens médias na pasta 'averaged results'.
    """
    if not os.path.exists(ROOT_DIR):
        print(f"ERRO: Caminho raíz não encontrado: {ROOT_DIR}")
        return

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"Pasta de saída garantida em: {OUTPUT_DIR}\n")

    # 1. Lista todos os itens na raíz (ex: etanol95_35, etanol95_45)
    subfolders = [f for f in os.listdir(ROOT_DIR) if os.path.isdir(os.path.join(ROOT_DIR, f))]
    
    # Remove a pasta de output da lista para não entrar em loop
    if "averaged results" in subfolders:
        subfolders.remove("averaged results")

    for folder_name in subfolders:
        parent_path = os.path.join(ROOT_DIR, folder_name)
        
        # 2. Procura pela pasta alvo 'subtracted_depth_cropped...' dentro de cada subpasta
        target_folder = None
        try:
            internal_items = os.listdir(parent_path)
            for item in internal_items:
                if "subtracted_depth_cropped" in item and os.path.isdir(os.path.join(parent_path, item)):
                    target_folder = item
                    break
        except PermissionError:
            continue

        if target_folder:
            target_full_path = os.path.join(parent_path, target_folder)
            print(f"Processando: {target_folder}")
            
            # 3. Carrega e processa as imagens
            image_files = [f for f in os.listdir(target_full_path) if f.lower().endswith(IMG_EXTENSIONS)]
            
            if not image_files:
                print(f"  --> Nenhuma imagem encontrada em {target_folder}")
                continue

            processed_images = []
            for img_name in image_files:
                img_path = os.path.join(target_full_path, img_name)
                img = cv2.imread(img_path)
                if img is not None:
                    # Aplica sua lógica de remoção de fundo e filtragem
                    proc = process_image(img, max_distance)
                    processed_images.append(proc)

            # 4. Gera a média e salva
            if processed_images:
                avg_img = average_images(processed_images)
                
                # Nome: avg_ + nome da pasta original
                save_name = f"avg_{target_folder}.png"
                save_path = os.path.join(OUTPUT_DIR, save_name)
                
                cv2.imwrite(save_path, avg_img)
                print(f"  [SUCESSO] Imagem média salva: {save_name}\n")
        else:
            print(f"Pulo: Nenhuma pasta 'subtracted_depth_cropped' encontrada em {folder_name}")

if __name__ == "__main__":
    # Ajuste o max_distance se necessário para o seu threshold
    run_automated_averaging(max_distance=75)
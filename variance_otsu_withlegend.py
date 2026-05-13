import cv2
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
import gc

# ==========================================
# 1. CONFIGURAÇÕES GERAIS
# ==========================================
ROOT_DIR = "/run/media/mglopes/MGL_SSD/HIGHSPEEDIMAG/"
OUTPUT_DIR = os.path.join(ROOT_DIR, "PAVs")

TICK_STEP_MM = 5.0      
TICK_STEP_PX = 100.0    

os.environ["OPENCV_LOG_LEVEL"] = "ERROR"

###########################
# FUNÇÕES DE APOIO
###########################

def filter_by_contour_distance(binary_image, max_distance):
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary_image, connectivity=8)
    if num_labels < 2: return binary_image
    
    main_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    main_mask = (labels == main_label).astype(np.uint8) * 255
    
    contours, _ = cv2.findContours(main_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours: return binary_image
    
    contour_mask = np.zeros_like(main_mask)
    cv2.drawContours(contour_mask, contours, -1, 255, thickness=1)
    
    dist_transform = cv2.distanceTransform(cv2.bitwise_not(contour_mask), cv2.DIST_L2, 5)
    filtered_mask = main_mask.copy()
    
    for label in range(1, num_labels):
        if label == main_label: continue
        component_mask = (labels == label).astype(np.uint8) * 255
        if np.min(dist_transform[component_mask == 255]) <= max_distance:
            filtered_mask = cv2.bitwise_or(filtered_mask, component_mask)
    return filtered_mask

def process_single_frame(path, max_distance):
    """Processa um único frame e o retorna em float32 para cálculo."""
    img = cv2.imread(path)
    if img is None: return None
    
    # Conversão para cinza se necessário
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img.copy()
    
    # Gerar máscara de limpeza (Otsu)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    mask = filter_by_contour_distance(binary, max_distance)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5,5), np.uint8))
    
    # Aplica máscara e retorna float
    mask_f = mask.astype(np.float32) / 255.0
    return (gray.astype(np.float32) * mask_f)

def plot_and_save_pav(pav_map, output_path, title, axis_mode, mm_px_x, mm_px_y):
    """Gera o gráfico com escala 0-1 e moldura rigorosa."""
    v_min, v_max = pav_map.min(), pav_map.max()
    norm_data = (pav_map - v_min) / (v_max - v_min) if v_max > v_min else np.zeros_like(pav_map)

    h, w = norm_data.shape
    x_lim = w * mm_px_x if axis_mode == "mm" else w
    y_lim = h * mm_px_y if axis_mode == "mm" else h
    step = TICK_STEP_MM if axis_mode == "mm" else TICK_STEP_PX

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.set_facecolor('#000080') # Fundo azul escuro (cor zero do Jet)
    
    extent = [0, x_lim, y_lim, 0]
    ax.imshow(norm_data, cmap='jet', origin='upper', vmin=0.0, vmax=1.0, extent=extent, aspect='equal')
    
    # Travamento da moldura
    ax.set_xlim(0, x_lim)
    ax.set_ylim(y_lim, 0)
    
    ax.set_xticks(np.arange(0, x_lim + step, step))
    ax.set_yticks(np.arange(0, y_lim + step, step))
    
    ax.set_title(f"PAV Normalized: {title}\nRange Abs: [{v_min:.2f} - {v_max:.2f}]", pad=15)
    ax.set_xlabel("X (mm)" if axis_mode == "mm" else "X (px)")
    ax.set_ylabel("Y (mm)" if axis_mode == "mm" else "Y (px)")
    ax.grid(True, linestyle=':', alpha=0.3, color='white')
    
    sm = ScalarMappable(cmap='jet', norm=Normalize(vmin=0.0, vmax=1.0))
    cbar = fig.colorbar(sm, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Relative Variance (Normalized 0.0 - 1.0)")
    
    plt.savefig(output_path, bbox_inches='tight', dpi=120)
    plt.close('all')

###########################
# EXECUÇÃO INCREMENTAL
###########################

def run_pav_analysis(max_distance=50):
    if not os.path.exists(OUTPUT_DIR): os.makedirs(OUTPUT_DIR)
    
    print("\n" + "="*45)
    print("      ANALISADOR PAV - MODO INCREMENTAL")
    print("="*45)
    
    # --- Calibração ---
    print("1 - Arquivo txt | 2 - Manual | 3 - Pixels")
    opcao = input("Escolha: ").strip()
    mm_px_x, mm_px_y, axis_mode = 1.0, 1.0, "pixels"
    
    if opcao == "1":
        calib_path = os.path.join(ROOT_DIR, "calibration_factor_XY.txt")
        if os.path.exists(calib_path):
            with open(calib_path, 'r') as f:
                for line in f:
                    if "Fator_X" in line: mm_px_x = float(line.split(":")[1])
                    if "Fator_Y" in line: mm_px_y = float(line.split(":")[1])
            axis_mode = "mm"

    # Listar subpastas
    subfolders = [f for f in os.listdir(ROOT_DIR) if os.path.isdir(os.path.join(ROOT_DIR, f)) and f not in ["PAVs", "averaged_results", ".git"]]

    for folder in subfolders:
        path_exp = os.path.join(ROOT_DIR, folder)
        input_folder = next((os.path.join(path_exp, i) for i in os.listdir(path_exp) if "subtracted_depth_cropped" in i and os.path.isdir(os.path.join(path_exp, i))), None)
        
        if input_folder:
            files = sorted([os.path.join(input_folder, f) for f in os.listdir(input_folder) if f.lower().endswith(('.tif', '.png', '.jpg', '.tiff'))])
            n = len(files)
            if n < 2: continue

            print(f"\n>>> Processando: {folder} ({n} imagens)")

            # Passo 1: Calcular Média Incremental (Soma acumulada)
            # Inicializa com o tamanho da primeira imagem
            sample = process_single_frame(files[0], max_distance)
            avg_img = np.zeros_like(sample, dtype=np.float32)
            
            print("    [1/2] Calculando Média...", end="\r")
            for f in files:
                img = process_single_frame(f, max_distance)
                if img is not None:
                    avg_img += img / n
            
            # Passo 2: Calcular Variância Incremental (PAV)
            pav_map = np.zeros_like(avg_img, dtype=np.float32)
            
            print("    [2/2] Calculando Variância...", end="\r")
            for f in files:
                img = process_single_frame(f, max_distance)
                if img is not None:
                    # PAV é a média das diferenças absolutas em relação à média global
                    pav_map += cv2.absdiff(img, avg_img) / n
            
            # Passo 3: Salvar Gráfico
            out_path = os.path.join(OUTPUT_DIR, f"PAV_Incremental_{folder}.png")
            plot_and_save_pav(pav_map, out_path, folder, axis_mode, mm_px_x, mm_px_y)
            
            # Limpeza total de memória para o próximo experimento
            del avg_img, pav_map, sample
            gc.collect()
            print(f"    [CONCLUÍDO] Gráfico salvo em PAVs/")

    print("\n" + "="*45)
    print("      TODOS OS EXPERIMENTOS PROCESSADOS!")
    print("="*45)

if __name__ == "__main__":
    run_pav_analysis(max_distance=30)
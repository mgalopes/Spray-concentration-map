import cv2
import numpy as np
import os
import gc
import logging
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize, to_hex
from pathlib import Path
from datetime import datetime
import warnings

# Silencia avisos de depreciação para um terminal limpo
warnings.filterwarnings("ignore", category=mpl.MatplotlibDeprecationWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# ==========================================
# 1. CONFIGURAÇÕES GERAIS
# ==========================================
ROOT_DIR = "/run/media/mglopes/MGL_SSD/HIGHSPEEDIMAG/"
OUTPUT_ROOT = os.path.join(ROOT_DIR, "Frequency_Maps")

TICK_STEP_MM = 5.0
TICK_STEP_PX = 100.0
COLORMAP_NAME = 'viridis'

os.environ["OPENCV_LOG_LEVEL"] = "ERROR"
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class ImageProcessor:
    def __init__(self, axis_mode="pixels", mm_per_pixel_x=1.0, mm_per_pixel_y=1.0):
        self.output_root = OUTPUT_ROOT
        self.gaussian_sigma = 1.0
        self.log_scale = True
        self.remove_vertical_noise = True
        self.max_distance = 50
        self.min_object_area = 100
        self.noise_threshold = 0.8
        self.axis_mode = axis_mode
        self.mm_per_pixel_x = mm_per_pixel_x
        self.mm_per_pixel_y = mm_per_pixel_y
        self.ratios_report = []
        
        os.makedirs(self.output_root, exist_ok=True)

    def _preprocess_image(self, image: np.ndarray) -> np.ndarray:
        return cv2.GaussianBlur(image, (5, 5), self.gaussian_sigma)

    def _remove_vertical_noise(self, frequency_map: np.ndarray) -> np.ndarray:
        f_min, f_max = frequency_map.min(), frequency_map.max()
        if f_max > f_min:
            norm = ((frequency_map - f_min) / (f_max - f_min) * 255).astype(np.uint8)
        else:
            return frequency_map
        denoised = cv2.medianBlur(norm, 3)
        vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 5))
        opened = cv2.morphologyEx(denoised, cv2.MORPH_OPEN, vertical_kernel)
        return (opened.astype(np.float32) / 255.0) * (f_max - f_min) + f_min

    def _filter_distant_objects(self, binary_map: np.ndarray, freq_map: np.ndarray) -> np.ndarray:
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary_map, connectivity=8)
        if num_labels < 2: return binary_map
        largest_label = np.argmax(stats[1:, cv2.CC_STAT_AREA]) + 1
        main_centroid = centroids[largest_label]
        freq_norm = cv2.normalize(freq_map, None, 0, 1, cv2.NORM_MINMAX)
        valid_mask = np.zeros_like(binary_map)
        contours, _ = cv2.findContours(binary_map, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            if cv2.contourArea(cnt) < self.min_object_area: continue
            M = cv2.moments(cnt)
            if M["m00"] == 0: continue
            cx, cy = int(M["m10"]/M["m00"]), int(M["m01"]/M["m00"])
            dist = np.linalg.norm(np.array([cx, cy]) - main_centroid)
            if dist <= self.max_distance or freq_norm[cy, cx] < self.noise_threshold:
                cv2.drawContours(valid_mask, [cnt], -1, 255, -1)
        return valid_mask

    def _plot_frequency_map(self, final_map: np.ndarray, dir_name: str):
        v_min, v_max = final_map.min(), final_map.max()
        norm_data = (final_map - v_min) / (v_max - v_min) if v_max > v_min else np.zeros_like(final_map)
        h, w = norm_data.shape
        x_lim = w * self.mm_per_pixel_x if self.axis_mode == "mm" else w
        y_lim = h * self.mm_per_pixel_y if self.axis_mode == "mm" else h
        step = TICK_STEP_MM if self.axis_mode == "mm" else TICK_STEP_PX

        # --- CORREÇÃO DO WARNING AQUI ---
        cmap = mpl.colormaps[COLORMAP_NAME]
        bg_color = to_hex(cmap(0.0))

        fig, ax = plt.subplots(figsize=(10, 8))
        ax.set_facecolor(bg_color) 
        
        extent = [0, x_lim, y_lim, 0]
        ax.imshow(norm_data, cmap=COLORMAP_NAME, origin='upper', vmin=0, vmax=1, extent=extent, aspect='equal')
        
        ax.set_xlim(0, x_lim)
        ax.set_ylim(y_lim, 0)
        ax.set_xticks(np.arange(0, x_lim + step, step))
        ax.set_yticks(np.arange(0, y_lim + step, step))
        
        ax.set_title(f"Frequency Map: {dir_name}", pad=15) # ax.set_title(f"Frequency Map: {dir_name}\nLog Scale: {self.log_scale}", pad=15)
        ax.set_xlabel("X (mm)" if self.axis_mode == "mm" else "X (px)")
        ax.set_ylabel("Y (mm)" if self.axis_mode == "mm" else "Y (px)")
        ax.grid(True, linestyle=':', alpha=0.3, color='white')

        sm = ScalarMappable(cmap=cmap, norm=Normalize(vmin=0, vmax=1))
        fig.colorbar(sm, ax=ax, fraction=0.046, pad=0.04).set_label("Normalized Frequency (0-1)")

        plt.savefig(os.path.join(self.output_root, f"FreqMap_{dir_name}.png"), bbox_inches='tight', dpi=120)
        plt.close('all')

    def process_directory(self, dir_path: str, files: List[str]):
        dir_name = Path(dir_path).parent.name
        n = len(files)
        
        temp_img = cv2.imread(files[0], cv2.IMREAD_GRAYSCALE)
        freq_map = np.zeros(temp_img.shape, dtype=np.float32)
        
        print(f"    [1/2] Acumulando {n} imagens...", end="\r")
        for f in files:
            img = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
            if img is not None:
                pre = self._preprocess_image(img)
                _, binarized = cv2.threshold(pre, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                freq_map += binarized / 255.0
        
        if self.log_scale: freq_map = np.log1p(freq_map)
        if self.remove_vertical_noise: freq_map = self._remove_vertical_noise(freq_map)

        f_norm_u8 = cv2.normalize(freq_map, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        _, binary_map = cv2.threshold(f_norm_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        filtered_mask = self._filter_distant_objects(binary_map, freq_map)
        final_map = freq_map * (filtered_mask / 255.0)

        norm_final = cv2.normalize(final_map, None, 0, 1, cv2.NORM_MINMAX)
        fixed = np.count_nonzero(norm_final >= 0.95)
        variable = np.count_nonzero((norm_final > 0.05) & (norm_final < 0.95))
        ratio = fixed / variable if variable > 0 else 0
        
        self.ratios_report.append(f"{dir_name}: {ratio:.4f}")
        print(f"  ✓ {dir_name} | Ratio Area: {ratio:.4f}               ")

        self._plot_frequency_map(final_map, dir_name)
        del freq_map, final_map, norm_final, temp_img
        gc.collect()

    def save_report(self):
        report_path = os.path.join(self.output_root, "Ratios_Report.txt")
        with open(report_path, "w") as f:
            f.write("RELATORIO DE RATIOS - FREQUENCY MAPS\n")
            f.write(f"Data: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("-" * 40 + "\n")
            for item in self.ratios_report:
                f.write(item + "\n")
        print(f"\n[REPORT] Relatorio salvo em: {report_path}")

def run_analysis():
    print("\n" + "="*45)
    print("      FREQUENCY MAPS - FINAL (STABLE)")
    print("="*45)
    print("1 - Calibração automática (.txt)")
    print("2 - Inserir mm/px manualmente")
    print("3 - Usar escala original (Pixels)")
    opcao = input("\nEscolha uma opção: ").strip()

    mm_x, mm_y, mode = 1.0, 1.0, "pixels"

    if opcao == "1":
        calib_path = os.path.join(ROOT_DIR, "calibration_factor_XY.txt")
        if os.path.exists(calib_path):
            with open(calib_path, 'r') as f:
                for line in f:
                    if "Fator_X" in line: mm_x = float(line.split(":")[1])
                    if "Fator_Y" in line: mm_y = float(line.split(":")[1])
            mode = "mm"
    elif opcao == "2":
        mm_x = float(input("Fator X (mm/px): ").replace(',','.'))
        mm_y = float(input("Fator Y (mm/px): ").replace(',','.'))
        mode = "mm"
    
    processor = ImageProcessor(axis_mode=mode, mm_per_pixel_x=mm_x, mm_per_pixel_y=mm_y)
    subfolders = [f for f in os.listdir(ROOT_DIR) if os.path.isdir(os.path.join(ROOT_DIR, f))]
    ignore = ["Frequency_Maps", "PAVs", "averaged results", ".git", "averaged_results"]

    for folder in subfolders:
        if folder in ignore: continue
        path_exp = os.path.join(ROOT_DIR, folder)
        input_folder = next((os.path.join(path_exp, i) for i in os.listdir(path_exp) 
                            if "subtracted_depth_cropped" in i and os.path.isdir(os.path.join(path_exp, i))), None)
        
        if input_folder:
            print(f"\n[SENSANDO] {folder}")
            image_files = sorted([os.path.join(input_folder, f) for f in os.listdir(input_folder) 
                                 if f.lower().endswith(('.png', '.jpg', '.tif', '.tiff'))])
            if image_files:
                processor.process_directory(input_folder, image_files)

    processor.save_report()
    print("\n>>> PROCESSO FINALIZADO!")

if __name__ == "__main__":
    run_analysis()
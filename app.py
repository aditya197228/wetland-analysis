import rasterio
import numpy as np
from skimage.segmentation import slic
from skimage.color import rgb2lab
import glob
import os
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from scipy.ndimage import sobel, generic_filter
from rasterio.enums import Resampling

# --- 1. Data Loading & Pre-processing ---

def load_sentinel2_r10_bands(safe_folder_path, resize_factor=1.0, bbox=None):
    """Loads and resizes Sentinel-2 10 m bands (B02,B03,B04,B08)."""
    try:
        r10_path = glob.glob(os.path.join(safe_folder_path, "GRANULE", "*", "IMG_DATA", "R10m"))[0]
    except IndexError:
        print(f"ERROR: Could not find 'R10m' folder in '{safe_folder_path}'.")
        return None, None

    band_files = {
        'B02': glob.glob(os.path.join(r10_path, '*_B02_10m.jp2'))[0],
        'B03': glob.glob(os.path.join(r10_path, '*_B03_10m.jp2'))[0],
        'B04': glob.glob(os.path.join(r10_path, '*_B04_10m.jp2'))[0],
        'B08': glob.glob(os.path.join(r10_path, '*_B08_10m.jp2'))[0],
    }

    bands_data = []
    profile = None
    target_shape = None
    for band_name in ['B02', 'B03', 'B04', 'B08']:
        with rasterio.open(band_files[band_name]) as src:
            if profile is None:
                new_height = int(src.height * resize_factor)
                new_width = int(src.width * resize_factor)
                target_shape = (new_height, new_width)
                profile = src.profile
                profile.update(
                    height=new_height,
                    width=new_width,
                    transform=src.transform * src.transform.scale((src.width / new_width), (src.height / new_height)),
                    count=8   # now includes 2 SWIR + NDVI + NDWI
                )
            band_data = src.read(1, out_shape=target_shape, resampling=Resampling.bilinear)
            if bbox:
                min_r, max_r, min_c, max_c = bbox
                band_data = band_data[min_r:max_r, min_c:max_c]
            bands_data.append(band_data)
    return np.array(bands_data, dtype=np.float32), profile


def load_sentinel2_r20_swir(safe_folder_path, target_shape):
    """Loads Sentinel-2 20 m SWIR bands (B11,B12) and resamples to 10 m size."""
    try:
        r20_path = glob.glob(os.path.join(safe_folder_path, "GRANULE", "*", "IMG_DATA", "R20m"))[0]
    except IndexError:
        print(f"ERROR: Could not find 'R20m' folder in '{safe_folder_path}'.")
        return None

    band_files = {
        'B11': glob.glob(os.path.join(r20_path, '*_B11_20m.jp2'))[0],
        'B12': glob.glob(os.path.join(r20_path, '*_B12_20m.jp2'))[0],
    }

    bands_data = []
    for band_name in ['B11', 'B12']:
        with rasterio.open(band_files[band_name]) as src:
            band_data = src.read(1, out_shape=target_shape, resampling=Resampling.bilinear)
            bands_data.append(band_data.astype(np.float32))
    return np.array(bands_data)


def calculate_indices(s2_img):
    blue, green, red, nir = s2_img[0], s2_img[1], s2_img[2], s2_img[3]
    nir_f, red_f, green_f = nir.astype(float), red.astype(float), green.astype(float)
    np.seterr(divide='ignore', invalid='ignore')
    ndvi = (nir_f - red_f) / (nir_f + red_f)
    ndwi = (green_f - nir_f) / (green_f + nir_f)
    ndvi = np.nan_to_num(ndvi)
    ndwi = np.nan_to_num(ndwi)
    return ndvi, ndwi


def normalize_image(img):
    norm = np.zeros_like(img, dtype=np.float32)
    for i in range(img.shape[0]):
        band = img[i]
        mean, std = np.mean(band), np.std(band)
        norm[i] = (band - mean) / std if std > 0 else band - mean
    return norm


# --- 2. Quantum-Inspired Data Fusion ---

def quantum_state_fusion(bands_list):
    fused_state = np.zeros_like(bands_list[0], dtype=np.float32)
    for band in bands_list:
        amplitude, phase = band, sobel(band)
        wave_representation = amplitude * np.cos(phase) + 1j * amplitude * np.sin(phase)
        fused_state += wave_representation.real
    return np.tanh(fused_state)


# --- 3. Segmentation ---

def adaptive_segmentation(img_for_seg, n_segments=800, compactness=20):
    img_rgb_like = img_for_seg[:3, :, :]
    img_rgb_like_norm = np.zeros_like(img_rgb_like)
    for i in range(3):
        band = img_rgb_like[i]
        min_val, max_val = np.min(band), np.max(band)
        if max_val > min_val:
            img_rgb_like_norm[i] = (band - min_val) / (max_val - min_val)
    img_lab = rgb2lab(np.moveaxis(img_rgb_like_norm, 0, -1))
    return slic(img_lab, n_segments=n_segments, compactness=compactness, start_label=1)


# --- 4. Feature Extraction ---

def extract_segment_features(img, segments):
    num_segments, num_features = np.max(segments), img.shape[0]
    features = np.zeros((num_segments, num_features))
    for seg_id in range(1, num_segments + 1):
        mask = (segments == seg_id)
        if np.any(mask):
            features[seg_id - 1] = [np.mean(img[b][mask]) for b in range(num_features)]
    return features


# --- 5. Rule-Based Classifier (still 4-class baseline; 6-class later) ---

def final_classifier(features, ndvi_col, ndwi_col, quantum_col):
    preds = []
    WATER_NDWI = 0.05
    VEG_NDVI_HIGH = 0.4
    VEG_NDVI_LOW = 0.2
    WETLAND_NDWI_MIN = -0.05

    for f in features:
        ndvi, ndwi, qstate = f[ndvi_col], f[ndwi_col], f[quantum_col]
        if ndwi > WATER_NDWI:
            preds.append(0)  # water
        elif ndvi > VEG_NDVI_HIGH:
            preds.append(2)  # vegetation
        elif (ndvi > VEG_NDVI_LOW) and (ndwi > WETLAND_NDWI_MIN or qstate > 0.1):
            preds.append(1)  # wetland
        else:
            preds.append(3)  # bare/urban
    return np.array(preds)


# --- 6. Map Generation & Cleanup ---

def create_classification_map(segments, pred_indices):
    class_map = np.full(segments.shape, -1, dtype=np.int32)
    for i, seg_id in enumerate(range(1, np.max(segments) + 1)):
        if i < len(pred_indices):
            class_map[segments == seg_id] = pred_indices[i]
    return class_map


def majority_filter(img, size=3):
    return generic_filter(img, lambda x: np.bincount(x.astype(int)).argmax(),
                          size=size, mode='constant', cval=0)


# --- 7. Main Pipeline ---

def run_pipeline():
    RESIZE_FACTOR = 0.5
    safe_folder = "wetland_data/S2C_MSIL2A_20250930T043721_N0511_R033_T45QXE_20250930T074818.SAFE"
    bbox = None

    print("--- Loading Sentinel-2 10 m bands ---")
    s2_img, profile = load_sentinel2_r10_bands(safe_folder, resize_factor=RESIZE_FACTOR, bbox=bbox)
    if s2_img is None:
        return
    target_shape = s2_img[0].shape

    print("--- Loading Sentinel-2 SWIR 20 m bands ---")
    swir_bands = load_sentinel2_r20_swir(safe_folder, target_shape)
    if swir_bands is not None:
        s2_img = np.vstack([s2_img, swir_bands])

    ndvi, ndwi = calculate_indices(s2_img)
    s2_enhanced = np.vstack([s2_img, ndvi[np.newaxis, :, :], ndwi[np.newaxis, :, :]])
    s2_norm = normalize_image(s2_enhanced)

    print("--- Quantum State Fusion ---")
    fused_img = quantum_state_fusion(s2_norm)

    print("--- Image Segmentation ---")
    n_segments = int(2500 * (RESIZE_FACTOR ** 2 * 4))
    segments = adaptive_segmentation(s2_norm, n_segments=n_segments, compactness=25)

    print("--- Feature Extraction ---")
    final_stack = np.vstack([s2_enhanced, fused_img[np.newaxis, :, :]])
    features = extract_segment_features(final_stack, segments)

    print("--- Classification ---")
    pred_idx = final_classifier(features, ndvi_col=6, ndwi_col=7, quantum_col=8)

    print("--- Map Generation ---")
    class_map = create_classification_map(segments, pred_idx)
    cleaned = majority_filter(class_map, size=3)

    print("--- Displaying Map ---")
    colors = ['blue', 'cyan', 'darkgreen', 'saddlebrown']
    labels = ['Permanent Water', 'Herbaceous Wetland', 'Vegetation', 'Bare/Urban']
    cmap = mcolors.ListedColormap(colors)

    plt.figure(figsize=(12, 12))
    im = plt.imshow(cleaned, cmap=cmap, vmin=0, vmax=len(colors)-1)
    cbar = plt.colorbar(im, ticks=np.arange(len(labels)), shrink=0.75)
    cbar.ax.set_yticklabels(labels)
    plt.title("Quantum + SWIR Enhanced Wetland Classification")
    plt.xlabel("Pixel X")
    plt.ylabel("Pixel Y")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    run_pipeline()

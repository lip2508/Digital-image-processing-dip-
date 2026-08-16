import cv2
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import os
import sys

# ==========================================
# SPYDER COMPATIBILITY SETUP
# ==========================================
# Spyder replaces sys.stdout with its own TTYOutStream which does NOT support
# reconfigure(). This wrapper calls flush() directly, which TTYOutStream does
# support, so prints appear immediately in the console.
def flush_print(*args, **kwargs):
    """print() that always flushes — works in Spyder and plain terminal."""
    print(*args, **kwargs)
    try:
        sys.stdout.flush()
    except Exception:
        pass

# Set an interactive matplotlib backend so figures open in a window.
# Tries Qt5Agg first, falls back to TkAgg.
# If plots still do not appear after this, go to:
#   Tools > Preferences > IPython console > Graphics > Backend → Qt5
#   then restart the kernel (Consoles > Restart kernel).
for _backend in ('Qt5Agg', 'TkAgg'):
    try:
        matplotlib.use(_backend)
        break
    except Exception:
        continue


# ==========================================
# TASK B: PARAGRAPHS EXTRACTION
# ==========================================

def get_histogram_cuts(projection, threshold=0):
    """
    Finds contiguous regions in a pixel projection where the pixel
    count exceeds the given threshold.

    Returns a list of (start, end) index tuples.
    """
    in_bounds = False
    start = 0
    cuts = []

    for idx, val in enumerate(projection):
        if val > threshold and not in_bounds:
            in_bounds = True
            start = idx
        elif val <= threshold and in_bounds:
            in_bounds = False
            cuts.append((start, idx))

    if in_bounds:
        cuts.append((start, len(projection)))

    return cuts


def plot_histogram_projections(img, vert_proj, horiz_proj):
    """
    Visualises the vertical and horizontal histogram projections.
    Uses plt.pause() so Spyder actually renders the figure.
    """
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    try:
        fig.canvas.manager.set_window_title("Histogram Projections")
    except Exception:
        pass  # Some backends do not support set_window_title

    # 1. Grayscale image
    axes[0].imshow(img, cmap='gray')
    axes[0].set_title("1. Document Image")
    axes[0].axis('off')

    # 2. Vertical projection (column segmentation)
    axes[1].plot(vert_proj, color='navy')
    axes[1].set_title("2. Vertical Projection (Columns)")
    axes[1].set_xlabel("Width (Pixels)")
    axes[1].set_ylabel("Text Pixel Count")
    axes[1].grid(True, linestyle='--', alpha=0.5)

    # 3. Horizontal projection (row segmentation)
    axes[2].plot(horiz_proj, range(len(horiz_proj)), color='darkred')
    axes[2].invert_yaxis()
    axes[2].set_title("3. Horizontal Projection (Rows)")
    axes[2].set_xlabel("Text Pixel Count")
    axes[2].set_ylabel("Height (Pixels)")
    axes[2].grid(True, linestyle='--', alpha=0.5)

    plt.tight_layout()
    plt.show()
    plt.pause(0.5)  # Required for Spyder to actually render the figure
    flush_print("  [Plot] Histogram projections displayed.")


def plot_all_extracted_paragraphs(paragraphs):
    """
    Plots all extracted paragraphs stacked vertically in reading order.
    """
    num_paras = len(paragraphs)
    if num_paras == 0:
        flush_print("  [Warning] No valid paragraphs found to plot.")
        return

    fig, axes = plt.subplots(num_paras, 1, figsize=(8, max(2 * num_paras, 3)))
    try:
        fig.canvas.manager.set_window_title("Extracted Paragraphs")
    except Exception:
        pass

    # Ensure axes is always a list even when there is only one subplot
    if num_paras == 1:
        axes = [axes]

    for idx, para in enumerate(paragraphs):
        axes[idx].imshow(cv2.cvtColor(para, cv2.COLOR_BGR2RGB))
        axes[idx].set_title(f"Extracted Paragraph #{idx + 1}", fontsize=10)
        axes[idx].axis('off')

    plt.tight_layout()
    plt.show()
    plt.pause(0.5)  # Required for Spyder to actually render the figure
    flush_print(f"  [Plot] {num_paras} paragraph(s) displayed.")


def extract_paragraphs(image_path):
    """
    Identifies, extracts, and orders paragraphs from a document image
    using horizontal and vertical histogram projections.

    Parameters
    ----------
    image_path : str
        Path to the input image file.

    Returns
    -------
    list of numpy.ndarray
        Cropped BGR images of each detected paragraph, in reading order.
    """
    flush_print(f"\n{'='*50}")
    flush_print(f"  Processing: {image_path}")
    flush_print(f"{'='*50}")

    # --- File validation ---
    if not os.path.exists(image_path):
        flush_print(f"\n  [ERROR] File not found: '{image_path}'")
        flush_print(f"  Current working directory: {os.getcwd()}")
        flush_print("  Files in current directory:")
        for f in os.listdir('.'):
            flush_print(f"    - {f}")
        return []

    img = cv2.imread(image_path)
    if img is None:
        flush_print(f"\n  [ERROR] OpenCV could not read '{image_path}'.")
        flush_print("  The file may be corrupted or in an unsupported format.")
        return []

    flush_print(f"  Image loaded: {img.shape[1]}w x {img.shape[0]}h pixels, "
                f"{img.shape[2]} channels")

    # --- Pre-processing ---
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Invert threshold: text pixels → 1, background → 0
    _, binary = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)
    binary_bin = binary // 255

    # --- Histogram projections ---
    vert_proj  = np.sum(binary_bin, axis=0)  # Sum across rows   → column profile
    horiz_proj = np.sum(binary_bin, axis=1)  # Sum across columns → row profile

    flush_print("\n  Displaying histogram projections...")
    plot_histogram_projections(gray, vert_proj, horiz_proj)

    # --- Column detection (left → right) ---
    col_cuts = get_histogram_cuts(vert_proj, threshold=5)
    flush_print(f"\n  Detected {len(col_cuts)} vertical text column(s).")

    paragraphs = []

    for col_idx, (c_start, c_end) in enumerate(col_cuts):
        col_width = c_end - c_start

        # Skip very narrow columns (noise / vertical rules)
        if col_width < 20:
            flush_print(f"  [Skip] Column {col_idx + 1}: too narrow ({col_width}px)")
            continue

        # --- Row detection within this column ---
        col_roi        = binary_bin[:, c_start:c_end]
        col_horiz_proj = np.sum(col_roi, axis=1)
        row_cuts       = get_histogram_cuts(col_horiz_proj, threshold=1)

        for r_start, r_end in row_cuts:
            row_height = r_end - r_start

            # Skip very short regions (single-pixel noise / horizontal rules)
            if row_height < 15:
                continue

            p_crop = img[r_start:r_end, c_start:c_end]
            paragraphs.append(p_crop)

    flush_print(f"\n  Successfully extracted {len(paragraphs)} paragraph(s).")

    if paragraphs:
        flush_print("  Displaying extracted paragraphs...")
        plot_all_extracted_paragraphs(paragraphs)
    else:
        flush_print("  [Warning] No paragraphs extracted — try lowering the threshold values.")

    return paragraphs


# ==========================================
# MAIN EXECUTION
# ==========================================

if __name__ == "__main__":
    target_image = '008.png'

    # Fall back to any image in the working directory if target not found
    if not os.path.exists(target_image):
        supported_exts = ('.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.tif')
        found_images = [
            f for f in os.listdir('.')
            if os.path.isfile(f) and f.lower().endswith(supported_exts)
        ]

        if found_images:
            target_image = found_images[0]
            flush_print(f"[Notice] '008.png' not found. Using '{target_image}' instead.")
        else:
            flush_print(f"[ERROR] No image files found in: {os.getcwd()}")
            flush_print("        Place an image in the same folder as this script and re-run.")
            raise SystemExit(1)

    extracted_paragraphs = extract_paragraphs(target_image)
    flush_print(f"\n[Done] Extracted {len(extracted_paragraphs)} paragraph(s) total.")
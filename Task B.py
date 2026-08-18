# -*- coding: utf-8 -*-
"""
Created on Tue Aug 11 21:59:09 2026
Course Code : CS2014

Task B : Paragraph Extraction

@author: Irfan Wafi bin Ramli, Muhammad Alif Hakimi bin Roslan
"""

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
 
 
def load_and_binarize(image_path):
    # convert to grayscale, then threshold to binary (Otsu's method picks the threshold)
    # text = foreground (1/white), background = 0/black
    img = cv2.imread(image_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return img, binary
 
 
def find_zero_runs(profile, min_gap):
    # find stretches of 0s in the histogram profile (these are the gaps)
    is_zero = profile == 0
    runs = []
    in_run = False
    start = 0
    for i, val in enumerate(is_zero):
        if val and not in_run:
            start = i
            in_run = True
        elif not val and in_run:
            runs.append((start, i))
            in_run = False
    if in_run:
        runs.append((start, len(profile)))
    return [r for r in runs if (r[1] - r[0]) >= min_gap]   # ignore tiny gaps (noise)
 
 
def detect_table_boxes(binary):
    # tables = long straight horizontal/vertical lines, text isn't
    # use a long thin structuring element (SE) + erosion then dilation so only long lines survive
    h, w = binary.shape
 
    horiz_se = cv2.getStructuringElement(cv2.MORPH_RECT, (max(w // 20, 20), 1))
    horiz_lines = cv2.erode(binary, horiz_se)
    horiz_lines = cv2.dilate(horiz_lines, horiz_se)
 
    vert_se = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(h // 80, 20)))
    vert_lines = cv2.erode(binary, vert_se)
    vert_lines = cv2.dilate(vert_lines, vert_se)
 
    table_mask = cv2.bitwise_or(horiz_lines, vert_lines)   # table = has either kind of line
 
    contours, _ = cv2.findContours(table_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    table_boxes = []
    for c in contours:
        x, y, bw, bh = cv2.boundingRect(c)
        if bw > 0.15 * w and bh > 0.03 * h:   # must be reasonably big, skip stray lines
            table_boxes.append((x, y, bw, bh))
 
    return table_boxes
 
 
def detect_image_boxes(original, min_area_ratio=0.01):
    # photos aren't just black text on white background - they have colour
    # and a wide spread of grey values, so flag pixels that are colourful
    # (high saturation) or mid-grey, then group them into blobs
    h, w = original.shape[:2]
    hsv = cv2.cvtColor(original, cv2.COLOR_BGR2HSV)
    saturation = hsv[:, :, 1]
    gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
 
    colourful = saturation > 25
    mid_grey = (gray > 60) & (gray < 200)
    photo_like = (colourful | mid_grey).astype(np.uint8) * 255
 
    # closing (dilation then erosion) fills small gaps and joins the blob together
    se = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25))
    photo_mask = cv2.morphologyEx(photo_like, cv2.MORPH_CLOSE, se)
    photo_mask = cv2.dilate(photo_mask, se, iterations=1)
 
    contours, _ = cv2.findContours(photo_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    image_boxes = []
    for c in contours:
        x, y, bw, bh = cv2.boundingRect(c)
        area_ratio = (bw * bh) / (w * h)
        if area_ratio < min_area_ratio:
            continue
        region = photo_like[y:y + bh, x:x + bw]
        fill_ratio = np.count_nonzero(region) / (bw * bh)
        if fill_ratio > 0.4:   # box must be mostly photo pixels, not just touching one
            image_boxes.append((x, y, bw, bh))
 
    return image_boxes
 
 
def remove_regions(binary, boxes, padding=6):
    # blank out table/image boxes so paragraph detection ignores them
    cleaned = binary.copy()
    h, w = cleaned.shape
    for (x, y, bw, bh) in boxes:
        x0, y0 = max(0, x - padding), max(0, y - padding)
        x1, y1 = min(w, x + bw + padding), min(h, y + bh + padding)
        cleaned[y0:y1, x0:x1] = 0
    return cleaned
 
 
def detect_columns(binary, min_gap_width=25):
    # vertical projection: sum foreground pixels per column
    # wide zero-gap = empty gutter between two columns
    h, w = binary.shape
    col_profile = np.sum(binary > 0, axis=0)
    gaps = find_zero_runs(col_profile, min_gap_width)
 
    boundaries = [0] + [g[0] for g in gaps if g[0] > 0] + \
                 [g[1] for g in gaps if g[1] < w] + [w]
    boundaries = sorted(set(boundaries))
 
    columns = []
    for i in range(len(boundaries) - 1):
        x_start, x_end = boundaries[i], boundaries[i + 1]
        strip = col_profile[x_start:x_end]
        if np.count_nonzero(strip) > 0:   # skip empty margins
            columns.append((x_start, x_end))
 
    return columns
 
 
def detect_paragraphs_in_column(binary, x_start, x_end,
                                 min_line_gap=3, paragraph_gap_factor=1.8):
    # horizontal projection within this column: sum foreground pixels per row
    # small gap between rows = normal line spacing, bigger gap = new paragraph
    column_strip = binary[:, x_start:x_end]
    row_profile = np.sum(column_strip > 0, axis=1)
    h = len(row_profile)
 
    # get the line-bands (rows that contain text)
    has_text = row_profile > 0
    line_bands = []
    in_band = False
    start = 0
    for y, val in enumerate(has_text):
        if val and not in_band:
            start = y
            in_band = True
        elif not val and in_band:
            line_bands.append((start, y))
            in_band = False
    if in_band:
        line_bands.append((start, h))
 
    if not line_bands:
        return []
 
    # median gap = normal line spacing, threshold = what counts as a paragraph break
    gaps_between = [line_bands[i][0] - line_bands[i - 1][1]
                     for i in range(1, len(line_bands))]
    median_gap = np.median(gaps_between) if gaps_between else 0
    paragraph_gap_threshold = max(median_gap * paragraph_gap_factor, min_line_gap)
 
    # merge line-bands into paragraphs using that threshold
    paragraphs = []
    current_start, current_end = line_bands[0]
    for i in range(1, len(line_bands)):
        gap = line_bands[i][0] - current_end
        if gap > paragraph_gap_threshold:
            paragraphs.append((current_start, current_end))
            current_start, current_end = line_bands[i]
        else:
            current_end = line_bands[i][1]
    paragraphs.append((current_start, current_end))
 
    # fix: a single-line "paragraph" is almost always the last line of the
    # paragraph before it (e.g. "nunc.") - merge it back up
    fixed_paragraphs = []
    for (y1, y2) in paragraphs:
        is_single_line = any(y1 == b[0] and y2 == b[1] for b in line_bands) and \
                          not any(b[0] > y1 and b[1] < y2 for b in line_bands)
        if fixed_paragraphs and is_single_line:
            prev_y1, _ = fixed_paragraphs[-1]
            fixed_paragraphs[-1] = (prev_y1, y2)
        else:
            fixed_paragraphs.append((y1, y2))
 
    boxes = [(x_start, y1, x_end, y2) for (y1, y2) in fixed_paragraphs]
    return boxes
 
 
def extract_paragraphs(image_path, output_dir, padding=10, min_gap_width=25):
    os.makedirs(output_dir, exist_ok=True)
    original, binary = load_and_binarize(image_path)
    h, w = binary.shape
 
    # remove tables and images first so they're not mistaken for text
    table_boxes = detect_table_boxes(binary)
    image_boxes = detect_image_boxes(original)
    binary_clean = remove_regions(binary, table_boxes + image_boxes)
 
    columns = detect_columns(binary_clean, min_gap_width=min_gap_width)
 
    # left-to-right columns, each already top-to-bottom = correct reading order
    all_paragraphs = []
    for (x_start, x_end) in columns:
        boxes = detect_paragraphs_in_column(binary_clean, x_start, x_end)
        all_paragraphs.extend(boxes)
 
    overview = original.copy()
    saved_paths = []
    for idx, (x1, y1, x2, y2) in enumerate(all_paragraphs, start=1):
        # small padding so descenders (g/p/y) don't get clipped
        px1 = max(0, x1 - padding)
        py1 = max(0, y1 - padding)
        px2 = min(w, x2 + padding)
        py2 = min(h, y2 + padding)
 
        crop = original[py1:py2, px1:px2]
        out_path = os.path.join(output_dir, f"paragraph_{idx}.png")
        cv2.imwrite(out_path, crop)
        saved_paths.append(out_path)
 
        cv2.rectangle(overview, (px1, py1), (px2, py2), (0, 0, 255), 3)
        cv2.putText(overview, str(idx), (px1 + 5, py1 + 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
 
    # mark excluded table/image boxes on the overview too
    for (x, y, bw, bh) in table_boxes:
        cv2.rectangle(overview, (x, y), (x + bw, y + bh), (255, 0, 0), 3)
        cv2.putText(overview, "TABLE (excluded)", (x, max(0, y - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
    for (x, y, bw, bh) in image_boxes:
        cv2.rectangle(overview, (x, y), (x + bw, y + bh), (0, 165, 255), 3)
        cv2.putText(overview, "IMAGE (excluded)", (x, max(0, y - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 165, 255), 2)
 
    overview_path = os.path.join(output_dir, "overview.png")
    cv2.imwrite(overview_path, overview)
 
    print(f"[{os.path.basename(image_path)}] "
          f"{len(columns)} column(s), {len(table_boxes)} table(s) + {len(image_boxes)} image(s) excluded, "
          f"{len(all_paragraphs)} paragraph(s) saved -> {output_dir}")
 
    return saved_paths, overview_path
 
 
def plot_projection_profiles(image_path, save_path):
    # plots the row/column histogram profiles, like the diagram in the assignment sheet
    _, binary = load_and_binarize(image_path)
    col_profile = np.sum(binary > 0, axis=0)
    row_profile = np.sum(binary > 0, axis=1)
 
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].plot(col_profile)
    axes[0].set_title("Column (vertical) projection profile")
    axes[0].set_xlabel("Column number (x)")
    axes[0].set_ylabel("Foreground pixel count")
 
    axes[1].plot(row_profile)
    axes[1].set_title("Row (horizontal) projection profile")
    axes[1].set_xlabel("Row number (y)")
    axes[1].set_ylabel("Foreground pixel count")
 
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
 
 
if __name__ == "__main__":
    # use input_images folder if it exists, otherwise read from the script's own folder
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    input_images_subfolder = os.path.join(SCRIPT_DIR, "input_images")
 
    if os.path.isdir(input_images_subfolder):
        INPUT_DIR = input_images_subfolder
    else:
        INPUT_DIR = SCRIPT_DIR
        print(f"NOTE: no 'input_images' folder found, reading papers directly from: {INPUT_DIR}\n")
 
    OUTPUT_DIR = os.path.join(SCRIPT_DIR, "output")
 
    # only grab files named as numbers (001.png etc)
    paper_files = [f for f in sorted(os.listdir(INPUT_DIR))
                    if f.lower().endswith(".png") and os.path.splitext(f)[0].isdigit()]
 
    if not paper_files:
        print(f"ERROR: couldn't find any paper images (001.png etc) in {INPUT_DIR}")
 
    for filename in paper_files:
        image_path = os.path.join(INPUT_DIR, filename)
        paper_name = os.path.splitext(filename)[0]
        paper_output_dir = os.path.join(OUTPUT_DIR, paper_name)
        extract_paragraphs(image_path, paper_output_dir)
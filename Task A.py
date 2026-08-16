import cv2
import numpy as np
import os

# Force Spyder to show plots in the Plots tab
try:
    from IPython import get_ipython
    get_ipython().run_line_magic('matplotlib', 'inline')
except:
    pass

import matplotlib.pyplot as plt

# ==========================================
# TASK A: YOUTUBE VIDEO PROCESSING
# ==========================================

def is_nighttime(frame, threshold=120):
    """Detects if frame is nighttime using average HSV brightness."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    avg_brightness = np.mean(hsv[:, :, 2])
    return avg_brightness < threshold, avg_brightness

def adjust_brightness(frame, beta=50):
    """Increases video brightness for nighttime frames."""
    return cv2.convertScaleAbs(frame, alpha=1.0, beta=beta)

def get_brightness_input(video_name, avg_brightness, sample_frame):
    """
    Lets user preview different brightness levels on a sample frame
    and confirm when satisfied.
    """
    print(f"[NIGHTTIME DETECTED] Video: {video_name}")
    print(f"  Average brightness: {avg_brightness:.1f} (below threshold)")
    print(f"  Preview different brightness values below. Type 'done' to confirm.")

    beta = 50  # default starting value
    while True:
        # Show preview of current brightness
        preview = adjust_brightness(sample_frame, beta=beta)
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        axes[0].imshow(cv2.cvtColor(sample_frame, cv2.COLOR_BGR2RGB))
        axes[0].set_title(f"Original (Brightness: {avg_brightness:.1f})")
        axes[0].axis("off")
        axes[1].imshow(cv2.cvtColor(preview, cv2.COLOR_BGR2RGB))
        axes[1].set_title(f"Preview (Brightness +{beta})")
        axes[1].axis("off")
        fig.suptitle(f"Brightness Preview — {video_name}", fontsize=13, fontweight="bold")
        plt.tight_layout()
        plt.show()

        user_input = input(f"  Current value: {beta}. Enter new value (1-255) or type 'done' to confirm: ").strip()
        if user_input.lower() == "done":
            print(f"  Confirmed brightness increase: {beta}")
            plt.close("all")
            return beta
        try:
            new_beta = int(user_input)
            if 1 <= new_beta <= 255:
                beta = new_beta
                plt.close("all")
            else:
                print("  Please enter a value between 1 and 255.")
        except ValueError:
            print("  Invalid input. Please enter a whole number or 'done'.")

def blur_faces(frame, face_cascade):
    """Detects camera-facing faces using Haar Cascade and applies Gaussian blur."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
    )
    for (x, y, w, h) in faces:
        roi = frame[y:y+h, x:x+w]
        blurred_roi = cv2.GaussianBlur(roi, (31, 31), 30)
        frame[y:y+h, x:x+w] = blurred_roi
    return frame

def overlay_talking_head(background, overlay, position=(10, 10)):
    """Overlays talking head video (BGR frame) onto background at given position."""
    if overlay is None:
        return background
    x, y = position
    h_bg, w_bg = background.shape[:2]
    h_ol, w_ol = overlay.shape[:2]
    if x < 0 or y < 0 or x + w_ol > w_bg or y + h_ol > h_bg:
        return background
    background[y:y+h_ol, x:x+w_ol] = overlay
    return background

def overlay_watermark(background, watermark, alpha=1.0):
    """
    Overlays a full-frame watermark PNG onto the video frame.
    Black pixels are treated as transparent.
    alpha controls fade-in (0.0 = invisible, 1.0 = fully visible).
    """
    if watermark is None:
        return background
    h_bg, w_bg = background.shape[:2]
    wm_resized = cv2.resize(watermark, (w_bg, h_bg))
    # Mask: non-black pixels are the watermark image content
    mask = np.any(wm_resized > 10, axis=2)
    if alpha >= 1.0:
        background[mask] = wm_resized[mask]
    else:
        # Blend watermark pixels onto background with alpha
        bg_copy = background.copy()
        bg_copy[mask] = (
            alpha * wm_resized[mask].astype(np.float32) +
            (1 - alpha) * background[mask].astype(np.float32)
        ).astype(np.uint8)
        return bg_copy
    return background

def plot_frame_comparison(original, processed, brightness_val, is_night, video_name):
    """Plots original vs processed frame 15 side by side in Spyder Plots tab."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].imshow(cv2.cvtColor(original, cv2.COLOR_BGR2RGB))
    axes[0].set_title(f"Original Frame (Avg Brightness: {brightness_val:.1f})")
    axes[0].axis('off')

    status = "Nighttime (Brightened)" if is_night else "Daytime"
    axes[1].imshow(cv2.cvtColor(processed, cv2.COLOR_BGR2RGB))
    axes[1].set_title(f"Processed Frame [{status}]")
    axes[1].axis('off')

    fig.suptitle(f"Video: {video_name}", fontsize=13, fontweight='bold')
    plt.tight_layout()

    save_name = f'frame15_{video_name}.png'
    plt.savefig(save_name, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"  Frame 15 comparison saved as '{save_name}'")

def process_youtube_video(input_video_path, talking_video_path, endscreen_video_path,
                          wm1_path, wm2_path, output_video_path):
    """Processes a single video with all Task A steps."""

    video_name = os.path.splitext(os.path.basename(input_video_path))[0]
    print(f"\n{'='*50}")
    print(f"Processing: {input_video_path}")
    print(f"{'='*50}")

    if not os.path.exists(input_video_path):
        print(f"  Error: '{input_video_path}' not found! Skipping.")
        return

    # Load face detector (compulsory face_detector.xml)
    face_cascade = cv2.CascadeClassifier('face_detector.xml')
    if face_cascade.empty():
        print("  Error: 'face_detector.xml' not found in working directory!")
        return

    # Load full-frame watermark images
    wm1 = cv2.imread(wm1_path) if os.path.exists(wm1_path) else None
    wm2 = cv2.imread(wm2_path) if os.path.exists(wm2_path) else None
    if wm1 is None:
        print(f"  Warning: Watermark '{wm1_path}' not found.")
    if wm2 is None:
        print(f"  Warning: Watermark '{wm2_path}' not found.")

    # Open main video
    cap = cv2.VideoCapture(input_video_path)
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    if fps <= 0:
        fps = 30
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Open talking head video
    talking_cap = cv2.VideoCapture(talking_video_path) if os.path.exists(talking_video_path) else None
    if talking_cap is None:
        print(f"  Warning: Talking video '{talking_video_path}' not found.")

    # Output writer — XVID .avi (reliable on Windows)
    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))
    if not out.isOpened():
        print(f"  Error: Could not open VideoWriter for '{output_video_path}'. Skipping.")
        cap.release()
        return

    # Talking head overlay size: 25% of frame
    overlay_w = int(width  * 0.25)
    overlay_h = int(height * 0.25)

    # Watermark timing
    wm_display_frames = 5 * fps   # show each watermark for 5 seconds
    wm_fade_frames    = int(0.5 * fps)  # 0.5 second fade-in animation

    # Pre-check first frame to detect day/night before processing loop
    ret_check, first_frame = cap.read()
    if not ret_check:
        print("  Error: Could not read video frames.")
        cap.release()
        return
    _, avg_b_check = is_nighttime(first_frame)
    night_check, _ = is_nighttime(first_frame)
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # reset to beginning

    # If nighttime, let user preview and confirm brightness before processing
    user_beta = 50  # default
    if night_check:
        user_beta = get_brightness_input(video_name, avg_b_check, first_frame)
        print(f"  Brightness increase set to: {user_beta}")

    frame_count = 0
    plot_done = False

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        original_frame = frame.copy()
        frame_count += 1

        # Step 1: Day/Night detection
        night_flag, avg_b = is_nighttime(frame)
        if night_flag:
            frame = adjust_brightness(frame, beta=user_beta)

        # Save brightness-adjusted frame for plot (before watermark/talking head)
        plot_frame = frame.copy()

        # Step 2: Blur all detected faces
        frame = blur_faces(frame, face_cascade)

        # Step 3: Overlay talking head (top-left, loops)
        if talking_cap is not None:
            t_ret, t_frame = talking_cap.read()
            if not t_ret:
                talking_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                t_ret, t_frame = talking_cap.read()
            if t_ret:
                t_resized = cv2.resize(t_frame, (overlay_w, overlay_h))
                frame = overlay_talking_head(frame, t_resized, position=(10, 10))

        # Step 4: Alternate watermarks every 5s with fade-in animation
        pos_in_cycle = (frame_count - 1) % wm_display_frames  # position within current 5s window
        interval     = (frame_count - 1) // wm_display_frames  # which 5s interval
        active_wm    = wm1 if interval % 2 == 0 else wm2

        # Fade-in: first 0.5s of each interval ramps alpha 0→1
        if pos_in_cycle < wm_fade_frames:
            alpha = (pos_in_cycle + 1) / wm_fade_frames
        else:
            alpha = 1.0

        frame = overlay_watermark(frame, active_wm, alpha=alpha)

        out.write(frame)

        # Plot frame 15: original vs brightness-adjusted only (no watermark/talking head)
        if frame_count == 15 and not plot_done:
            plot_frame_comparison(original_frame, plot_frame, avg_b, night_flag, video_name)
            plot_done = True

    cap.release()
    if talking_cap is not None:
        talking_cap.release()

    # Step 5: Append endscreen video
    if os.path.exists(endscreen_video_path):
        print("  Appending endscreen...")
        end_cap = cv2.VideoCapture(endscreen_video_path)
        while end_cap.isOpened():
            ret, e_frame = end_cap.read()
            if not ret:
                break
            e_resized = cv2.resize(e_frame, (width, height))
            out.write(e_resized)
        end_cap.release()
    else:
        print(f"  Warning: Endscreen '{endscreen_video_path}' not found.")

    out.release()
    print(f"  Done! Output saved to: '{output_video_path}' ({frame_count} frames)")


# ==========================================
# RUN TASK A — ALL 4 VIDEOS
# ==========================================
if __name__ == "__main__":

    # Show all files in working directory
    print("Files found in working directory:")
    for f in sorted(os.listdir('.')):
        print(f"  {f}")
    print()

    # Shared assets
    TALKING   = 'talking.mp4'
    ENDSCREEN = 'endscreen.mp4'
    WM1       = 'watermark1.png'
    WM2       = 'watermark2.png'

    # All 4 input videos (inside 'Recorded Videos (4)' subfolder)
    video_folder = 'Recorded Videos (4)'
    videos = [
        (f'{video_folder}/alley.mp4',     'output_alley.avi'),
        (f'{video_folder}/office.mp4',    'output_office.avi'),
        (f'{video_folder}/singapore.mp4', 'output_singapore.avi'),
        (f'{video_folder}/traffic.mp4',   'output_traffic.avi'),
    ]

    for input_vid, output_vid in videos:
        if os.path.exists(input_vid):
            process_youtube_video(
                input_video_path     = input_vid,
                talking_video_path   = TALKING,
                endscreen_video_path = ENDSCREEN,
                wm1_path             = WM1,
                wm2_path             = WM2,
                output_video_path    = output_vid
            )
        else:
            print(f"\nSkipping '{input_vid}' — file not found.")

    print("\n\nAll videos processed!")
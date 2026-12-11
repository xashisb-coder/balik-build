import math
import random
import threading
import time
import cv2
import mss
import numpy as np
import pydirectinput
from pynput import keyboard, mouse

pydirectinput.PAUSE = 0

TRIGGER_DELAY = 1.5
SCAN_TIMEOUT = 22.0
CLICK_COOLDOWN = 0.35
RING_SAMPLES = 36
LEAD_FRAMES = 1.2

running = True
is_clicking = False
armed = threading.Event()


def find_pink_circle(frame_bgr):
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    m1 = cv2.inRange(hsv, np.array([155, 110, 120]), np.array([180, 255, 255]))
    m2 = cv2.inRange(hsv, np.array([0, 110, 120]), np.array([10, 255, 255]))
    contours, _ = cv2.findContours(cv2.bitwise_or(m1, m2), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best = max((c for c in contours if cv2.contourArea(c) > 12000), key=cv2.contourArea, default=None)
    if best is None:
        return None
    (cx, cy), radius = cv2.minEnclosingCircle(best)
    return (int(cx), int(cy), int(radius)) if radius >= 60 else None


def has_red_timer(frame_bgr, cx, cy, radius):
    h, w = frame_bgr.shape[:2]
    y1, y2 = min(h - 1, int(cy + radius * 1.25)), min(h, int(cy + radius * 2.15))
    x1, x2 = max(0, int(cx - radius * 1.4)), min(w, int(cx + radius * 1.4))
    if y2 <= y1 or x2 <= x1:
        return False
    hsv = cv2.cvtColor(frame_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
    m1 = cv2.inRange(hsv, np.array([160, 120, 120]), np.array([180, 255, 255]))
    m2 = cv2.inRange(hsv, np.array([0, 120, 120]), np.array([10, 255, 255]))
    return cv2.countNonZero(cv2.bitwise_or(m1, m2)) > 400


def ring_green_state(frame_bgr, cx, cy, radius):
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    h, w = hsv.shape[:2]
    green_hits = 0
    pink_hits = 0

    for i in range(RING_SAMPLES):
        ang = (2.0 * math.pi * i) / RING_SAMPLES
        px = int(cx + math.cos(ang) * radius)
        py = int(cy + math.sin(ang) * radius)
        if not (4 <= px < w - 4 and 4 <= py < h - 4):
            continue
        patch = hsv[py - 3:py + 4, px - 3:px + 4]
        h_med = float(np.median(patch[:, :, 0]))
        s_med = float(np.median(patch[:, :, 1]))
        v_med = float(np.median(patch[:, :, 2]))

        if 5 <= h_med <= 26 and s_med > 90:
            continue
        if 56 <= h_med <= 82 and s_med >= 145 and v_med >= 165:
            green_hits += 1
        elif (h_med >= 150 or h_med <= 12) and s_med >= 100 and v_med >= 120:
            pink_hits += 1

    return green_hits, pink_hits


def slice_bounds(frame_shape, cx, cy, pad):
    h, w = frame_shape[:2]
    return max(0, cx - pad), max(0, cy - pad), min(w, cx + pad), min(h, cy + pad)


def capture_clean_bg(sct, monitor, x1, y1, x2, y2):
    samples = []
    for _ in range(5):
        frame = np.array(sct.grab(monitor))[:, :, :3]
        samples.append(frame[y1:y2, x1:x2])
        time.sleep(0.06)
    return np.median(np.stack(samples, axis=0), axis=0).astype(np.uint8)


def locate_fish_in_crop(crop_bgr, bg_bgr, local_cx, local_cy, r_inner):
    diff = cv2.absdiff(crop_bgr, bg_bgr)
    gray_diff = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
    _, motion = cv2.threshold(gray_diff, 20, 255, cv2.THRESH_BINARY)

    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    orange_net = cv2.inRange(hsv, np.array([5, 110, 90]), np.array([26, 255, 255]))
    orange_net = cv2.dilate(orange_net, np.ones((11, 11), np.uint8))

    ch, cw = crop_bgr.shape[:2]
    zone = np.zeros((ch, cw), dtype=np.uint8)
    cv2.circle(zone, (local_cx, local_cy), r_inner, 255, -1)

    clean = cv2.bitwise_and(motion, zone)
    clean = cv2.bitwise_and(clean, cv2.bitwise_not(orange_net))
    clean = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    clean = cv2.morphologyEx(clean, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    contours, _ = cv2.findContours(clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    best_score = -1.0
    best_contour = None
    for c in contours:
        area = cv2.contourArea(c)
        if not (320 <= area <= 4200):
            continue
        x, y, w, h = cv2.boundingRect(c)
        roi_gray = gray[y:y + h, x:x + w]
        # Baligin koyu gozu baloncuklara gore daha dusuk min parlaklik verir
        dark_bonus = max(0, 120 - int(np.min(roi_gray))) * 12.0
        score = area + dark_bonus
        if score > best_score:
            best_score = score
            best_contour = c

    if best_contour is None:
        return None
    m = cv2.moments(best_contour)
    if m["m00"] == 0:
        return None
    return int(m["m10"] / m["m00"]), int(m["m01"] / m["m00"])


def play_minigame(sct, monitor):
    global is_clicking
    time.sleep(TRIGGER_DELAY)
    wait_end = time.time() + SCAN_TIMEOUT
    circle = None
    first_shape = None

    while running and time.time() < wait_end:
        frame = np.array(sct.grab(monitor))[:, :, :3]
        found = find_pink_circle(frame)
        if found and has_red_timer(frame, *found):
            circle = found
            first_shape = frame.shape
            break
        time.sleep(0.05)

    if circle is None:
        return

    cx, cy, radius = circle
    pad = int(radius * 0.92)
    x1, y1, x2, y2 = slice_bounds(first_shape, cx, cy, pad)
    local_cx, local_cy = cx - x1, cy - y1
    bg_crop = capture_clean_bg(sct, monitor, x1, y1, x2, y2)

    last_click = 0.0
    miss_timer_frames = 0
    was_green = False
    prev_pos = None
    last_pos = None

    while running:
        frame = np.array(sct.grab(monitor))[:, :, :3]
        if not has_red_timer(frame, cx, cy, radius):
            miss_timer_frames += 1
            if miss_timer_frames >= 8:
                break
        else:
            miss_timer_frames = 0

        crop = frame[y1:y2, x1:x2]
        pos = locate_fish_in_crop(crop, bg_crop, local_cx, local_cy, int(radius * 0.88))
        if pos is not None:
            prev_pos = last_pos
            last_pos = pos

        green_hits, pink_hits = ring_green_state(frame, cx, cy, radius)
        is_green_now = green_hits >= 10 and green_hits > pink_hits

        if is_green_now and not was_green and last_pos is not None and time.time() - last_click >= CLICK_COOLDOWN:
            fx, fy = last_pos
            if prev_pos is not None:
                vx = max(-18, min(18, fx - prev_pos[0]))
                vy = max(-18, min(18, fy - prev_pos[1]))
                fx = int(fx + vx * LEAD_FRAMES)
                fy = int(fy + vy * LEAD_FRAMES)

            is_clicking = True
            try:
                tx = monitor["left"] + x1 + fx + random.randint(-3, 3)
                ty = monitor["top"] + y1 + fy + random.randint(-3, 3)
                pydirectinput.moveTo(tx, ty)
                time.sleep(random.uniform(0.01, 0.02))
                pydirectinput.click()
                last_click = time.time()
            finally:
                is_clicking = False

        was_green = is_green_now
        time.sleep(0.012)


def on_key_press(key):
    global running
    if key == keyboard.Key.f9:
        running = False
        armed.set()
        return False
    try:
        if key.char and key.char.lower() == "e":
            armed.set()
    except AttributeError:
        pass


def on_click(x, y, button, pressed):
    if pressed and button == mouse.Button.left and not is_clicking:
        armed.set()


def main():
    kb = keyboard.Listener(on_press=on_key_press)
    ms = mouse.Listener(on_click=on_click)
    kb.start()
    ms.start()

    with mss.mss() as sct:
        monitor = sct.monitors[1]
        while running:
            armed.wait(timeout=0.2)
            if not running:
                break
            if armed.is_set():
                armed.clear()
                play_minigame(sct, monitor)
                armed.clear()

    ms.stop()


if __name__ == "__main__":
    main()


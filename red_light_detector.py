import os
import cv2
import time
import threading
import socket
import struct
import json
import numpy as np
from datetime import datetime
import pytz
import tkinter as tk
from tkinter import font as tkfont
from PIL import Image, ImageTk, ImageDraw, ImageFilter
from ultralytics import YOLO

# ============================================================
#  CONFIG
# ============================================================
YOLO_MODEL_PATH   = r"carplate-edit/weights/best.pt"
VIDEO_PATH        = r""          # เว้นว่าง = webcam 0
SAVE_DIR          = r"violations"
STOP_LINE_RATIO   = 0.65
TRAFFIC_LIGHT_ROI = (0.80, 0.02, 0.95, 0.18)
SIMULATE_LIGHT    = True
SIMULATE_RED_SEC  = 8
SIMULATE_GREEN_SEC = 6
# ============================================================

# ── Palette ──────────────────────────────────────────────────
BG        = "#0D0D0D"
PANEL     = "#141414"
CARD      = "#1C1C1C"
BORDER    = "#2A2A2A"
RED       = "#FF3B30"
RED_DIM   = "#7A1A15"
GREEN     = "#34C759"
GREEN_DIM = "#1A5C2A"
YELLOW    = "#FFD60A"
AMBER     = "#FF9F0A"
WHITE     = "#F5F5F7"
MUTED     = "#6E6E73"
ACCENT    = "#0A84FF"

FF        = "Helvetica Neue"   # macOS; fallback gracefully


def make_rounded_image(img_pil, radius=12):
    """ตัดมุมภาพ PIL ให้โค้ง"""
    mask = Image.new("L", img_pil.size, 0)
    d = ImageDraw.Draw(mask)
    d.rounded_rectangle([(0, 0), img_pil.size], radius=radius, fill=255)
    out = img_pil.copy()
    out.putalpha(mask)
    bg = Image.new("RGBA", img_pil.size, (28, 28, 28, 255))
    bg.paste(out, mask=out)
    return bg.convert("RGB")


class RedLightDetector:
    def __init__(self, root):
        self.root = root
        self.root.title("Red Light Violation System")
        self.screen_w = self.root.winfo_screenwidth()
        self.screen_h = self.root.winfo_screenheight()
        self.root.geometry(f"{self.screen_w}x{self.screen_h}+0+0")
        self.root.attributes("-fullscreen", True)
        self.root.configure(bg=BG)

        self.PANEL_W  = 400
        self.HEADER_H = 56

        os.makedirs(SAVE_DIR, exist_ok=True)
        self.history_file = os.path.join(SAVE_DIR, "violations_log.json")

        # state
        self.latest_frame   = None
        self.latest_boxes   = []
        self.running        = True
        self.violation_data = []
        self._flash_active  = False

        # traffic light
        self.is_red_light  = True
        self.light_lock    = threading.Lock()
        self._light_remaining = SIMULATE_RED_SEC   # countdown seconds

        # detection
        self.global_cooldown  = 0.0
        self.plate_hit_count  = 0
        self.unsynced_counter = 1

        # time
        self.time_offset    = 0.0
        self.is_time_synced = False
        self.app_start_time = time.monotonic()

        print("กำลังโหลดโมเดล YOLO...")
        self.model = YOLO(YOLO_MODEL_PATH, task="detect")

        self._setup_video()
        self._load_violations()
        self._build_ui()

        threading.Thread(target=self._camera_thread,    daemon=True).start()
        threading.Thread(target=self._ai_thread,        daemon=True).start()
        threading.Thread(target=self._time_sync_thread, daemon=True).start()
        if SIMULATE_LIGHT:
            threading.Thread(target=self._simulate_light_thread, daemon=True).start()
        else:
            threading.Thread(target=self._light_detect_thread, daemon=True).start()

        self.root.after(33,  self._gui_loop)
        self.root.after(100, self._update_light_widget)
        self.root.after(500, self._clock_tick)

    # ──────────────────────────────────────────────
    #  Setup
    # ──────────────────────────────────────────────
    def _setup_video(self):
        src = 0 if VIDEO_PATH == "" else (int(VIDEO_PATH) if VIDEO_PATH.isdigit() else VIDEO_PATH)
        self.cap = cv2.VideoCapture(src)

    def _load_violations(self):
        if not os.path.exists(self.history_file):
            return
        try:
            with open(self.history_file, "r", encoding="utf-8") as f:
                saved = json.load(f)
            for rec in saved:
                img_path = os.path.join(SAVE_DIR, rec["filename"])
                if os.path.exists(img_path):
                    img = cv2.imread(img_path)
                    if img is not None:
                        self.violation_data.append({"time": rec["time"], "image": img})
        except Exception as e:
            print(f"โหลดประวัติไม่ได้: {e}")

    # ──────────────────────────────────────────────
    #  UI Build
    # ──────────────────────────────────────────────
    def _build_ui(self):
        # ── Top bar ──────────────────────────────
        topbar = tk.Frame(self.root, bg=PANEL, height=self.HEADER_H)
        topbar.pack(fill="x", side="top")
        topbar.pack_propagate(False)

        # red dot indicator
        dot_canvas = tk.Canvas(topbar, width=10, height=10, bg=PANEL, highlightthickness=0)
        dot_canvas.pack(side="left", padx=(20, 6), pady=23)
        dot_canvas.create_oval(0, 0, 10, 10, fill=RED, outline="")

        tk.Label(topbar, text="RED LIGHT VIOLATION SYSTEM",
                 font=(FF, 15, "bold"), bg=PANEL, fg=WHITE).pack(side="left")

        # live clock
        self.clock_var = tk.StringVar(value="")
        tk.Label(topbar, textvariable=self.clock_var,
                 font=(FF, 13), bg=PANEL, fg=MUTED).pack(side="right", padx=24)

        # thin separator
        tk.Frame(self.root, bg=BORDER, height=1).pack(fill="x")

        # ── Body ─────────────────────────────────
        body = tk.Frame(self.root, bg=BG)
        body.pack(fill="both", expand=True)

        # ── Right panel ──────────────────────────
        right = tk.Frame(body, bg=PANEL, width=self.PANEL_W)
        right.pack(side="right", fill="y")
        right.pack_propagate(False)

        tk.Frame(right, bg=BORDER, width=1).pack(side="left", fill="y")

        inner = tk.Frame(right, bg=PANEL)
        inner.pack(side="right", fill="both", expand=True)

        self._build_light_widget(inner)
        self._build_divider(inner)
        self._build_latest_card(inner)
        self._build_divider(inner)
        self._build_stats(inner)
        self._build_bottom_bar(inner)

        # ── Left video area ───────────────────────
        left = tk.Frame(body, bg="#000")
        left.pack(side="left", fill="both", expand=True)
        self.video_label = tk.Label(left, bg="#000")
        self.video_label.pack(fill="both", expand=True)

    def _build_divider(self, parent):
        tk.Frame(parent, bg=BORDER, height=1).pack(fill="x", padx=20, pady=4)

    # ── Traffic Light Widget ──────────────────────
    def _build_light_widget(self, parent):
        wrapper = tk.Frame(parent, bg=PANEL)
        wrapper.pack(fill="x", padx=20, pady=(20, 10))

        tk.Label(wrapper, text="SIGNAL STATUS", font=(FF, 10), bg=PANEL, fg=MUTED).pack(anchor="w")

        row = tk.Frame(wrapper, bg=PANEL)
        row.pack(fill="x", pady=(10, 0))

        # traffic light housing
        housing = tk.Frame(row, bg="#1A1A1A", width=52, height=140,
                            highlightthickness=1, highlightbackground="#333")
        housing.pack(side="left", padx=(0, 16))
        housing.pack_propagate(False)

        self.light_cv = tk.Canvas(housing, width=52, height=140,
                                   bg="#1A1A1A", highlightthickness=0)
        self.light_cv.pack()
        self._draw_traffic_light(RED_DIM, GREEN_DIM)   # initial: red ON

        # text info
        info = tk.Frame(row, bg=PANEL)
        info.pack(side="left", fill="both", expand=True)

        self.light_label_var = tk.StringVar(value="ไฟแดง")
        self.light_label = tk.Label(info, textvariable=self.light_label_var,
                                     font=(FF, 28, "bold"), bg=PANEL, fg=RED)
        self.light_label.pack(anchor="w")

        tk.Label(info, text="สถานะปัจจุบัน", font=(FF, 11), bg=PANEL, fg=MUTED).pack(anchor="w")

        self.countdown_var = tk.StringVar(value="")
        self.countdown_label = tk.Label(info, textvariable=self.countdown_var,
                                         font=(FF, 13), bg=PANEL, fg=AMBER)
        self.countdown_label.pack(anchor="w", pady=(8, 0))

    def _draw_traffic_light(self, red_color, green_color, yellow_color="#3A3000"):
        cv = self.light_cv
        cv.delete("all")
        # red
        cv.create_oval(9, 8,  43, 42,  fill=red_color,    outline="")
        # yellow
        cv.create_oval(9, 50, 43, 84,  fill=yellow_color,  outline="")
        # green
        cv.create_oval(9, 92, 43, 126, fill=green_color,   outline="")

    # ── Latest Violation Card ─────────────────────
    def _build_latest_card(self, parent):
        wrapper = tk.Frame(parent, bg=PANEL)
        wrapper.pack(fill="x", padx=20, pady=(10, 10))

        tk.Label(wrapper, text="LATEST VIOLATION", font=(FF, 10), bg=PANEL, fg=MUTED).pack(anchor="w")

        card = tk.Frame(wrapper, bg=CARD, highlightthickness=1, highlightbackground=BORDER)
        card.pack(fill="x", pady=(8, 0))

        # image slot
        blank = Image.new("RGB", (360, 130), (20, 20, 20))
        self._blank_tk = ImageTk.PhotoImage(blank)
        self.plate_img_label = tk.Label(card, image=self._blank_tk, bg=CARD)
        self.plate_img_label.pack(padx=10, pady=(10, 6))

        self.violation_time_var = tk.StringVar(value="—")
        tk.Label(card, textvariable=self.violation_time_var,
                 font=(FF, 11), bg=CARD, fg=MUTED).pack(anchor="w", padx=12, pady=(0, 8))

    # ── Stats ─────────────────────────────────────
    def _build_stats(self, parent):
        wrapper = tk.Frame(parent, bg=PANEL)
        wrapper.pack(fill="x", padx=20, pady=(10, 10))

        tk.Label(wrapper, text="STATISTICS", font=(FF, 10), bg=PANEL, fg=MUTED).pack(anchor="w")

        stat_row = tk.Frame(wrapper, bg=PANEL)
        stat_row.pack(fill="x", pady=(8, 0))

        # Total card
        tot = tk.Frame(stat_row, bg=CARD, highlightthickness=1, highlightbackground=BORDER)
        tot.pack(side="left", expand=True, fill="both", padx=(0, 6), ipady=10)
        self.total_var = tk.StringVar(value=str(len(self.violation_data)))
        tk.Label(tot, textvariable=self.total_var,
                 font=(FF, 30, "bold"), bg=CARD, fg=RED).pack()
        tk.Label(tot, text="รวมทั้งหมด", font=(FF, 10), bg=CARD, fg=MUTED).pack()

        # Today card
        tod = tk.Frame(stat_row, bg=CARD, highlightthickness=1, highlightbackground=BORDER)
        tod.pack(side="left", expand=True, fill="both", padx=(6, 0), ipady=10)
        self.today_var = tk.StringVar(value="0")
        tk.Label(tod, textvariable=self.today_var,
                 font=(FF, 30, "bold"), bg=CARD, fg=AMBER).pack()
        tk.Label(tod, text="วันนี้", font=(FF, 10), bg=CARD, fg=MUTED).pack()

        self._today_count = 0

    # ── Bottom bar ────────────────────────────────
    def _build_bottom_bar(self, parent):
        bottom = tk.Frame(parent, bg=PANEL)
        bottom.pack(side="bottom", fill="x", padx=20, pady=16)

        def _hover_in(e):  btn.config(bg="#CC2222")
        def _hover_out(e): btn.config(bg=RED)

        btn = tk.Button(bottom, text="ดูประวัติทั้งหมด  →",
                        command=self._show_history,
                        font=(FF, 13, "bold"), bg=RED, fg=WHITE,
                        relief="flat", bd=0, pady=12, cursor="hand2",
                        activebackground="#CC2222", activeforeground=WHITE)
        btn.pack(fill="x")
        btn.bind("<Enter>", _hover_in)
        btn.bind("<Leave>", _hover_out)

        tk.Label(bottom, text="กด  ESC  เพื่อออกจากโปรแกรม",
                 font=(FF, 10), bg=PANEL, fg=BORDER).pack(pady=(10, 0))

    # ──────────────────────────────────────────────
    #  Threads
    # ──────────────────────────────────────────────
    def _camera_thread(self):
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                time.sleep(0.05)
                continue
            self.latest_frame = frame
            time.sleep(0.01)

    def _simulate_light_thread(self):
        cycle = SIMULATE_RED_SEC + SIMULATE_GREEN_SEC
        while self.running:
            t = time.time() % cycle
            with self.light_lock:
                self.is_red_light = t < SIMULATE_RED_SEC
                if self.is_red_light:
                    self._light_remaining = SIMULATE_RED_SEC - t
                else:
                    self._light_remaining = cycle - t
            time.sleep(0.1)

    def _light_detect_thread(self):
        while self.running:
            if self.latest_frame is None:
                time.sleep(0.05)
                continue
            frame = self.latest_frame
            h, w = frame.shape[:2]
            x1, y1 = int(TRAFFIC_LIGHT_ROI[0]*w), int(TRAFFIC_LIGHT_ROI[1]*h)
            x2, y2 = int(TRAFFIC_LIGHT_ROI[2]*w), int(TRAFFIC_LIGHT_ROI[3]*h)
            roi = frame[y1:y2, x1:x2]
            if roi.size == 0:
                time.sleep(0.1)
                continue
            hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
            m1 = cv2.inRange(hsv, np.array([0, 120, 120]),   np.array([10, 255, 255]))
            m2 = cv2.inRange(hsv, np.array([160, 120, 120]), np.array([180, 255, 255]))
            red_ratio = cv2.countNonZero(m1 | m2) / max(roi.shape[0]*roi.shape[1], 1)
            with self.light_lock:
                self.is_red_light = red_ratio > 0.08
            time.sleep(0.15)

    def _ai_thread(self):
        while self.running:
            if self.latest_frame is None:
                time.sleep(0.01)
                continue
            frame = self.latest_frame.copy()
            h, w  = frame.shape[:2]
            stop_y = int(h * STOP_LINE_RATIO)
            results = self.model(frame, conf=0.50, imgsz=320, verbose=False)
            now = time.time()
            temp_boxes = []
            plate_in_frame = False

            with self.light_lock:
                red = self.is_red_light

            for r in results:
                for box in r.boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    conf = float(box.conf[0])
                    temp_boxes.append((x1, y1, x2, y2, conf))
                    if red and (y1+y2)//2 > stop_y and now > self.global_cooldown:
                        plate_in_frame = True
                        self.plate_hit_count += 1
                        if self.plate_hit_count >= 3:
                            pad = 6
                            crop = frame[max(0,y1-pad):min(h,y2+pad),
                                         max(0,x1-pad):min(w,x2+pad)]
                            if crop.size > 0:
                                self._log_violation(frame.copy(), crop.copy())
                                self.global_cooldown = now + 3.0
                                self.plate_hit_count = 0
                            break

            if not plate_in_frame:
                self.plate_hit_count = 0
            self.latest_boxes = temp_boxes
            time.sleep(0.01)

    def _time_sync_thread(self):
        while self.running:
            try:
                c = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                c.settimeout(5)
                c.sendto(b"\x1b" + 47*b"\0", ("pool.ntp.org", 123))
                msg, _ = c.recvfrom(1024)
                t = struct.unpack("!12I", msg)[10] - 2208988800
                self.time_offset = t - time.time()
                self.is_time_synced = True
                time.sleep(3600)
            except Exception:
                self.is_time_synced = False
                time.sleep(30)

    # ──────────────────────────────────────────────
    #  Logging
    # ──────────────────────────────────────────────
    def _get_timestamp(self):
        dt = (datetime.fromtimestamp(time.time() + self.time_offset, pytz.timezone("Asia/Bangkok"))
              if self.is_time_synced else datetime.now())
        thai_months = ["มกราคม","กุมภาพันธ์","มีนาคม","เมษายน","พฤษภาคม","มิถุนายน",
                       "กรกฎาคม","สิงหาคม","กันยายน","ตุลาคม","พฤศจิกายน","ธันวาคม"]
        ui_str   = f"{dt.day} {thai_months[dt.month-1]} {dt.year+543}  {dt.strftime('%H:%M:%S')}"
        file_str = dt.strftime("%Y%m%d_%H%M%S")
        return ui_str, file_str

    def _log_violation(self, full_frame, plate_crop):
        ui_ts, file_ts = self._get_timestamp()
        h, w = full_frame.shape[:2]
        cv2.rectangle(full_frame, (0, 0), (w, 52), (0, 0, 0), -1)
        cv2.putText(full_frame, f"VIOLATION  {ui_ts}", (12, 36),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.85, (60, 59, 255), 2)

        self.violation_data.append({"time": ui_ts, "image": plate_crop.copy(),
                                     "full": full_frame.copy()})
        plate_fn = f"plate_{file_ts}_{self.unsynced_counter:04d}.jpg"
        full_fn  = f"full_{file_ts}_{self.unsynced_counter:04d}.jpg"
        cv2.imwrite(os.path.join(SAVE_DIR, plate_fn), plate_crop)
        cv2.imwrite(os.path.join(SAVE_DIR, full_fn),  full_frame)
        self.unsynced_counter += 1
        self._save_json(ui_ts, plate_fn)
        self.root.after(0, self._update_violation_ui, plate_crop, ui_ts)

    def _save_json(self, ts, filename):
        try:
            records = []
            if os.path.exists(self.history_file):
                with open(self.history_file, "r", encoding="utf-8") as f:
                    records = json.load(f)
            records.append({"time": ts, "filename": filename})
            with open(self.history_file, "w", encoding="utf-8") as f:
                json.dump(records[-200:], f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"บันทึก JSON ไม่ได้: {e}")

    # ──────────────────────────────────────────────
    #  GUI updates (main thread)
    # ──────────────────────────────────────────────
    def _clock_tick(self):
        dt = datetime.now()
        self.clock_var.set(dt.strftime("%d/%m/%Y   %H:%M:%S"))
        if self.running:
            self.root.after(500, self._clock_tick)

    def _update_light_widget(self):
        with self.light_lock:
            red = self.is_red_light
            rem = self._light_remaining

        if red:
            self._draw_traffic_light(RED, GREEN_DIM)
            self.light_label_var.set("ไฟแดง")
            self.light_label.config(fg=RED)
        else:
            self._draw_traffic_light(RED_DIM, GREEN)
            self.light_label_var.set("ไฟเขียว")
            self.light_label.config(fg=GREEN)

        if SIMULATE_LIGHT:
            self.countdown_var.set(f"เปลี่ยนใน  {int(rem)} วินาที")
        if self.running:
            self.root.after(100, self._update_light_widget)

    def _update_violation_ui(self, plate_img, ts_str):
        # plate image
        ih, iw = plate_img.shape[:2]
        scale = min(360/iw, 130/ih)
        nw, nh = int(iw*scale), int(ih*scale)
        resized = cv2.resize(plate_img, (nw, nh))
        pil = Image.fromarray(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB))
        canvas = Image.new("RGB", (360, 130), (20, 20, 20))
        canvas.paste(pil, ((360-nw)//2, (130-nh)//2))
        imgtk = ImageTk.PhotoImage(canvas)
        self.plate_img_label.configure(image=imgtk)
        self.plate_img_label.image = imgtk

        self.violation_time_var.set(ts_str)
        self.total_var.set(str(len(self.violation_data)))
        self._today_count += 1
        self.today_var.set(str(self._today_count))

        # flash red border on video area
        self._flash_active = True
        self.root.after(600, lambda: setattr(self, "_flash_active", False))

    def _gui_loop(self):
        if self.running and self.latest_frame is not None:
            frame = self.latest_frame.copy()
            h, w  = frame.shape[:2]
            stop_y = int(h * STOP_LINE_RATIO)

            with self.light_lock:
                red = self.is_red_light

            # bounding boxes
            for (x1, y1, x2, y2, conf) in self.latest_boxes:
                violation = red and (y1+y2)//2 > stop_y
                color = (0, 0, 255) if violation else (0, 220, 100)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                label = f"{'! VIOLATION' if violation else 'PLATE'}  {conf:.0%}"
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
                cv2.rectangle(frame, (x1, y1-th-10), (x1+tw+8, y1), color, -1)
                cv2.putText(frame, label, (x1+4, y1-6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255,255,255), 1)

            # stop line
            lc = (0, 0, 255) if red else (0, 200, 80)
            cv2.line(frame, (0, stop_y), (w, stop_y), lc, 2)
            cv2.putText(frame, "STOP LINE", (8, stop_y - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, lc, 2)

            # ROI box when not simulating
            if not SIMULATE_LIGHT:
                tx1,ty1 = int(TRAFFIC_LIGHT_ROI[0]*w), int(TRAFFIC_LIGHT_ROI[1]*h)
                tx2,ty2 = int(TRAFFIC_LIGHT_ROI[2]*w), int(TRAFFIC_LIGHT_ROI[3]*h)
                cv2.rectangle(frame, (tx1,ty1), (tx2,ty2), (255,200,0), 1)

            # flash overlay on violation
            if self._flash_active:
                overlay = frame.copy()
                cv2.rectangle(overlay, (0,0), (w,h), (0,0,200), -1)
                cv2.addWeighted(overlay, 0.18, frame, 0.82, 0, frame)

            # resize
            vw = self.screen_w - self.PANEL_W
            vh = self.screen_h - self.HEADER_H - 1
            frame = cv2.resize(frame, (vw, vh), interpolation=cv2.INTER_LINEAR)

            pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            imgtk = ImageTk.PhotoImage(pil)
            self.video_label.configure(image=imgtk)
            self.video_label.image = imgtk

        if self.running:
            self.root.after(33, self._gui_loop)

    # ──────────────────────────────────────────────
    #  History window
    # ──────────────────────────────────────────────
    def _show_history(self):
        win = tk.Toplevel(self.root)
        win.title("ประวัติการฝ่าไฟแดง")
        win.configure(bg=BG)
        win.geometry(f"{self.screen_w}x{self.screen_h}+0+0")
        win.attributes("-fullscreen", True)

        # header
        hdr = tk.Frame(win, bg=PANEL, height=56)
        hdr.pack(fill="x")
        hdr.pack_propagate(False)
        tk.Button(hdr, text="←  กลับ", command=win.destroy,
                  font=(FF, 13, "bold"), bg=PANEL, fg=WHITE,
                  relief="flat", bd=0, cursor="hand2",
                  activebackground=CARD, activeforeground=WHITE).pack(side="left", padx=20, pady=12)
        tk.Label(hdr, text="VIOLATION HISTORY", font=(FF, 15, "bold"),
                 bg=PANEL, fg=WHITE).place(relx=0.5, rely=0.5, anchor="center")
        self.hist_count_var = tk.StringVar(value=f"{len(self.violation_data)} รายการ")
        tk.Label(hdr, textvariable=self.hist_count_var,
                 font=(FF, 12), bg=PANEL, fg=MUTED).pack(side="right", padx=20)

        tk.Frame(win, bg=BORDER, height=1).pack(fill="x")

        # body: list left + detail right
        body = tk.Frame(win, bg=BG)
        body.pack(fill="both", expand=True)

        # ── list panel ──
        list_panel = tk.Frame(body, bg=PANEL, width=320)
        list_panel.pack(side="left", fill="y")
        list_panel.pack_propagate(False)
        tk.Frame(body, bg=BORDER, width=1).pack(side="left", fill="y")

        tk.Label(list_panel, text="รายการทั้งหมด", font=(FF, 11), bg=PANEL, fg=MUTED
                 ).pack(anchor="w", padx=16, pady=(14, 6))

        scroll_frame = tk.Frame(list_panel, bg=PANEL)
        scroll_frame.pack(fill="both", expand=True)
        sb = tk.Scrollbar(scroll_frame, bg=PANEL, troughcolor=PANEL, width=6)
        sb.pack(side="right", fill="y")
        lb = tk.Listbox(scroll_frame, font=(FF, 12), yscrollcommand=sb.set,
                         selectbackground=RED, selectforeground=WHITE,
                         bg=PANEL, fg=WHITE, relief="flat", bd=0,
                         activestyle="none", highlightthickness=0)
        lb.pack(side="left", fill="both", expand=True, padx=4)
        sb.config(command=lb.yview)

        for i, rec in enumerate(reversed(self.violation_data)):
            lb.insert("end", f"  {len(self.violation_data)-i:03d}.  {rec['time']}")

        # ── detail panel ──
        detail = tk.Frame(body, bg=BG)
        detail.pack(side="right", fill="both", expand=True)

        placeholder = tk.Label(detail, text="เลือกรายการจากด้านซ้าย\nเพื่อดูภาพ",
                                font=(FF, 18), bg=BG, fg=BORDER)
        placeholder.pack(expand=True)

        img_label = tk.Label(detail, bg=BG)

        def on_select(event):
            sel = event.widget.curselection()
            if not sel:
                return
            idx = len(self.violation_data) - 1 - sel[0]
            rec = self.violation_data[idx]
            src = rec.get("full", rec["image"])

            detail.update_idletasks()
            pw, ph = detail.winfo_width(), detail.winfo_height()
            if pw < 50: pw, ph = 900, 600

            ih, iw = src.shape[:2]
            scale = min((pw-40)/iw, (ph-80)/ih)
            nw2, nh2 = int(iw*scale), int(ih*scale)
            resized = cv2.resize(src, (nw2, nh2))
            pil_img = Image.fromarray(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB))
            imgtk = ImageTk.PhotoImage(pil_img)

            placeholder.pack_forget()
            img_label.configure(image=imgtk, text="")
            img_label.image = imgtk
            img_label.pack(expand=True)

            # timestamp under image
            for w in detail.winfo_children():
                if isinstance(w, tk.Label) and w is not img_label:
                    w.destroy()
            tk.Label(detail, text=rec["time"], font=(FF, 12), bg=BG, fg=MUTED).pack(pady=(0, 16))

        lb.bind("<<ListboxSelect>>", on_select)

    # ──────────────────────────────────────────────
    def on_exit(self):
        self.running = False
        if self.cap.isOpened():
            self.cap.release()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = RedLightDetector(root)
    root.bind("<Escape>", lambda e: app.on_exit())
    root.mainloop()

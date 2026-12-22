import math
import multiprocessing as mp_proc
import os
import sys
import threading
import time
import traceback
import urllib.request
from pathlib import Path
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
             "face_landmarker/float16/latest/face_landmarker.task")
MODEL_PATH = Path(__file__).resolve().with_name("face_landmarker.task")
TRACK_FPS = 30
RENDER_FPS = 60
SCAN_EVERY_IDLE = 0.10
SCAN_EVERY_BUSY = 1.00
MAX_FACES = 4
POSITION_FILTER = (1.2, 0.1)
GAZE_FILTER = (0.8, 1.5)
GLIDE = 0.018
BLINK_HOLD = 0.18
LASER_COLOR = (255, 190, 0)
SHOW_HUD = True
PROFILE_LIMIT = 0.75
HOLD_TIME = 0.70
MAX_BEAM = 1100
YAW_GAIN = 35.0
PITCH_GAIN = 25.0
LOOK_GAIN = 45.0
VERTICAL_BIAS = 0.0
EYES = ((33, 133, 159, 145, 468), (362, 263, 386, 374, 473))

class OneEuro:
    def __init__(self, value, settings):
        self.min_cutoff, self.beta = settings
        self.value = value.copy()
        self.speed = value * 0
    def __call__(self, target, dt):
        import numpy as np
        dt = max(dt, 1e-3)
        def alpha(cutoff):
            return 1 / (1 + 1 / (2 * math.pi * cutoff * dt))
        self.speed += alpha(1.0) * ((target - self.value) / dt - self.speed)
        cutoff = self.min_cutoff + self.beta * np.linalg.norm(self.speed)
        self.value += alpha(cutoff) * (target - self.value)
        return self.value

def clamp(value, low, high):
    return max(low, min(high, value))

def estimate_eye(points, ids, rotation, look=None):
    import numpy as np
    left, right, top, bottom, iris = (points[i] for i in ids)
    axis = right - left
    width = float(np.linalg.norm(axis))
    if width < 4:
        return None
    openness = float(np.linalg.norm(bottom - top)) / width
    x_axis = axis / width
    y_axis = np.array((-x_axis[1], x_axis[0]))
    offset = iris - (left + right) / 2
    horizontal = float(offset @ x_axis) / width
    vertical = float(offset @ y_axis) / width + VERTICAL_BIAS
    trust = clamp(float(rotation[2, 2]), 0, 1)
    yaw = clamp(horizontal * trust / 0.20, -1, 1) * YAW_GAIN
    pitch = clamp(-vertical * trust / 0.10, -1, 1) * PITCH_GAIN
    blink = 0.0
    if look is not None:
        iris_weight = 0.5 * clamp((openness - 0.12) / 0.15, 0, 1)
        side, up, blink = look
        yaw = iris_weight * yaw + (1 - iris_weight) * clamp(side * LOOK_GAIN, -45, 45)
        pitch = iris_weight * pitch + (1 - iris_weight) * clamp(up * LOOK_GAIN, -45, 45)
    yaw, pitch = math.radians(yaw), math.radians(pitch)
    local = np.array((math.sin(yaw) * math.cos(pitch),
                      math.sin(pitch),
                      math.cos(yaw) * math.cos(pitch)))
    gaze = rotation @ local
    ring = points[ids[4]:ids[4] + 5].mean(axis=0)
    lids = (top + bottom) / 2
    centre = lids + (ring - lids) * clamp((openness - 0.10) / 0.10, 0, 1)
    return (float(centre[0]), float(centre[1]),
            float(gaze[0]), float(-gaze[1]), width,
            openness < 0.12 or blink > 0.5)

def eye_looks(scores):
    if not scores:
        return None, None
    result = []
    for name, outward in (("Right", -1), ("Left", 1)):
        side = scores["eyeLookOut" + name] - scores["eyeLookIn" + name]
        up = scores["eyeLookUp" + name] - scores["eyeLookDown" + name]
        result.append((outward * side, up, scores["eyeBlink" + name]))
    return tuple(result)

def visible_eyes(points, rotation, scores=None):
    eyes = [estimate_eye(points, ids, rotation, look)
            for ids, look in zip(EYES, eye_looks(scores))]
    turn = float(rotation[0, 2])
    if turn > PROFILE_LIMIT:
        eyes[1] = None
    elif turn < -PROFILE_LIMIT:
        eyes[0] = None
    return eyes

def ray_hit(x, y, ux, uy, box):
    near, far = 0.0, float("inf")
    for origin, step, low, size in ((x, ux, box[0], box[2]), (y, uy, box[1], box[3])):
        if abs(step) < 1e-9:
            if not low <= origin <= low + size:
                return None
            continue
        a, b = (low - origin) / step, (low + size - origin) / step
        near, far = max(near, min(a, b)), min(far, max(a, b))
    return near if near <= far else None

def build_tiles(width, height):
    tiles = [(0, 0, width, height)]
    for fraction in (0.60, 0.36):
        side = min(int(height * fraction), width)
        step = int(side * 0.7)
        xs = list(range(0, width - side, step)) + [width - side]
        ys = list(range(0, height - side, step)) + [height - side]
        tiles += [(x, y, side, side) for y in ys for x in xs]
    return tiles

class Detector:
    def __init__(self, monitor):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
        self.mp = mp
        self.monitor = monitor
        options = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_buffer=MODEL_PATH.read_bytes()),
            running_mode=vision.RunningMode.IMAGE,
            num_faces=MAX_FACES,
            min_face_detection_confidence=0.25,
            min_face_presence_confidence=0.25,
            output_facial_transformation_matrixes=True,
            output_face_blendshapes=True,
        )
        self.landmarker = vision.FaceLandmarker.create_from_options(options)
        self.tiles = build_tiles(monitor["width"], monitor["height"])
        self.tile_index = 0
        self.next_scan = 0.0
        self.faces = []
        self.next_id = 0
        self.want_crops = False
    def set_area(self, area, offset):
        self.monitor, self.offset = area, offset
        self.tiles = build_tiles(area["width"], area["height"])
        self.tile_index, self.next_scan, self.faces = 0, 0.0, []
    def grab(self, sct, box):
        import numpy as np
        x, y, w, h = box
        shot = sct.grab({"left": self.monitor["left"] + x,
                         "top": self.monitor["top"] + y,
                         "width": w, "height": h})
        return np.asarray(shot)[:, :, :3]
    def infer(self, image, box, max_side):
        import cv2
        import numpy as np
        x, y, w, h = box
        scale = min(1.0, max_side / max(image.shape[:2]))
        if scale < 1.0:
            image = cv2.resize(image, None, fx=scale, fy=scale,
                               interpolation=cv2.INTER_AREA)
        rgb = np.ascontiguousarray(image[:, :, ::-1])
        result = self.landmarker.detect(
            self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb))
        faces = []
        for landmarks, matrix, shapes in zip(result.face_landmarks,
                                             result.facial_transformation_matrixes,
                                             result.face_blendshapes):
            scores = {c.category_name: c.score for c in shapes}
            points = np.array([(x + p.x * w, y + p.y * h) for p in landmarks])
            rotation = np.array(matrix)[:3, :3]
            rotation = rotation / np.linalg.norm(rotation, axis=0)
            low, high = points.min(axis=0), points.max(axis=0)
            faces.append({
                "box": (low[0], low[1], high[0] - low[0], high[1] - low[1]),
                "points": points,
                "eyes": visible_eyes(points, rotation, scores),
            })
        return faces
    def region_around(self, box, zoom=2.0):
        x, y, w, h = box
        screen_w, screen_h = self.monitor["width"], self.monitor["height"]
        side = int(min(max(w, h) * zoom, screen_w, screen_h))
        left = int(clamp(x + w / 2 - side / 2, 0, screen_w - side))
        top = int(clamp(y + h / 2 - side / 2, 0, screen_h - side))
        return left, top, side, side
    @staticmethod
    def same_face(a, b):
        ax, ay, aw, ah = a
        bx, by, bw, bh = b
        distance = math.hypot(ax + aw / 2 - bx - bw / 2, ay + ah / 2 - by - bh / 2)
        return distance < 0.5 * max(aw, bw)
    def smooth(self, face, now):
        import numpy as np
        eyes = face["eyes"]
        seen = [e for e in eyes if e is not None]
        if not seen:
            return
        gaze = np.mean([e[2:4] for e in seen], axis=0)
        dt = now - face.get("filtered", now)
        face["filtered"] = now
        if "gaze" not in face or dt > 0.5:
            face["gaze"] = OneEuro(gaze, GAZE_FILTER)
            face["origin"] = [None, None]
        if all(len(e) > 5 and e[5] for e in seen):
            face.setdefault("lids_since", now)
        else:
            face.pop("lids_since", None)
        if now - face.get("lids_since", -math.inf) < BLINK_HOLD * 1.5:
            gaze = face["gaze"].value
        direction = face["gaze"](gaze.copy(), dt).copy()
        for i, eye in enumerate(eyes):
            if eye is None:
                continue
            position = np.array((eye[0], eye[1], eye[4]), dtype=float)
            state = face["origin"][i]
            if state is None or now - state["time"] > BLINK_HOLD:
                state = face["origin"][i] = {
                    "filter": OneEuro(position, POSITION_FILTER), "time": now}
            x, y, width = state["filter"](position, now - state["time"])
            state["time"] = now
            state["out"] = (x, y, direction[0], direction[1], width)
    def track(self, sct, face, now):
        import cv2
        region = self.region_around(face["box"])
        image = self.grab(sct, region)
        thumb = image.copy()
        if (face.get("thumb") is not None and now - face["inferred"] < 1.0
                and thumb.shape == face["thumb"].shape
                and cv2.absdiff(thumb, face["thumb"]).max() < 3):
            face["seen"] = now
            return
        face["thumb"], face["inferred"] = thumb, now
        found = [f for f in self.infer(image, region, 512)
                 if self.same_face(f["box"], face["box"])]
        if not found:
            region = self.region_around(face["box"], 1.4)
            found = [f for f in self.infer(self.grab(sct, region), region, 512)
                     if self.same_face(f["box"], face["box"])]
        if found:
            face.update(found[0], seen=now)
            self.smooth(face, now)
        else:
            face["thumb"] = None
    def scan(self, sct, now):
        box = self.tiles[self.tile_index]
        self.tile_index = (self.tile_index + 1) % len(self.tiles)
        for found in self.infer(self.grab(sct, box), box, 640):
            if len(self.faces) >= MAX_FACES:
                break
            if not any(self.same_face(found["box"], f["box"]) for f in self.faces):
                self.next_id += 1
                found.update(id=self.next_id, seen=now, thumb=None, inferred=0.0)
                self.smooth(found, now)
                self.faces.append(found)
    def step(self, sct):
        now = time.monotonic()
        for face in self.faces:
            self.track(sct, face, now)
        self.faces = [f for f in self.faces if now - f["seen"] < HOLD_TIME]
        if now >= self.next_scan:
            self.scan(sct, now)
            self.next_scan = now + (SCAN_EVERY_BUSY if self.faces
                                    else SCAN_EVERY_IDLE)
        result = []
        for f in self.faces:
            outs = [o["out"] if o and f["filtered"] - o["time"] < BLINK_HOLD
                    else None for o in f.get("origin", (None, None))]
            crop = None
            if self.want_crops and len(result) < 2:
                x, y, w, h = f["box"]
                sw, sh = self.monitor["width"], self.monitor["height"]
                cw = int(clamp(w * 1.3, 16, sw))
                ch = int(clamp(cw * 0.5, 8, sh))
                left = int(clamp(x + w / 2 - cw / 2, 0, sw - cw))
                top = int(clamp(y + h * 0.4 - ch / 2, 0, sh - ch))
                crop = self.grab(sct, (left, top, cw, ch)).copy()
            ox, oy = getattr(self, "offset", (0, 0))
            outs = [o and (o[0] + ox, o[1] + oy, *o[2:]) for o in outs]
            x, y, w, h = f["box"]
            result.append((f["id"], outs, (x + ox, y + oy, w, h), crop))
        return result

def lower_priority():
    try:
        if os.name == "nt":
            import ctypes
            from ctypes import wintypes
            kernel32 = ctypes.windll.kernel32
            kernel32.GetCurrentProcess.restype = wintypes.HANDLE
            kernel32.SetPriorityClass.argtypes = (wintypes.HANDLE, wintypes.DWORD)
            kernel32.SetPriorityClass(kernel32.GetCurrentProcess(), 0x4000)
        else:
            os.nice(10)
    except OSError:
        pass

def hide_from_capture(widget):
    if os.name != "nt":
        return False
    import ctypes
    from ctypes import wintypes
    function = ctypes.windll.user32.SetWindowDisplayAffinity
    function.argtypes = (wintypes.HWND, wintypes.DWORD)
    return bool(function(int(widget.winId()), 0x11))

def monitor_process(stop_event, select_event, selecting, cancel_event):
    import signal
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        run_overlay(stop_event, select_event, selecting, cancel_event)
    except Exception:
        traceback.print_exc()
        sys.exit(1)

def run_overlay(stop_event, select_event, selecting, cancel_event):
    import cv2
    import mss
    import numpy as np
    from PySide6 import QtCore, QtGui, QtWidgets
    lower_priority()
    cv2.setNumThreads(1)
    app = QtWidgets.QApplication([])
    screen = app.primaryScreen()
    with mss.mss() as sct:
        monitor = next((m for m in sct.monitors[1:]
                        if m["left"] == 0 and m["top"] == 0), sct.monitors[1])
    lock = threading.Lock()
    shared = {"faces": [], "error": None, "crops": False, "area": None, "version": 0}
    def detect_loop():
        try:
            detector = Detector(monitor)
            with mss.mss() as sct:
                version = 0
                while not stop_event.is_set():
                    if selecting.is_set():
                        stop_event.wait(0.05)
                        continue
                    with lock:
                        area, latest = shared["area"], shared["version"]
                    if latest != version:
                        version = latest
                        if area:
                            detector.set_area(area, (area["left"] - monitor["left"],
                                                     area["top"] - monitor["top"]))
                        else:
                            detector.set_area(monitor, (0, 0))
                    started = time.monotonic()
                    detector.want_crops = shared["crops"]
                    faces = detector.step(sct)
                    with lock:
                        if shared["version"] == version and not selecting.is_set():
                            shared["faces"] = faces
                    spent = time.monotonic() - started
                    stop_event.wait(max(1 / TRACK_FPS - spent, spent * 0.25, 0.005))
        except Exception:
            shared["error"] = traceback.format_exc()
    def color(rgb, alpha):
        return QtGui.QColor(*rgb, int(clamp(alpha, 0, 255)))
    white = (255, 255, 255)
    hot = tuple(int(c + (255 - c) * 0.55) for c in LASER_COLOR)
    class Selector(QtWidgets.QWidget):
        def __init__(self, done):
            super().__init__()
            flags = QtCore.Qt.WindowType
            self.setWindowFlags(flags.FramelessWindowHint | flags.Tool
                                | flags.WindowStaysOnTopHint)
            self.setAttribute(QtCore.Qt.WidgetAttribute.WA_TranslucentBackground)
            self.setCursor(QtCore.Qt.CursorShape.CrossCursor)
            self.setGeometry(screen.geometry())
            self.done, self.first, self.last = done, None, None
        def position(self, event):
            point = event.globalPosition()
            corner = screen.geometry().topLeft()
            return (clamp(point.x() - corner.x(), 0, self.width()),
                    clamp(point.y() - corner.y(), 0, self.height()))
        def selection(self):
            (ax, ay), (bx, by) = self.first, self.last
            return min(ax, bx), min(ay, by), abs(ax - bx), abs(ay - by)
        def mousePressEvent(self, event):
            if event.button() != QtCore.Qt.MouseButton.LeftButton:
                self.done(False, None)
                return
            self.first = self.last = self.position(event)
            self.update()
        def mouseMoveEvent(self, event):
            if self.first:
                self.last = self.position(event)
                self.update()
        def mouseReleaseEvent(self, event):
            if not self.first:
                return
            self.last = self.position(event)
            x, y, w, h = self.selection()
            if w < 80 or h < 80:
                self.done(True, None)
                return
            kx = monitor["width"] / self.width()
            ky = monitor["height"] / self.height()
            self.done(True, {"left": monitor["left"] + int(x * kx),
                             "top": monitor["top"] + int(y * ky),
                             "width": int(w * kx), "height": int(h * ky)})
        def paintEvent(self, _event):
            painter = QtGui.QPainter(self)
            painter.fillRect(self.rect(), QtGui.QColor(0, 0, 0, 90))
            painter.setPen(QtGui.QColor(255, 255, 255))
            painter.drawText(QtCore.QPointF(40, 40),
                             "Drag to select an area. Click: full screen. "
                             "ESC or right click: cancel.")
            if self.first:
                painter.setPen(QtGui.QPen(QtGui.QColor(*LASER_COLOR), 2))
                painter.setBrush(QtGui.QColor(255, 255, 255, 30))
                painter.drawRect(QtCore.QRectF(*self.selection()))
    class Overlay(QtWidgets.QWidget):
        def __init__(self):
            super().__init__()
            flags = QtCore.Qt.WindowType
            self.setWindowFlags(flags.FramelessWindowHint | flags.Tool
                                | flags.WindowStaysOnTopHint
                                | flags.WindowTransparentForInput
                                | flags.WindowDoesNotAcceptFocus)
            attributes = QtCore.Qt.WidgetAttribute
            self.setAttribute(attributes.WA_TranslucentBackground)
            self.setAttribute(attributes.WA_TransparentForMouseEvents)
            self.setAttribute(attributes.WA_ShowWithoutActivating)
            self.setAttribute(attributes.WA_MacAlwaysShowToolWindow)
            self.setGeometry(screen.geometry())
            self.beams = {}
            self.gap = True
            self.last_time = time.monotonic()
            self.dirty = QtCore.QRect()
            self.hud = False
            self.selector = None
            self.border = None
            self.faces = {}
            self.started = time.monotonic()
        def tick(self):
            if stop_event.is_set() or shared["error"]:
                app.quit()
                return
            now = time.monotonic()
            dt, self.last_time = now - self.last_time, now
            if select_event.is_set():
                select_event.clear()
                if self.selector is None:
                    self.open_selector()
            if self.selector is not None:
                if cancel_event.is_set():
                    self.close_selector(False, None)
                return
            sx = self.width() / monitor["width"]
            sy = self.height() / monitor["height"]
            with lock:
                faces = list(shared["faces"])
            for beam in self.beams.values():
                beam[2] = False
            glide = 1 - math.exp(-dt / GLIDE)
            boxes = {}
            for face_id, eyes, box, crop in faces:
                target_box = np.array(box) * (sx, sy, sx, sy)
                info = self.faces.setdefault(
                    face_id, {"box": target_box, "locks": 0, "on": None})
                info["box"] = info["box"] + glide * (target_box - info["box"])
                info["crop"] = crop
                boxes[face_id] = info["box"]
                for index, eye in enumerate(eyes):
                    if eye is None:
                        continue
                    x, y, dx, dy, width = eye
                    target = np.array((x * sx, y * sy, dx, dy, width * sx))
                    beam = self.beams.get((face_id, index))
                    if beam is None:
                        self.beams[face_id, index] = [target, 0.0, True]
                    else:
                        beam[0] += glide * (target - beam[0])
                        beam[2] = True
            fade = 1 - math.exp(-dt / 0.06)
            self.faces = {k: v for k, v in self.faces.items() if k in boxes}
            self.find_locks(boxes, now)
            area = QtCore.QRect()
            if self.hud:
                area = QtCore.QRect(0, 0, 430, 100).united(
                    QtCore.QRect(0, self.height() - 290, 660, 290))
            for box in (boxes.values() if self.hud else ()):
                area = area.united(QtCore.QRectF(*box).toAlignedRect()
                                   .adjusted(-30, -30, 30, 30))
            for key, beam in list(self.beams.items()):
                beam[1] += (beam[2] - beam[1]) * fade
                if not beam[2] and beam[1] < 0.02:
                    del self.beams[key]
                    continue
                start, end = self.ends(beam[0])
                pad = int(beam[0][4] * 2) + 30
                area = area.united(QtCore.QRectF(start, end).normalized()
                                   .toAlignedRect().adjusted(-pad, -pad, pad, pad))
            if not area.isNull() or not self.dirty.isNull():
                self.update(area.united(self.dirty))
            self.dirty = area
        def open_selector(self):
            cancel_event.clear()
            selecting.set()
            self.hide()
            self.selector = Selector(self.close_selector)
            self.selector.show()
            self.selector.raise_()
            self.selector.activateWindow()
        def close_selector(self, changed, area):
            self.selector.close()
            self.selector = None
            if changed:
                with lock:
                    shared["area"], shared["faces"] = area, []
                    shared["version"] += 1
                self.beams.clear()
                self.faces.clear()
                self.border = None
                if area:
                    kx = self.width() / monitor["width"]
                    ky = self.height() / monitor["height"]
                    self.border = ((area["left"] - monitor["left"]) * kx - 3,
                                   (area["top"] - monitor["top"]) * ky - 3,
                                   area["width"] * kx + 6, area["height"] * ky + 6)
            selecting.clear()
            cancel_event.clear()
            self.show()
            self.update()
        def find_locks(self, boxes, now):
            for face_id, info in self.faces.items():
                hits = []
                for (owner, _index), beam in self.beams.items():
                    if owner != face_id or not beam[2]:
                        continue
                    start, end = self.ends(beam[0])
                    vx, vy = end.x() - start.x(), end.y() - start.y()
                    length = math.hypot(vx, vy)
                    if length < 40:
                        continue
                    for other, box in boxes.items():
                        if other == face_id:
                            continue
                        d = ray_hit(start.x(), start.y(), vx / length, vy / length, box)
                        if d is not None and d < MAX_BEAM:
                            hits.append((d, other))
                target = min(hits)[1] if hits else None
                if target != info.get("candidate"):
                    info["candidate"], info["since"] = target, now
                elif target != info["on"] and now - info["since"] > 0.25:
                    info["on"] = target
                    info["locks"] += target is not None
        def brackets(self, painter, rect, arm, pen):
            painter.setPen(pen)
            painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
            for x, dx in ((rect.left(), arm), (rect.right(), -arm)):
                for y, dy in ((rect.top(), arm), (rect.bottom(), -arm)):
                    painter.drawLine(QtCore.QPointF(x, y), QtCore.QPointF(x + dx, y))
                    painter.drawLine(QtCore.QPointF(x, y), QtCore.QPointF(x, y + dy))
        def text(self, painter, x, y, value, size, rgb):
            font = QtGui.QFont("Consolas")
            font.setPixelSize(size)
            font.setBold(True)
            painter.setFont(font)
            painter.setPen(color(rgb, 255))
            painter.drawText(QtCore.QPointF(x, y), value)
        def draw_hud(self, painter, now):
            gold, cyan = (255, 200, 0), (80, 210, 220)
            elapsed = now - self.started
            painter.fillRect(QtCore.QRectF(16, 16, 390, 66), color((5, 14, 20), 210))
            self.text(painter, 30, 38, "GAZE TRACKER", 14, cyan)
            self.text(painter, 30, 68, "SCANNING" + "." * (int(elapsed * 2) % 4), 24, cyan)
            self.text(painter, 260, 68, f"{int(elapsed // 60):02d}:{elapsed % 60:05.2f}",
                      22, white)
            for info in self.faces.values():
                rect = QtCore.QRectF(*info["box"])
                self.brackets(painter, rect, rect.width() * 0.18,
                              QtGui.QPen(color(gold, 220), 2.5))
            top = self.height() - 270
            for slot, (face_id, info) in enumerate(sorted(self.faces.items())[:2]):
                left = 16 + slot * 316
                painter.fillRect(QtCore.QRectF(left, top, 304, 214), color((5, 14, 20), 225))
                self.text(painter, left + 12, top + 26, f"FACE {face_id}", 18, white)
                self.text(painter, left + 196, top + 26, f"LOCKS {info['locks']:02d}", 16, gold)
                view = QtCore.QRectF(left + 12, top + 40, 280, 140)
                crop = info.get("crop")
                if crop is not None:
                    h, w = crop.shape[:2]
                    data = crop.tobytes()
                    image = QtGui.QImage(data, w, h, w * 3,
                                         QtGui.QImage.Format.Format_BGR888)
                    painter.drawImage(view, image)
                self.brackets(painter, view, 16, QtGui.QPen(color(gold, 255), 3))
                status = "LOCKED" if info["on"] is not None else "TRACKING"
                self.text(painter, left + 12, top + 203, status, 16, gold)
        def ends(self, value):
            x, y, dx, dy, width = (float(v) for v in value)
            magnitude = math.hypot(dx, dy)
            ux, uy = (dx / magnitude, dy / magnitude) if magnitude > 1e-6 else (0, 0)
            length = MAX_BEAM * math.tanh(2.2 * magnitude ** 2 / (magnitude + 0.12))
            offset = min(width * 0.8, length) if self.gap else 0
            return (QtCore.QPointF(x + ux * offset, y + uy * offset),
                    QtCore.QPointF(x + ux * (offset + length),
                                   y + uy * (offset + length)))
        def draw_beam(self, painter, value, power, now, stop):
            start, end = self.ends(value)
            width = float(value[4])
            core = max(1.6, width * 0.07) * (1 + 0.025 * math.sin(now * 40))
            vx, vy = end.x() - start.x(), end.y() - start.y()
            length = math.hypot(vx, vy)
            if stop is not None and length > stop:
                end = start + (end - start) * (stop / length)
                vx, vy, length = vx * stop / length, vy * stop / length, stop
            painter.setPen(QtCore.Qt.PenStyle.NoPen)
            if length > 1:
                nx, ny = -vy / length, vx / length
                def wedge(near, far, rgb, alpha):
                    gradient = QtGui.QLinearGradient(start, end)
                    gradient.setColorAt(0.0, color(rgb, alpha * power))
                    gradient.setColorAt(0.55, color(rgb, alpha * power * 0.8))
                    gradient.setColorAt(1.0, color(rgb, 0))
                    painter.setBrush(QtGui.QBrush(gradient))
                    a = QtCore.QPointF(nx * near, ny * near)
                    b = QtCore.QPointF(nx * far, ny * far)
                    painter.drawPolygon(QtGui.QPolygonF(
                        [start + a, end + b, end - b, start - a]))
                for step in range(9, 0, -1):
                    spread = 1 + step * step * 0.09
                    wedge(core * spread * 0.8, core * spread * 1.7,
                          LASER_COLOR, 16 + (9 - step) * 4)
                wedge(core * 0.95, core * 1.8, LASER_COLOR, 235)
                wedge(core * 0.6, core * 1.1, hot, 245)
                wedge(core * 0.3, core * 0.5, white, 255)
            if self.gap:
                return
            radius = max(7.0, width * 0.42)
            glow = QtGui.QRadialGradient(start, radius)
            glow.setColorAt(0.0, color(white, 250 * power))
            glow.setColorAt(0.22, color(hot, 230 * power))
            glow.setColorAt(0.5, color(LASER_COLOR, 140 * power))
            glow.setColorAt(1.0, color(LASER_COLOR, 0))
            painter.setBrush(QtGui.QBrush(glow))
            painter.drawEllipse(start, radius, radius)
            painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
            painter.setPen(QtGui.QPen(color(LASER_COLOR, 240 * power), 2.5))
            painter.drawEllipse(start, radius * 1.15, radius * 1.15)
        def stop_at(self, key, value):
            info = self.faces.get(key[0])
            if not info or info["on"] not in self.faces:
                return None
            start, end = self.ends(value)
            vx, vy = end.x() - start.x(), end.y() - start.y()
            length = math.hypot(vx, vy)
            if length < 1:
                return None
            box = self.faces[info["on"]]["box"]
            d = ray_hit(start.x(), start.y(), vx / length, vy / length, box)
            return None if d is None else d + box[2] * 0.3
        def paintEvent(self, _event):
            painter = QtGui.QPainter(self)
            painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
            now = time.monotonic()
            if self.border:
                painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
                painter.setPen(QtGui.QPen(color(LASER_COLOR, 170), 2))
                painter.drawRect(QtCore.QRectF(*self.border))
            for key, (value, power, _on) in self.beams.items():
                self.draw_beam(painter, value, power, now, self.stop_at(key, value))
            if self.hud:
                self.draw_hud(painter, now)
    overlay = Overlay()
    overlay.show()
    overlay.gap = not hide_from_capture(overlay)
    overlay.hud = SHOW_HUD and not overlay.gap
    shared["crops"] = overlay.hud
    worker = threading.Thread(target=detect_loop, daemon=True)
    worker.start()
    timer = QtCore.QTimer()
    timer.setTimerType(QtCore.Qt.TimerType.PreciseTimer)
    timer.timeout.connect(overlay.tick)
    timer.start(int(1000 / RENDER_FPS))
    app.exec()
    stop_event.set()
    worker.join(timeout=2)
    if shared["error"]:
        raise RuntimeError("Detection failed:\n" + shared["error"])

def ensure_model():
    if MODEL_PATH.exists():
        return True
    print("Downloading the face landmark model (first run only)...")
    partial = MODEL_PATH.with_suffix(".part")
    try:
        urllib.request.urlretrieve(MODEL_URL, partial)
        partial.replace(MODEL_PATH)
        return True
    except OSError as error:
        print(f"Download failed: {error}")
        print(f"Download it manually from:\n  {MODEL_URL}\nand save it as:\n  {MODEL_PATH}")
        return False

def flush_input():
    try:
        if os.name == "nt":
            import msvcrt
            while msvcrt.kbhit():
                msvcrt.getwch()
        else:
            import termios
            termios.tcflush(sys.stdin, termios.TCIFLUSH)
    except Exception:
        pass

def start_monitoring():
    if not ensure_model():
        return
    try:
        from pynput import keyboard
    except ImportError as error:
        print(f"Keyboard support is unavailable: {error}")
        return
    stop_event, select_event, selecting, cancel_event = (
        mp_proc.Event() for _ in range(4))
    def on_press(key):
        if key == keyboard.Key.f1:
            select_event.set()
        elif key == keyboard.Key.esc:
            if selecting.is_set():
                cancel_event.set()
            else:
                stop_event.set()
    listener = keyboard.Listener(on_press=on_press)
    listener.start()
    process = mp_proc.Process(target=monitor_process, args=(stop_event, select_event, selecting, cancel_event), daemon=True)
    process.start()
    print("\nMonitoring the primary screen. F1: select area. ESC: stop.")
    try:
        while process.is_alive() and not stop_event.is_set():
            time.sleep(0.1)
    except KeyboardInterrupt:
        pass
    finally:
        stop_event.set()
        process.join(timeout=5)
        if process.is_alive():
            process.terminate()
            process.join()
        listener.stop()
        flush_input()
    if process.exitcode not in (0, None):
        print("Monitoring stopped because of an error (see above).")
    else:
        print("Monitoring stopped.")

def main():
    while True:
        print("\n=== Laser Eyes ===\n1. Start\n2. Exit")
        try:
            choice = input("Select an option: ").strip().lstrip("\x1b")
        except (EOFError, KeyboardInterrupt):
            choice = "2"
        if choice == "1":
            start_monitoring()
        elif choice == "2":
            print("Goodbye.")
            return
        else:
            print("Please enter 1 or 2.")

if __name__ == "__main__":
    mp_proc.freeze_support()
    mp_proc.set_start_method("spawn", force=True)
    main()

import glob, heapq, json, math, os, queue, threading, time
import cv2, numpy as np, serial
from flask import Flask, Response, jsonify, make_response, render_template_string, request
from werkzeug.serving import make_server

cv2.setNumThreads(2)

AI_CLASSES = (
    "BG", "AERO", "BIKE", "BIRD", "BOAT", "BOTTLE", "BUS", "CAR", "CAT",
    "CHAIR", "COW", "TABLE", "DOG", "HORSE", "MOTO", "PERSON", "PLANT",
    "SHEEP", "SOFA", "TRAIN", "TV"
)


class ArduinoBridge:
    def __init__(self):
        self.ser, self.lock, self.running = None, threading.Lock(), True
        self.status, self.last_cmd = "DISCONNECTED", "NONE"
        self.telem = {
            "gas_raw": 0, "gas_pct": 0, "soil_raw": 0, "soil_pct": 0,
            "obs": 0, "probe": "UP", "killed": 0
        }
        self._connect()
        threading.Thread(target=self._loop, daemon=True).start()

    def _connect(self):
        for p in sorted(glob.glob("/dev/ttyACM*") + glob.glob("/dev/ttyUSB*")):
            try:
                s = serial.Serial(p, 115200, timeout=0.1)
                time.sleep(2.0)
                with self.lock:
                    self.ser, self.status = s, f"CONNECTED ({p})"
                return
            except Exception:
                pass
        with self.lock:
            self.status = "NO ARDUINO"

    def send(self, cmd):
        c = cmd.strip()
        with self.lock:
            self.last_cmd = c
            if self.ser and self.ser.is_open:
                try:
                    self.ser.write((c + "\n").encode())
                except Exception:
                    self.ser, self.status = None, "DISCONNECTED"

    def _loop(self):
        retry = 0.0
        while self.running:
            with self.lock:
                s = self.ser
            if s and s.is_open:
                try:
                    line = s.readline().decode("utf-8", errors="ignore").strip()
                    if line.startswith("{") and line.endswith("}"):
                        d = json.loads(line)
                        with self.lock:
                            self.telem.update(d)
                except Exception:
                    with self.lock:
                        self.ser, self.status = None, "DISCONNECTED"
            else:
                if time.monotonic() - retry > 2.0:
                    retry = time.monotonic()
                    self._connect()
                time.sleep(0.2)

    def get_telem(self):
        with self.lock:
            return dict(self.telem)


class Rover2DMapper:
    SRC = ((0.14, 0.38), (0.86, 0.38), (0.99, 0.98), (0.01, 0.98))
    DST = ((0.12, 0.06), (0.88, 0.06), (0.98, 0.98), (0.02, 0.98))
    NOSE_X, NOSE_Y = 240.0, 352.0

    def __init__(self, uno):
        self.uno, self.head = uno, -math.pi / 2.0
        self.H480 = cv2.getPerspectiveTransform(
            np.float32(self.SRC) * np.float32([640, 480]),
            np.float32(self.DST) * 480.0
        )
        self.H240 = cv2.getPerspectiveTransform(
            np.float32(self.SRC) * np.float32([640, 480]),
            np.float32(self.DST) * 240.0
        )
        vm = cv2.warpPerspective(
            np.full((480, 640), 255, np.uint8), self.H240, (240, 240), borderValue=0
        )
        self.valid_mask = cv2.erode(vm, np.ones((7, 7), np.uint8))
        self.target, self.tlock = None, threading.Lock()
        self.m_cmd, self.m_hold, self.m_until = None, False, 0.0
        self.killed, self.state, self.report = False, "STANDBY", None
        self.sens, self.map_mode, self.pivot_dir, self.odom_yaw = 1.0, "GROUND", 0, 0.0
        self.smooth_st, self.prev_path_grid = 0.0, np.zeros((60, 60), np.float32)
        self.last_t, self.last_cmd, self.frame_idx = None, 0.0, 0
        self.ema_d, self.ema_c = None, None
        self.tracks, self.tid = [], 1
        self.k7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        self.grid_bg = self._make_grid()
        self.net, self.ai_name = None, "LAB-ONLY"
        self.ai_cam_boxes, self.ai_map_boxes, self.ai_labels = [], [], []
        self._load_model()
        init_img = self.grid_bg.copy()
        cv2.putText(
            init_img, "SHODH NEON AI BOOTING...", (85, 240),
            cv2.FONT_HERSHEY_SIMPLEX, 0.68, (255, 240, 0), 2
        )
        ok, j0 = cv2.imencode(".jpg", init_img, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        self.q = queue.Queue(maxsize=1)
        self.jpg = j0.tobytes() if ok else None
        self.cond = threading.Condition()
        self.cam_st = "INIT"

    def _load_model(self):
        mdir = os.path.expanduser("~/models")
        proto = os.path.join(mdir, "MobileNetSSD_deploy.prototxt")
        model = os.path.join(mdir, "MobileNetSSD_deploy.caffemodel")
        if os.path.isfile(proto) and os.path.isfile(model) and os.path.getsize(model) > 1000000:
            try:
                net = cv2.dnn.readNetFromCaffe(proto, model)
                net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
                net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
                self.net, self.ai_name = net, "SSD-AI"
            except Exception:
                self.net, self.ai_name = None, "LAB-ONLY"

    def _make_grid(self):
        g = np.zeros((480, 480, 3), np.uint8)
        for r in range(60, 480, 60):
            cv2.circle(g, (240, 352), r, (70, 55, 10), 1, cv2.LINE_AA)
        for p in range(0, 480, 40):
            cv2.line(g, (p, 0), (p, 480), (42, 32, 8), 1)
            cv2.line(g, (0, p), (480, p), (42, 32, 8), 1)
        return g

    def manual_drive(self, steer, speed, mode):
        if self.killed:
            return
        with self.tlock:
            self.target, self.pivot_dir = None, 0
            if mode == "down":
                self.m_cmd = (float(steer), float(speed))
                self.m_hold = True
                self.m_until = time.monotonic() + 1.0
                self.state = "MANUAL_DRIVE"
            else:
                self.m_hold = False

    def set_target(self, x, y):
        if not self.killed:
            with self.tlock:
                self.m_cmd, self.m_hold, self.pivot_dir = None, False, 0
                self.prev_path_grid.fill(0.0)
                self.target = [float(np.clip(x, 16, 464)), float(np.clip(y, 16, 464))]
                self.state = "GOTO_TARGET"

    def sample_soil(self, lift=True):
        if self.killed:
            return
        prev = self.state
        self.state = "SAMPLING"
        self.uno.send("S")
        self.uno.send("M")
        time.sleep(2.5)
        t = self.uno.get_telem()
        self.report = {
            "time": time.strftime("%H:%M:%S"),
            "soil": t["soil_pct"],
            "gas": t["gas_pct"],
        }
        if lift:
            self.uno.send("U")
            with self.tlock:
                self.target = None
            self.state = "ARRIVED" if prev == "GOTO_TARGET" else "STANDBY"

    def _run_ai(self, frame):
        self.frame_idx += 1
        if self.net is None or (self.frame_idx % 2 == 0 and self.frame_idx > 2):
            return self.ai_cam_boxes, self.ai_map_boxes
        fh, fw = frame.shape[:2]
        blob = cv2.dnn.blobFromImage(cv2.resize(frame, (300, 300)), 0.007843, (300, 300), 127.5)
        self.net.setInput(blob)
        det = self.net.forward()
        conf_th = float(np.clip(0.45 / self.sens, 0.22, 0.78))
        cam_b, map_b, lbls = [], [], []
        for i in range(det.shape[2]):
            conf = float(det[0, 0, i, 2])
            idx = int(det[0, 0, i, 1])
            if conf < conf_th or idx <= 0 or idx >= len(AI_CLASSES):
                continue
            x1 = int(np.clip(det[0, 0, i, 3] * fw, 0, fw - 1))
            y1 = int(np.clip(det[0, 0, i, 4] * fh, 0, fh - 1))
            x2 = int(np.clip(det[0, 0, i, 5] * fw, 0, fw - 1))
            y2 = int(np.clip(det[0, 0, i, 6] * fh, 0, fh - 1))
            if (x2 - x1) < 16 or (y2 - y1) < 16:
                continue
            lbl = AI_CLASSES[idx]
            cam_b.append((lbl, conf, x1, y1, x2, y2))
            lbls.append(f"{lbl} {int(conf * 100)}%")
            if y2 >= int(fh * 0.40):
                sx, sy = 640.0 / fw, 480.0 / fh
                yb = float(np.clip(y2 * sy, 188.0, 474.0))
                yt = float(np.clip(max(y1 * sy, yb - max(18.0, (y2 - y1) * sy * 0.16)), 186.0, yb - 4.0))
                pts = np.array([[[x1 * sx, yt], [x2 * sx, yt], [x2 * sx, yb], [x1 * sx, yb]]], dtype=np.float32)
                wp = cv2.perspectiveTransform(pts, self.H240)[0]
                mx1 = int(np.clip(wp[:, 0].min(), 4, 234))
                my1 = int(np.clip(wp[:, 1].min(), 4, 234))
                mx2 = int(np.clip(wp[:, 0].max(), mx1 + 10, 238))
                my2 = int(np.clip(wp[:, 1].max(), my1 + 10, 238))
                mw, mh = min(mx2 - mx1, 110), min(my2 - my1, 64)
                if not (my2 > 180 and mx1 > 88 and mx2 < 152):
                    map_b.append((mx1, my2 - mh, mw, mh, lbl))
        self.ai_cam_boxes, self.ai_map_boxes, self.ai_labels = cam_b, map_b, lbls[:4]
        return cam_b, map_b

    def _track(self, raw_obs, raw_holes):
        dets = [("OBS", b[:4], b[4] if len(b) > 4 else "OBS") for b in raw_obs] + [
            ("HOLE", b[:4], "HOLE") for b in raw_holes
        ]
        used = set()
        for trk in self.tracks:
            bi, bs = -1, 0.15
            ax, ay, aw, ah = trk["box"]
            for i, (k, b, lbl) in enumerate(dets):
                if i in used or k != trk["kind"]:
                    continue
                bx, by, bw, bh = b
                ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
                iy = max(0, min(ay + ah, by + bh) - max(ay, by))
                iou = (ix * iy) / max(float(aw * ah + bw * bh - ix * iy), 1e-5)
                cd = math.hypot((ax + aw / 2) - (bx + bw / 2), (ay + ah / 2) - (by + bh / 2))
                sc = iou if iou >= 0.15 else (0.16 if cd <= 12.0 else 0.0)
                if sc > bs:
                    bs, bi = sc, i
            if bi >= 0:
                used.add(bi)
                trk["box"] = [0.78 * o + 0.22 * n for o, n in zip(trk["box"], dets[bi][1])]
                if dets[bi][2] != "OBS":
                    trk["lbl"] = dets[bi][2]
                trk["hits"] += 1
                trk["miss"] = 0
            else:
                trk["miss"] += 1
        for i, (k, b, lbl) in enumerate(dets):
            if i not in used:
                self.tracks.append(
                    {"id": self.tid, "kind": k, "lbl": lbl, "box": [float(v) for v in b], "hits": 1, "miss": 0}
                )
                self.tid += 1
        self.tracks = [t for t in self.tracks if t["miss"] <= 8]
        obs, holes, mask = [], [], np.zeros((240, 240), np.uint8)
        for t in self.tracks:
            if t["hits"] < (2 if t["lbl"] not in ("OBS", "HOLE") else 3):
                continue
            x = int(round(t["box"][0]))
            y = int(round(t["box"][1]))
            w = int(round(t["box"][2]))
            h = int(round(t["box"][3]))
            (obs if t["kind"] == "OBS" else holes).append((t["id"], t["lbl"], x, y, w, h))
            cv2.rectangle(mask, (max(0, x), max(0, y)), (min(239, x + w), min(239, y + h)), 255, -1)
        return obs, holes, mask

    def _detect(self, frame):
        cam_b, ai_obs = self._run_ai(frame)
        td480 = cv2.warpPerspective(
            frame, self.H480, (480, 480), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
        td = cv2.medianBlur(cv2.resize(td480, (240, 240), interpolation=cv2.INTER_AREA), 5)
        lab = cv2.cvtColor(cv2.GaussianBlur(td, (7, 7), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
        L, A, B = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]
        d = L - cv2.GaussianBlur(L, (61, 61), 0)
        c = np.hypot(A - cv2.GaussianBlur(A, (61, 61), 0), B - cv2.GaussianBlur(B, (61, 61), 0))
        self.ema_d = d if self.ema_d is None else (0.60 * self.ema_d + 0.40 * d)
        self.ema_c = c if self.ema_c is None else (0.60 * self.ema_c + 0.40 * c)
        s = self.sens
        hm = (self.ema_d < (-34.0 / s)).astype(np.uint8) * 255
        om = (
            (self.ema_d >= (-34.0 / s))
            & ((self.ema_d > (34.0 / s)) | (self.ema_c > (15.5 / s)))
        ).astype(np.uint8) * 255
        hm[self.valid_mask == 0] = 0
        om[self.valid_mask == 0] = 0
        hm[174:, 92:148] = 0
        om[174:, 92:148] = 0
        raw_o, raw_h = list(ai_obs), []
        for m, lst in ((om, raw_o), (hm, raw_h)):
            m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, self.k7), cv2.MORPH_CLOSE, self.k7)
            for cnt in cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
                x, y, w, h = cv2.boundingRect(cnt)
                area = cv2.contourArea(cnt)
                if (
                    w >= 10 and h >= 10 and area >= 110
                    and (area / float(w * h)) >= 0.38
                    and 0.20 <= (w / float(h)) <= 5.0
                ):
                    if cv2.distanceTransform(m[y : y + h, x : x + w], cv2.DIST_L2, 3).max() >= 4.0:
                        lst.append((x, y, w, h))
        obs, holes, mask = self._track(raw_o, raw_h)
        hdist = np.minimum(cv2.distanceTransform((mask == 0).astype(np.uint8), cv2.DIST_L2, 5), 240.0)
        return td480, obs, holes, hdist, cam_b

    def _astar(self, blk, pen, sx, sy, gx, gy, gpx):
        moves = (
            (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
            (-1, -1, 1.41), (1, -1, 1.41), (-1, 1, 1.41), (1, 1, 1.41),
        )
        heap, came, gc, closed = [(0.0, (sx, sy))], {}, {(sx, sy): 0.0}, set()
        while heap:
            _, cur = heapq.heappop(heap)
            if cur in closed:
                continue
            closed.add(cur)
            if cur == (gx, gy):
                pts, n, cells = [], cur, []
                while n in came:
                    cells.append(n)
                    pts.append((int((n[0] * 4 + 2) * 2), int((n[1] * 4 + 2) * 2)))
                    n = came[n]
                pts.reverse()
                pg = np.zeros((60, 60), np.float32)
                for cx0, cy0 in cells:
                    pg[max(0, cy0 - 1) : min(60, cy0 + 2), max(0, cx0 - 1) : min(60, cx0 + 2)] = 1.0
                self.prev_path_grid = pg
                return [(240, 352)] + pts + [gpx]
            cx, cy = cur
            for dx, dy, c in moves:
                nx, ny = cx + dx, cy + dy
                if 0 <= nx < 60 and 0 <= ny < 60 and not blk[ny, nx]:
                    if dx != 0 and dy != 0 and (blk[cy, nx] or blk[ny, cx]):
                        continue
                    hyst = 0.45 * (1.0 - self.prev_path_grid[ny, nx])
                    ng = gc[cur] + c * (1.0 + pen[ny, nx] + hyst)
                    if ng < gc.get((nx, ny), 1e9):
                        came[(nx, ny)], gc[(nx, ny)] = cur, ng
                        heapq.heappush(heap, (ng + math.hypot(gx - nx, gy - ny), (nx, ny)))
        return []

    def _plan(self, hdist):
        keep = hdist <= 11.0
        with self.tlock:
            mt = list(self.target) if self.target else None
        if mt:
            gx_w = int(np.clip(mt[0] / 2.0, 0, 239))
            gy_w = int(np.clip(mt[1] / 2.0, 0, 239))
            if keep[gy_w, gx_w]:
                free = np.argwhere(~keep)
                if len(free):
                    gy_w, gx_w = free[
                        int(np.argmin((free[:, 0] - gy_w) ** 2 + (free[:, 1] - gx_w) ** 2))
                    ]
            gpx = (int(gx_w * 2), int(gy_w * 2))
        else:
            ang = -math.pi / 2.0 - self.odom_yaw
            gx_w = int(np.clip(120 + math.cos(ang) * 86, 20, 220))
            gy_w = int(np.clip(176 + math.sin(ang) * 146, 20, 168))
            if keep[gy_w, gx_w]:
                free = np.argwhere(~keep)
                if len(free):
                    gy_w, gx_w = free[
                        int(np.argmin((free[:, 0] - gy_w) ** 2 + (free[:, 1] - gx_w) ** 2))
                    ]
            gpx = (int(gx_w * 2), int(gy_w * 2))
        pen = np.clip((18.0 - hdist.reshape(60, 4, 60, 4).min(axis=(1, 3))) / 7.0, 0.0, 1.0) * 3.0

        def solve(rad):
            gb = (hdist <= rad).reshape(60, 4, 60, 4).any(axis=(1, 3))
            gb[44, 30], gb[gy_w // 4, gx_w // 4] = False, False
            return self._astar(gb, pen, 30, 44, gx_w // 4, gy_w // 4, gpx)

        path, tight = solve(11.0), False
        if not path:
            path, tight = solve(7.0), True
        return path, gpx, mt, keep, tight

    def _draw_rover(self, canvas, st):
        cv2.rectangle(canvas, (204, 368), (276, 464), (18, 12, 6), -1)
        cv2.rectangle(canvas, (204, 368), (276, 464), (255, 240, 0), 2)
        for wx, wy in ((192, 374), (276, 374), (192, 430), (276, 430)):
            cv2.rectangle(canvas, (wx, wy), (wx + 12, wy + 28), (180, 140, 30), -1)
            cv2.rectangle(canvas, (wx, wy), (wx + 12, wy + 28), (255, 245, 120), 1)
        cv2.rectangle(canvas, (224, 344), (256, 368), (160, 20, 220), -1)
        cv2.rectangle(canvas, (224, 344), (256, 368), (255, 100, 255), 1)
        tip_x = int(240 + st * 1.2)
        cv2.arrowedLine(canvas, (240, 352), (tip_x, 304), (255, 240, 0), 2, tipLength=0.28)

    def _update_odom(self, st, sp, dt):
        if sp <= 0.02:
            return
        tr = float(np.clip(st / 45.0, -1.0, 1.0))
        vl = sp * (1.0 + 0.85 * tr) if tr < 0 else sp
        vr = sp * (1.0 - 0.85 * tr) if tr > 0 else sp
        ds = 0.5 * (vl + vr) * 90.0 * dt
        dth = ((vl - vr) / 0.85) * 1.35 * dt
        self.odom_yaw = (self.odom_yaw + dth + math.pi) % (2 * math.pi) - math.pi
        with self.tlock:
            if self.target:
                vx, vy = self.target[0] - self.NOSE_X, self.target[1] - self.NOSE_Y
                self.target = [
                    self.NOSE_X + vx * math.cos(dth) + vy * math.sin(dth),
                    self.NOSE_Y - vx * math.sin(dth) + vy * math.cos(dth) + ds,
                ]

    def _lookahead(self, path, look_px=56.0):
        if not path:
            return None
        for i in range(1, len(path)):
            if math.hypot(path[i][0] - self.NOSE_X, path[i][1] - self.NOSE_Y) >= look_px:
                return path[i]
        return path[-1]

    def step(self, frame, now):
        dt = 0.04 if self.last_t is None else float(np.clip(now - self.last_t, 0.0, 0.1))
        self.last_t = now
        td480, obs, holes, hdist, cam_b = self._detect(frame)
        path, gpx, mt, keep, tight = self._plan(hdist)
        raw_st, sp, now_m, t = 0.0, 0.0, time.monotonic(), self.uno.get_telem()
        bumper_hit = bool(keep[142:176, 102:138].any()) or bool(t.get("obs", 0))
        curving = False

        with self.tlock:
            mc = self.m_cmd if (self.m_cmd and (self.m_hold or now_m < self.m_until)) else None
            if self.m_cmd and not self.m_hold and now_m >= self.m_until:
                self.m_cmd = None
                if self.state == "MANUAL_DRIVE":
                    self.state = "STANDBY"

        if not self.killed and mc is not None:
            raw_st, sp = mc[0], mc[1]
        elif not self.killed and self.state in ("AUTONOMOUS", "GOTO_TARGET"):
            if mt is not None and math.hypot(mt[0] - self.NOSE_X, mt[1] - self.NOSE_Y) < 18.0:
                with self.tlock:
                    self.target = None
                self.state = "ARRIVED"
                raw_st, sp = 0.0, 0.0
            else:
                wp = self._lookahead(path, 56.0)
                if wp is not None:
                    diff = (
                        math.atan2(wp[1] - self.NOSE_Y, wp[0] - self.NOSE_X)
                        - self.head + math.pi
                    ) % (2 * math.pi) - math.pi
                    deg = math.degrees(diff)
                    if bumper_hit or abs(deg) > 45.0:
                        curving = True
                        if self.pivot_dir == 0:
                            self.pivot_dir = (
                                -1 if deg < -4 else (
                                    1 if deg > 4 else (
                                        -1 if hdist[40:180, 10:118].mean() >= hdist[40:180, 122:230].mean() else 1
                                    )
                                )
                            )
                        raw_st = 42.0 * self.pivot_dir
                        sp = 0.78 if (now_m % 0.42) < 0.25 else 0.0
                    else:
                        self.pivot_dir = 0
                        curving = abs(deg) > 10.0
                        raw_st = float(np.clip(deg * 1.15, -36.0, 36.0))
                        sp = float(np.clip(0.75 - abs(raw_st) / 85.0, 0.46, 0.75)) * (
                            0.78 if tight else 1.0
                        )
                else:
                    curving = True
                    if self.pivot_dir == 0:
                        self.pivot_dir = (
                            -1 if hdist[40:180, 10:118].mean() >= hdist[40:180, 122:230].mean() else 1
                        )
                    raw_st, sp = 42.0 * self.pivot_dir, (0.78 if (now_m % 0.42) < 0.25 else 0.0)

        self.smooth_st = (
            (0.70 * self.smooth_st + 0.30 * raw_st) if sp > 0.01 else (0.70 * self.smooth_st)
        )
        st = self.smooth_st
        self._update_odom(st, sp, dt)
        if now - self.last_cmd >= 0.08:
            self.last_cmd = now
            self.uno.send(
                "K" if self.killed else (f"D,{st:.1f},{sp:.2f}" if sp > 0.01 else "S")
            )

        cam_vis = frame.copy()
        for lbl, conf, x1, y1, x2, y2 in cam_b:
            cv2.rectangle(cam_vis, (x1, y1), (x2, y2), (255, 0, 255), 2)
            cv2.putText(
                cam_vis, f"{lbl} {int(conf * 100)}%", (x1, max(18, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 240, 0), 2
            )

        if self.map_mode == "CAM":
            canvas = cv2.resize(cam_vis, (480, 480), interpolation=cv2.INTER_AREA)
        elif self.map_mode == "RADAR":
            canvas = self.grid_bg.copy()
        else:
            canvas = cv2.add(cv2.convertScaleAbs(td480, alpha=0.82, beta=0), self.grid_bg)

        if self.map_mode != "CAM":
            for boxes, col in ((obs, (136, 46, 255)), (holes, (0, 215, 255))):
                for tid, lbl, x, y, w, h in boxes:
                    cv2.rectangle(canvas, (x * 2, y * 2), ((x + w) * 2, (y + h) * 2), col, 2)
                    cv2.putText(
                        canvas, f"{lbl}#{tid}", (x * 2, max(16, y * 2 - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 2
                    )
            active_nav = (
                (not self.killed) and (mc is None)
                and (self.state in ("AUTONOMOUS", "GOTO_TARGET"))
            )
            if active_nav and len(path) > 1:
                arr = np.array(path, np.int32).reshape((-1, 1, 2))
                cv2.polylines(canvas, [arr], False, (60, 120, 0), 7, cv2.LINE_AA)
                cv2.polylines(canvas, [arr], False, (157, 255, 0), 3, cv2.LINE_AA)
                cv2.circle(canvas, gpx, 8, (157, 255, 0), 2, cv2.LINE_AA)
            self._draw_rover(canvas, st)
            if mt is not None:
                tx, ty = int(np.clip(mt[0], 12, 468)), int(np.clip(mt[1], 34, 468))
                cv2.circle(canvas, (tx, ty), 8, (0, 220, 255), -1)
                cv2.circle(canvas, (tx, ty), 14, (255, 240, 0), 1, cv2.LINE_AA)
            canvas[30:126, 344:472] = cv2.resize(cam_vis, (128, 96), interpolation=cv2.INTER_AREA)
            cv2.rectangle(canvas, (344, 30), (472, 126), (255, 240, 0), 1)

        st_lbl = f"{self.state}(AVOID)" if curving else self.state
        cv2.rectangle(canvas, (0, 0), (480, 26), (12, 8, 4), -1)
        cv2.putText(
            canvas, f"{self.cam_st} | {self.ai_name} | {st_lbl} | O:{len(obs)} H:{len(holes)}",
            (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
            (255, 240, 0) if curving else (157, 255, 0), 1, cv2.LINE_AA
        )
        return canvas

    def start(self):
        def cap_loop():
            cap, retry = None, 0.0
            fb = np.zeros((480, 640, 3), np.uint8)
            cv2.putText(
                fb, "NO USB CAMERA DETECTED", (130, 230),
                cv2.FONT_HERSHEY_SIMPLEX, 0.85, (136, 46, 255), 2
            )
            while True:
                if cap is None and time.monotonic() - retry > 2.0:
                    retry = time.monotonic()
                    for i in range(6):
                        c = cv2.VideoCapture(i, cv2.CAP_V4L2)
                        if not c.isOpened():
                            c = cv2.VideoCapture(i)
                        if c.isOpened():
                            c.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                            c.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                            c.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                            ok, t = c.read()
                            if ok and t is not None and getattr(t, "ndim", 0) == 3 and t.size > 0:
                                self.cam_st, cap = f"CAM{i}", c
                                break
                            c.release()
                    if cap is None:
                        self.cam_st = "NO_CAM"
                ok, f = cap.read() if cap is not None else (False, None)
                valid = ok and f is not None and getattr(f, "ndim", 0) == 3 and f.size > 0
                if cap is not None and not valid:
                    cap.release()
                    cap = None
                    self.cam_st = "NO_CAM"
                if cap is None:
                    time.sleep(0.05)
                if self.q.full():
                    try:
                        self.q.get_nowait()
                    except Exception:
                        pass
                try:
                    self.q.put_nowait(f if valid else fb)
                except Exception:
                    pass

        def proc_loop():
            lf = np.zeros((480, 640, 3), np.uint8)
            while True:
                try:
                    try:
                        lf = self.q.get(timeout=0.05)
                    except Exception:
                        pass
                    out = self.step(lf, time.perf_counter())
                except Exception as e:
                    out = self.grid_bg.copy()
                    cv2.putText(
                        out, f"ERR: {str(e)[:42]}", (14, 240),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (136, 46, 255), 2
                    )
                ok, jpg = cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                if ok:
                    with self.cond:
                        self.jpg = jpg.tobytes()
                        self.cond.notify_all()

        threading.Thread(target=cap_loop, daemon=True).start()
        threading.Thread(target=proc_loop, daemon=True).start()


app = Flask(__name__)
uno = ArduinoBridge()
brain = Rover2DMapper(uno)
brain.start()


@app.after_request
def add_cors_headers(resp):
    resp.headers["Access-Control-Allow-Origin"] = "*"
    resp.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization"
    resp.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    return resp


HTML = """<!DOCTYPE html><html><head><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>SHODH — Neon AI Rover</title><style>
body{margin:0;font-family:sans-serif;background:#020617;color:#e2e8f0;display:flex;flex-wrap:wrap}
.vp{flex:1 1 460px;text-align:center;background:#01040f;padding:10px}
#m{width:100%;max-width:500px;aspect-ratio:1/1;background:#000;border:2px solid #00f0ff;box-shadow:0 0 18px rgba(0,240,255,.35);border-radius:10px;cursor:crosshair}
.pn{width:330px;padding:12px;background:#090f24;border-left:1px solid #1e3a5f;display:flex;flex-direction:column;gap:8px}
.row{display:flex;gap:6px}button{flex:1;padding:10px;font-weight:700;border:1px solid #00f0ff55;border-radius:7px;background:#0f172a;color:#e2e8f0;cursor:pointer;user-select:none;touch-action:manipulation}
button:hover{box-shadow:0 0 10px rgba(0,240,255,.4)}
.kb{background:#dc2626;border-color:#ff4d6d;box-shadow:0 0 12px rgba(255,46,136,.45);padding:13px;font-size:1.05rem;color:#fff}
.bg{background:#059669;border-color:#00ff9d}.ba{background:#d97706;border-color:#ffd000}.bb{background:#2563eb;border-color:#00f0ff}.bd{background:#0284c7;border-color:#00f0ff;padding:14px;font-size:1rem}
.cd{background:#050a1a;border:1px solid #00f0ff44;padding:9px;border-radius:8px;font-size:0.85rem}
</style></head><body>
<div class="vp"><img id="m" src="/video_feed"><p style="color:#00f0ff;font-size:0.8rem">SHODH NEON AI | Tap map: Navigate to Pin | WASD: Drive | SPACE: Kill</p></div>
<div class="pn">
<button class="kb" onclick="cmd('kill')">EMERGENCY KILLSWITCH</button>
<div class="row"><button class="bg" onclick="cmd('rearm')">RE-ARM</button><button class="ba" onclick="cmd('stop')">STOP</button><button class="bb" onclick="cmd('auto')">AUTO MOVE</button></div>
<div class="cd">
  <div class="row" style="margin-bottom:6px"><button onclick="cmd('mode',{v:'GROUND'})">2D NEON MAP</button><button onclick="cmd('mode',{v:'RADAR'})">PURE RADAR</button><button onclick="cmd('mode',{v:'CAM'})">AI CAM</button></div>
  <div style="font-size:0.8rem">AI Sensitivity: <b id="sv" style="color:#00ff9d">1.0x</b> <input type="range" min="5" max="18" value="10" oninput="sv.innerText=(this.value/10).toFixed(1)+'x';cmd('sens',{v:this.value/10})" style="width:58%;vertical-align:middle"></div>
</div>
<div class="cd">
  <div style="color:#00f0ff;font-weight:700;margin-bottom:6px">WHEEL MOVEMENT PAD</div>
  <div class="row" style="margin-bottom:6px"><button class="bd" onpointerdown="drv(0,'down')" onpointerup="drv(0,'up')" onpointerleave="drv(0,'up')">▲ FORWARD</button></div>
  <div class="row" style="margin-bottom:6px"><button class="bd" onpointerdown="drv(-42,'down')" onpointerup="drv(0,'up')" onpointerleave="drv(0,'up')">◄ LEFT</button><button class="ba" onclick="cmd('stop')">■ STOP</button><button class="bd" onpointerdown="drv(42,'down')" onpointerup="drv(0,'up')" onpointerleave="drv(0,'up')">► RIGHT</button></div>
  <div style="font-size:0.8rem">Speed: <b id="spv" style="color:#00ff9d">80%</b> <input id="spd" type="range" min="40" max="100" value="80" oninput="spv.innerText=this.value+'%'" style="width:65%;vertical-align:middle"></div>
</div>
<div class="cd">
  <div>State: <b id="st" style="color:#00ff9d">--</b> | Model: <b id="ai" style="color:#ff2e88">--</b> | <span id="sr">--</span></div>
  <div>AI Objects: <b id="al" style="color:#00f0ff">NONE</b></div>
  <div>Soil: <b id="sl">--%</b> | Gas: <b id="gs">--%</b> | Sonar: <b id="ob">CLEAR</b> | Probe: <b id="pr">UP</b></div>
  <div id="rp" style="color:#00ff9d;margin-top:4px"></div>
</div>
<div class="row"><button class="ba" onclick="cmd('probe_down')">Drop Probe (M)</button><button onclick="cmd('probe_up')">Lift Probe (U)</button></div>
<div class="row"><button onclick="cmd('arm',{j:'B',d:10})">Base+</button><button onclick="cmd('arm',{j:'B',d:-10})">Base-</button><button onclick="cmd('arm',{j:'L',d:10})">Low+</button><button onclick="cmd('arm',{j:'L',d:-10})">Low-</button></div>
<div class="row"><button onclick="cmd('arm',{j:'U',d:10})">Up+</button><button onclick="cmd('arm',{j:'U',d:-10})">Up-</button><button onclick="cmd('arm',{j:'C',d:5})">Open</button><button onclick="cmd('arm',{j:'C',d:-5})">Close</button></div>
<button class="bg" onclick="cmd('arm_home')">Home Arm (H)</button>
</div><script>
const m=document.getElementById('m');
m.onclick=e=>{const r=m.getBoundingClientRect();cmd('target',{x:Math.round(((e.clientX-r.left)/r.width)*480),y:Math.round(((e.clientY-r.top)/r.height)*480)});};
m.oncontextmenu=e=>{e.preventDefault();cmd('auto');};
document.onkeydown=e=>{if(e.repeat)return;if(e.code==='Space'){e.preventDefault();cmd('kill');}else if(e.key==='w'||e.key==='ArrowUp')drv(0,'down');else if(e.key==='a'||e.key==='ArrowLeft')drv(-42,'down');else if(e.key==='d'||e.key==='ArrowRight')drv(42,'down');else if(e.key==='s'||e.key==='ArrowDown')cmd('stop');};
document.onkeyup=e=>{if(['w','a','d','ArrowUp','ArrowLeft','ArrowRight'].includes(e.key))drv(0,'up');};
function drv(st,mode){cmd('drive',{st,sp:Number(spd.value)/100,mode});}
function cmd(c,p={}){fetch('/api/cmd',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({c,...p})});}
setInterval(async()=>{try{const d=await(await fetch('/api/status')).json();st.innerText=d.state;ai.innerText=d.ai;sr.innerText=d.serial;al.innerText=d.ai_labels.length?d.ai_labels.join(', '):'NONE';sl.innerText=d.telem.soil_pct+'%';gs.innerText=d.telem.gas_pct+'%';ob.innerText=d.telem.obs?'BLOCKED!':'CLEAR';pr.innerText=d.telem.probe;if(d.report)rp.innerText='Report ('+d.report.time+'): Soil '+d.report.soil+'% | Gas '+d.report.gas+'%';}catch(e){}},500);
</script></body></html>"""


@app.route("/")
def index():
    return render_template_string(HTML)


@app.route("/video_feed")
def video_feed():
    def gen():
        last = None
        while True:
            with brain.cond:
                if brain.jpg is last:
                    brain.cond.wait(timeout=0.5)
                j = brain.jpg
            if j:
                last = j
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + j + b"\r\n"
                time.sleep(0.03)
    return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/api/cmd", methods=["POST", "OPTIONS"])
def api_cmd():
    if request.method == "OPTIONS":
        return make_response("", 204)
    d = request.get_json(force=True)
    c = d.get("c")
    if c == "drive":
        brain.manual_drive(d.get("st", 0), d.get("sp", 0), d.get("mode", "up"))
    elif c == "kill":
        brain.killed, brain.state = True, "KILLED"
        with brain.tlock:
            brain.target, brain.m_cmd, brain.pivot_dir = None, None, 0
        uno.send("K")
        uno.send("S")
    elif c == "rearm":
        brain.killed, brain.state, brain.odom_yaw, brain.pivot_dir = False, "STANDBY", 0.0, 0
        uno.send("R")
    elif c == "stop":
        with brain.tlock:
            brain.target, brain.m_cmd, brain.m_hold, brain.pivot_dir = None, None, False, 0
        if not brain.killed:
            brain.state = "STANDBY"
        uno.send("S")
    elif c == "auto":
        with brain.tlock:
            brain.target, brain.m_cmd, brain.m_hold, brain.pivot_dir = None, None, False, 0
        brain.odom_yaw = 0.0
        brain.prev_path_grid.fill(0.0)
        if not brain.killed:
            brain.state = "AUTONOMOUS"
    elif c == "target":
        brain.set_target(d["x"], d["y"])
    elif c == "sens":
        brain.sens = float(d.get("v", 1.0))
    elif c == "mode":
        brain.map_mode = d.get("v", "GROUND")
    elif c == "probe_down":
        threading.Thread(target=brain.sample_soil, args=(False,), daemon=True).start()
    elif c == "probe_up":
        uno.send("U")
    elif c == "arm":
        uno.send(f"A,{d['j']},{int(d['d'])}")
    elif c == "arm_home":
        uno.send("H")
    return jsonify({"ok": True})


@app.route("/api/status", methods=["GET", "OPTIONS"])
def api_status():
    if request.method == "OPTIONS":
        return make_response("", 204)
    return jsonify({
        "state": brain.state,
        "cam": brain.cam_st,
        "ai": brain.ai_name,
        "ai_labels": brain.ai_labels,
        "serial": uno.status,
        "telem": uno.get_telem(),
        "report": brain.report,
    })


if __name__ == "__main__":
    def run80():
        try:
            make_server("0.0.0.0", 80, app, threaded=True).serve_forever()
        except Exception as e:
            print("Port 80:", e)

    threading.Thread(target=run80, daemon=True).start()
    make_server("0.0.0.0", 5000, app, threaded=True).serve_forever()
import os
import time
import threading
import cv2
import numpy as np
import RPi.GPIO as GPIO

# ================= GPIO SETUP (motors only, IR not used) =================
GPIO.setmode(GPIO.BCM)
GPIO.setwarnings(False)

LEFT_FWD,  LEFT_BACK  = 23, 24    # IN1, IN2
RIGHT_FWD, RIGHT_BACK = 20, 21    # IN3, IN4
ENA, ENB = 13, 12

for p in (LEFT_FWD, LEFT_BACK, RIGHT_FWD, RIGHT_BACK, ENA, ENB):
    GPIO.setup(p, GPIO.OUT, initial=GPIO.LOW)
pwmLeft = GPIO.PWM(ENA, 1000)
pwmRight = GPIO.PWM(ENB, 1000)
pwmLeft.start(0)
pwmRight.start(0)

# ================= TUNING =================
W, H = 320, 240
SHOW = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
START_DELAY_S = 5.0                # without a display the robot starts after this many seconds

# Two webcams. Each has its own bird's-eye trapezoid (fractions of the image, on the FLOOR).
# Find the numbers with:  v4l2-ctl --list-devices   (usually 0 and 2)
CAMS = {
    "low":  dict(index=0, top_y=0.50, bot_y=0.95, top_x=(0.25, 0.75), bot_x=(0.0, 1.0),
                 lane_w=180, offset=0, flip=(False, False)),
    "high": dict(index=2, top_y=0.35, bot_y=0.95, top_x=(0.20, 0.80), bot_x=(0.0, 1.0),
                 lane_w=140, offset=0, flip=(False, False)),
}
# offset = pixels to shift the aim point if that camera is not centred on the robot
CAM_STALE_S  = 0.50                # a camera with no new frame this long counts as failed
CAM_FAULT_S  = 1.00                # both cameras failed this long -> FAULT

# Vision
BEV_ROI_TOP  = 0.10                # ignore the stretched far end of the bird's-eye image
EDGE_IGNORE  = 6
DARK_RATIO, DARK_MIN, DARK_MAX = 0.55, 25, 110
N_WIN, WIN_MARGIN, MIN_PIX, HIST_MIN = 8, 34, 40, 15
FAR_W_RATIO  = 1.00

# Steering (same style as before)
KP, KD, KC   = 1.00, 0.05, 0.40    # offset (low cam), damping, curve ahead (high cam)
DEADBAND     = 0.03
SMOOTH       = 0.50
MAX_STEER    = 0.60
STEER_SIGN   = 1                   # set -1 if the robot steers the wrong way
STEER_SLEW   = 5.0
SHARP_ERROR  = 0.35
SHARP_OUTER, SHARP_INNER = 0.60, 0.00
DISAGREE     = 0.45                # cameras differ by more than this (offset units) -> slow down

# Speed
BASE_SPEED, MIN_SPEED = 0.35, 0.22
APPROACH_SPEED = 0.26              # speed while a cross bar is coming
DEGRADED_SPEED = 0.22              # speed with only one camera
SEARCH_SPEED, SEARCH_STEER = 0.22, 0.45
ACCEL        = 4.0

# Frames needed to change state
LOST_FRAMES, REACQUIRE_FRAMES = 3, 3
SEARCH_MAX_S = 2.5

# Cross bar and turn
BAR_ROW_FRAC, BAR_MIN_ROWS = 0.55, 4
BAR_TRIGGER      = 0.92            # low cam: bar's bottom edge this far down -> stop
HIGH_BAR_TRIGGER = 0.50            # high cam: bar this far down -> start slowing (APPROACH)
APPROACH_MAX_S   = 4.0
BAR_CLEAR_FRAMES = 5
BAR_DEADBAND     = 32
TURN_BY_VISIBLE_LINE = True        # only RIGHT line seen -> turn right, only LEFT line seen -> turn left
TURN_DIR_DEFAULT = 1               # 1 right, -1 left (when no side can be decided)
STOP_TIME        = 0.15
TURN_SPEED       = 1.00
TURN_MIN_TIME, TURN_MAX_TIME = 0.40, 5.00
TURN_CONFIRM     = 3               # frames with one or more lane lines and no bar to finish a turn

# ================= MOTOR CONTROL (same as before) =================
cur_l = cur_r = 0.0
last_t = time.time()

def set_wheel(side, speed, forward=True):
    """FORWARD = FWD pin 0 and BACK pin 1 on this wiring."""
    speed = max(0.0, min(1.0, speed))
    fwd_level, back_level = (0, 1) if forward else (1, 0)
    if side == "L":
        GPIO.output(LEFT_FWD, fwd_level)
        GPIO.output(LEFT_BACK, back_level)
        pwmLeft.ChangeDutyCycle(speed * 100)
    else:
        GPIO.output(RIGHT_FWD, fwd_level)
        GPIO.output(RIGHT_BACK, back_level)
        pwmRight.ChangeDutyCycle(speed * 100)

def drive(left, right):
    """Both wheels forward, with a speed ramp so starts and corrections are smooth."""
    global cur_l, cur_r, last_t
    now = time.time()
    step = ACCEL * max(now - last_t, 0.001)
    last_t = now
    cur_l += max(-step, min(step, left - cur_l))
    cur_r += max(-step, min(step, right - cur_r))
    set_wheel("L", cur_l, True)
    set_wheel("R", cur_r, True)

def drive_with_steer(speed, steer):
    """steer > 0: turn right (left wheel faster). steer < 0: turn left."""
    drive(speed + steer, speed - steer)

def sharp_correction(direction):
    if direction > 0:
        drive(SHARP_OUTER, SHARP_INNER)
    else:
        drive(SHARP_INNER, SHARP_OUTER)

def pivot(direction, speed):
    """Spin on the spot at once (no ramp). direction > 0 = right."""
    global cur_l, cur_r
    cur_l = cur_r = speed
    set_wheel("L", speed, direction > 0)
    set_wheel("R", speed, direction < 0)

def stop():
    global cur_l, cur_r
    cur_l = cur_r = 0.0
    pwmLeft.ChangeDutyCycle(0)
    pwmRight.ChangeDutyCycle(0)
    for p in (LEFT_FWD, LEFT_BACK, RIGHT_FWD, RIGHT_BACK):
        GPIO.output(p, 0)

def clamp(v, lo, hi):
    return max(lo, min(hi, v))

# ================= WEBCAM (one thread per camera, always the newest frame) =================
class Cam(threading.Thread):
    def __init__(self, name, cfg):
        super().__init__(daemon=True)
        self.name, self.cfg = name, cfg
        self.cap = cv2.VideoCapture(cfg["index"], cv2.CAP_V4L2)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.opened = self.cap.isOpened()
        self.frame, self.stamp, self.running = None, 0.0, True

    def run(self):
        fh, fv = self.cfg["flip"]
        while self.running:
            ok, f = self.cap.read()
            if not ok or f is None:
                time.sleep(0.02)
                continue
            if f.shape[1] != W or f.shape[0] != H:
                f = cv2.resize(f, (W, H))
            if fh and fv:
                f = cv2.flip(f, -1)
            elif fh:
                f = cv2.flip(f, 1)
            elif fv:
                f = cv2.flip(f, 0)
            self.frame, self.stamp = f, time.time()

    def get(self):
        return self.frame, self.stamp

    def close(self):
        self.running = False
        time.sleep(0.05)
        self.cap.release()

# ================= VISION (one Analyzer per camera) =================
class Result:
    def __init__(self):
        self.ok = False            # at least one lane line found
        self.sides = ""            # "L", "R", "LR" or ""
        self.est = {}              # side -> (x at near row, x at far row) in bird's-eye pixels
        self.near = self.far = None
        self.bar = None
        self.boxes, self.pts = [], []
        self.bev = self.mask = None
        self.hist = (0, 0)

class Analyzer:
    def __init__(self, cfg):
        self.cfg = cfg
        tx, bx = cfg["top_x"], cfg["bot_x"]
        self.src = np.float32([[tx[0] * W, cfg["top_y"] * H], [tx[1] * W, cfg["top_y"] * H],
                               [bx[1] * W, cfg["bot_y"] * H], [bx[0] * W, cfg["bot_y"] * H]])
        dst = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
        self.M = cv2.getPerspectiveTransform(self.src, dst)
        self.roi_top = int(H * BEV_ROI_TOP)
        self.roi_h = H - self.roi_top
        self.thr = None
        self.lane_w = float(cfg["lane_w"])     # distance between the lines, learned
        self.known = False
        self.stamp, self.res = -1.0, None

    def _slide(self, mask, base, boxes):
        h = mask.shape[0]
        win_h = h // N_WIN
        x, miss, pts = float(base), 0, []
        for k in range(N_WIN):
            y1 = h - k * win_h
            y0 = y1 - win_h
            x0, x1 = int(max(0, x - WIN_MARGIN)), int(min(W, x + WIN_MARGIN))
            cols = np.nonzero(mask[y0:y1, x0:x1])[1]
            ok = len(cols) >= MIN_PIX
            boxes.append((x0, y0 + self.roi_top, x1, y1 + self.roi_top, ok))
            if ok:
                x = x0 + float(cols.mean())
                pts.append((x, y0 + win_h / 2.0 + self.roi_top))
                miss = 0
            else:
                miss += 1
                if miss > 2:
                    break
        return pts

    def analyze(self, frame, stamp):
        if stamp == self.stamp and self.res is not None:
            return self.res                      # same frame as last time
        r = Result()
        r.bev = bev = cv2.warpPerspective(frame, self.M, (W, H))
        gray = cv2.cvtColor(bev[self.roi_top:], cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        target = clamp(float(np.median(blur)) * DARK_RATIO, DARK_MIN, DARK_MAX)
        self.thr = target if self.thr is None else self.thr + 0.2 * (target - self.thr)
        _, mask = cv2.threshold(blur, self.thr, 255, cv2.THRESH_BINARY_INV)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

        dark = mask > 0
        rows = np.where(dark.mean(axis=1) > BAR_ROW_FRAC)[0]
        if len(rows) >= BAR_MIN_ROWS:
            cols = np.where(dark[rows].mean(axis=0) > 0.5)[0]
            r.bar = {"bottom": int(rows.max()) / float(self.roi_h),
                     "centre": float(cols.mean()) if len(cols) else W / 2}
            mask[max(0, rows.min() - 1):rows.max() + 2, :] = 0   # keep the bar out of the line search
        r.mask = mask

        hist = (mask[-int(self.roi_h * 0.45):] > 0).sum(axis=0)
        hist[:EDGE_IGNORE] = 0
        hist[W - EDGE_IGNORE:] = 0
        left_h, right_h = hist[:W // 2], hist[W // 2:]
        r.hist = (int(left_h.max()), int(right_h.max()))
        lines = {}
        if left_h.max() >= HIST_MIN:
            lines["L"] = self._slide(mask, int(left_h.argmax()), r.boxes)
        if right_h.max() >= HIST_MIN:
            lines["R"] = self._slide(mask, W // 2 + int(right_h.argmax()), r.boxes)

        near_y, far_y = H - 12, self.roi_top + self.roi_h * 0.30
        count = {}
        for side, pts in lines.items():
            if len(pts) >= 2:
                r.pts += pts
                a, b = np.polyfit([p[1] for p in pts], [p[0] for p in pts], 1)
                r.est[side] = (a * near_y + b, a * far_y + b)
                count[side] = len(pts)

        if "L" in r.est and "R" in r.est:
            measured = r.est["R"][0] - r.est["L"][0]
            if not self.known and 0.2 * W <= measured <= 0.95 * W:
                self.lane_w, self.known = measured, True       # first clean view of both lines
            elif self.known and 0.6 * self.lane_w <= measured <= 1.6 * self.lane_w:
                self.lane_w += 0.1 * (measured - self.lane_w)
            else:                                              # does not fit a lane: keep the stronger line
                del r.est["R" if count["L"] >= count["R"] else "L"]

        if r.est:
            def centre(i):
                w = self.lane_w if i == 0 else self.lane_w * FAR_W_RATIO
                if "L" in r.est and "R" in r.est:
                    return (r.est["L"][i] + r.est["R"][i]) / 2
                if "L" in r.est:                               # one line is enough
                    return r.est["L"][i] + w / 2
                return r.est["R"][i] - w / 2
            r.ok, r.sides = True, "".join(sorted(r.est))
            r.near, r.far = centre(0), centre(1)
        self.stamp, self.res = stamp, r
        return r

# ================= STEERING =================
class Steer:
    def __init__(self):
        self.reset()

    def reset(self):
        self.smoothed = self.prev = self.steer = 0.0

    def update(self, error, curve, dt):
        self.smoothed = SMOOTH * self.smoothed + (1 - SMOOTH) * error
        deriv = (self.smoothed - self.prev) / dt
        self.prev = self.smoothed
        e = float(np.sign(self.smoothed)) * max(0.0, abs(self.smoothed) - DEADBAND)
        target = clamp(STEER_SIGN * (KP * e + KD * deriv + KC * curve), -MAX_STEER, MAX_STEER)
        step = STEER_SLEW * dt
        self.steer += clamp(target - self.steer, -step, step)
        return self.steer

def drive_lane(st, cap):
    """Drive with the current steering; slower in hard curves. Returns a short text."""
    if abs(st.smoothed) > SHARP_ERROR:
        sharp_correction(st.steer)
        return "SHARP"
    speed = BASE_SPEED - (BASE_SPEED - MIN_SPEED) * min(1.0, abs(st.steer) / MAX_STEER)
    drive_with_steer(min(speed, cap), st.steer)
    return "ok"

def offset_of(res, cam):
    """Lane-centre offset of one camera, -1 (far left) .. +1 (far right)."""
    return (res.near - (W / 2 + cam["offset"])) / (W / 2)

def choose_turn(low, high, bar_centre):
    """Right line seen only -> right. Left line seen only -> left. Otherwise use the bar."""
    if TURN_BY_VISIBLE_LINE:
        for r in (low, high):
            if r is not None and r.ok and len(r.sides) == 1:
                return 1 if r.sides == "R" else -1
    if bar_centre is not None:
        if bar_centre < W / 2 - BAR_DEADBAND:
            return 1
        if bar_centre > W / 2 + BAR_DEADBAND:
            return -1
    return TURN_DIR_DEFAULT

# ================= DISPLAY =================
def view(frame, an, res, name, text):
    img = frame.copy() if frame is not None else np.zeros((H, W, 3), np.uint8)
    cv2.polylines(img, [an.src.astype(np.int32)], True, (0, 255, 255), 1)
    cv2.putText(img, name + " " + text[:40], (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
    top = res.bev.copy() if res is not None else np.zeros((H, W, 3), np.uint8)
    if res is not None:
        cv2.line(top, (W // 2, 0), (W // 2, H), (255, 0, 255), 1)
        for (x0, y0, x1, y1, ok) in res.boxes:
            cv2.rectangle(top, (x0, y0), (x1, y1), (0, 255, 0) if ok else (0, 0, 255), 1)
        for (x, y) in res.pts:
            cv2.circle(top, (int(x), int(y)), 3, (0, 255, 255), -1)
        if res.near is not None:
            cv2.circle(top, (int(res.near), H - 12), 6, (0, 0, 255), 2)
        if res.bar is not None:
            cv2.putText(top, "BAR", (5, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
    return img, top

# ================= MAIN (FSM) =================
def main():
    cams = {n: Cam(n, c) for n, c in CAMS.items()}
    for n, c in cams.items():
        if not c.opened:
            print("FAULT: webcam '%s' not found at index %d. Check: v4l2-ctl --list-devices" % (n, c.cfg["index"]))
            for k in cams.values():
                k.cap.release()
            stop()
            GPIO.cleanup()
            return
        c.start()
    an = {n: Analyzer(c) for n, c in CAMS.items()}

    print("INIT: waiting for both cameras...")
    t0 = time.time()
    while time.time() - t0 < 4.0 and any(c.frame is None for c in cams.values()):
        time.sleep(0.05)
    if any(c.frame is None for c in cams.values()):
        print("FAULT: a camera gives no frames. Check the USB ports and CAM indexes.")
        for c in cams.values():
            c.close()
        stop()
        GPIO.cleanup()
        return

    state, state_start = "READY", time.time()
    start_at = None if SHOW else time.time() + START_DELAY_S
    fault_reason = ""
    st = Steer()
    turn_dir, turn_good = 1, 0
    bar_clear, bar_armed = BAR_CLEAR_FRAMES, True
    low_lost = high_lost = 0
    low_good = any_good = 0
    last_dir = 0
    both_dead_since = None
    prev_time, last_print, decision = time.time(), 0.0, ""

    def enter(new_state, now):
        nonlocal state, state_start
        state, state_start = new_state, now

    try:
        while True:
            now = time.time()
            dt = max(now - prev_time, 1e-3)
            prev_time = now

            fr, res, fresh = {}, {}, {}
            for n, c in cams.items():
                f, stamp = c.get()
                fresh[n] = f is not None and (now - stamp) < CAM_STALE_S
                fr[n] = f
                res[n] = an[n].analyze(f, stamp) if fresh[n] else None
            low, high = res["low"], res["high"]
            low_ok = low is not None and low.ok
            high_ok = high is not None and high.ok
            low_bar = low.bar if low is not None else None
            high_bar = high.bar if high is not None else None

            low_lost = 0 if low_ok else low_lost + 1
            high_lost = 0 if high_ok else high_lost + 1
            low_good = low_good + 1 if low_ok else 0
            any_good = any_good + 1 if (low_ok or high_ok) else 0
            if low_bar is None and high_bar is None:
                bar_clear += 1
                if bar_clear >= BAR_CLEAR_FRAMES:
                    bar_armed = True
            else:
                bar_clear = 0

            # cameras both dead -> fault
            if not fresh["low"] and not fresh["high"]:
                both_dead_since = both_dead_since or now
                if now - both_dead_since > CAM_FAULT_S and state != "FAULT":
                    fault_reason = "both cameras failed"
                    stop()
                    enter("FAULT", now)
            else:
                both_dead_since = None

            # ---------- READY ----------
            if state == "READY":
                stop()
                decision = "READY: press s to start" if SHOW else "READY: starting soon"
                if start_at is not None and now >= start_at:
                    st.reset()
                    enter("FOLLOW", now)
                    start_at = None

            # ---------- FOLLOW / APPROACH ----------
            elif state in ("FOLLOW", "APPROACH"):
                cap = BASE_SPEED if state == "FOLLOW" else APPROACH_SPEED

                # cross bar handling
                if bar_armed and low_bar is not None and low_bar["bottom"] >= BAR_TRIGGER:
                    turn_dir = choose_turn(low, high, low_bar["centre"])
                    stop()
                    bar_armed = False
                    enter("CROSS_STOP", now)
                    decision = "BAR AT ROBOT -> STOP, turn " + ("RIGHT" if turn_dir > 0 else "LEFT")
                elif (state == "FOLLOW" and bar_armed and high_bar is not None
                      and high_bar["bottom"] >= HIGH_BAR_TRIGGER):
                    enter("APPROACH", now)
                    decision = "BAR AHEAD -> APPROACH"
                elif state == "APPROACH" and (
                        (high_bar is None and low_bar is None and now - state_start > 0.5)
                        or now - state_start > APPROACH_MAX_S):
                    enter("FOLLOW", now)
                    decision = "bar gone -> FOLLOW"

                elif low_ok:
                    e_low = offset_of(low, CAMS["low"])
                    curve = 0.0
                    note = ""
                    if high_ok:
                        curve = (high.far - high.near) / (W / 2)        # lane shape far ahead
                        if abs(offset_of(high, CAMS["high"]) - e_low) > DISAGREE:
                            cap = min(cap, DEGRADED_SPEED)
                            note = " CAMS DISAGREE"
                    st.update(e_low, curve, dt)
                    mode = drive_lane(st, cap)
                    last_dir = 1 if st.smoothed > 0 else -1
                    decision = "%s %s off=%+.2f steer=%+.2f curve=%+.2f low=%s high=%s%s" % (
                        state, mode, st.smoothed, st.steer, curve, low.sides, high.sides if high_ok else "-", note)

                elif low_lost >= LOST_FRAMES:
                    enter("DEGRADED" if high_ok else "SEARCH", now)
                    decision = "low camera lost -> " + state
                else:
                    drive_with_steer(DEGRADED_SPEED, st.steer * 0.9)     # short gap: keep going
                    decision = "%s low camera gap" % state

            # ---------- CROSS_STOP ----------
            elif state == "CROSS_STOP":
                stop()
                decision = "STOPPED at bar"
                if now - state_start >= STOP_TIME:
                    turn_good = 0
                    enter("TURN", now)
                    pivot(turn_dir, TURN_SPEED)

            # ---------- TURN ----------
            elif state == "TURN":
                pivot(turn_dir, TURN_SPEED)
                elapsed = now - state_start
                # finished when the bar is gone and at least ONE lane line is seen again
                turn_good = turn_good + 1 if (low_bar is None and low_ok) else 0
                if elapsed >= TURN_MIN_TIME and turn_good >= TURN_CONFIRM:
                    stop()
                    st.reset()
                    enter("FOLLOW", now)
                    decision = "TURN DONE"
                elif elapsed >= TURN_MAX_TIME:
                    stop()
                    enter("SEARCH", now)
                    decision = "TURN TIMEOUT -> SEARCH"
                else:
                    decision = "TURNING %s (%.1fs) line=%s" % (
                        "RIGHT" if turn_dir > 0 else "LEFT", elapsed, low.sides if low_ok else "-")

            # ---------- DEGRADED (high camera only) ----------
            elif state == "DEGRADED":
                if low_good >= REACQUIRE_FRAMES:
                    st.reset()
                    enter("FOLLOW", now)
                    decision = "low camera back -> FOLLOW"
                elif high_ok:
                    st.update(offset_of(high, CAMS["high"]), 0.0, dt)
                    mode = drive_lane(st, DEGRADED_SPEED)
                    last_dir = 1 if st.smoothed > 0 else -1
                    decision = "DEGRADED %s off=%+.2f steer=%+.2f high=%s" % (mode, st.smoothed, st.steer, high.sides)
                elif high_lost >= LOST_FRAMES:
                    enter("SEARCH", now)
                    decision = "both cameras lost -> SEARCH"
                else:
                    drive_with_steer(DEGRADED_SPEED, st.steer * 0.9)
                    decision = "DEGRADED gap"

            # ---------- SEARCH ----------
            elif state == "SEARCH":
                if any_good >= REACQUIRE_FRAMES:
                    st.reset()
                    enter("FOLLOW" if low_ok else "DEGRADED", now)
                    decision = "lane found -> " + state
                elif now - state_start > SEARCH_MAX_S:
                    fault_reason = "lane lost"
                    stop()
                    enter("FAULT", now)
                else:
                    drive_with_steer(SEARCH_SPEED, (last_dir or 1) * SEARCH_STEER)
                    decision = "SEARCHING toward %s (%.1fs)" % ("right" if last_dir >= 0 else "left", now - state_start)

            # ---------- FAULT ----------
            elif state == "FAULT":
                stop()
                decision = "FAULT: %s (press r)" % fault_reason

            if now - last_print >= 0.2:
                print("%-9s %s" % (state, decision))
                last_print = now

            if SHOW:
                lv, lb = view(fr["low"], an["low"], low, "LOW", state + " " + decision)
                hv, hb = view(fr["high"], an["high"], high, "HIGH", "L=%d R=%d" % (
                    high.hist if high is not None else (0, 0)))
                cv2.imshow("Cameras (low | high)", np.hstack([lv, hv]))
                cv2.imshow("Birdseye (low | high)", np.hstack([lb, hb]))
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                elif key == ord("s") and state == "READY":
                    st.reset()
                    enter("FOLLOW", now)
                elif key == ord("p"):
                    stop()
                    enter("READY", now)
                elif key == ord("r") and state == "FAULT":
                    enter("READY", now)

            time.sleep(0.01)

    except KeyboardInterrupt:
        print("Stopped by user.")
    finally:
        stop()
        pwmLeft.stop()
        pwmRight.stop()
        GPIO.cleanup()
        for c in cams.values():
            c.close()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()

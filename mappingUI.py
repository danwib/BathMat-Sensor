"""
mappingUI.py — Robust serial frame reader + live pressure heatmap UI

Changes made:
- Added a background serial reader thread so slow interpolation/rendering can't desync the stream.
- Added support for INTERP_METHOD = None:
    * No zoom/griddata is performed.
    * We display the raw 48x48 matrix and rely on imshow interpolation to scale it visually.
- Precomputed griddata coordinates (so griddata is less punishing if you use it).
- Calibration now averages NEW frames coming from the reader thread (no concurrent serial reads).

Requires:
  pip install pyserial numpy scipy matplotlib

Protocol assumed from Arduino:
  - 1 byte SOF marker: 0x00
  - 1 byte frame_id:  0x01..0xFF
  - payload: 48*48 bytes, each in 0x01..0xFF (NEVER 0x00)

If your Arduino does NOT send a frame_id, set HAS_FRAME_ID = False below.
"""

from __future__ import print_function

import time
import threading
import serial
import numpy as np

import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.widgets import Button
from matplotlib.colors import LogNorm

from scipy.interpolate import griddata
from scipy.ndimage import zoom

print("Inititalised")

# =========================
# Configuration
# =========================
PORT = "/dev/ttyUSB0"
BAUD = 230400
TIMEOUT_S = 1.0  # Increase (e.g. 3.0) if you slowed ADC / increased scan time.

FRAME_W, FRAME_H = 48, 48
FRAME_N = FRAME_W * FRAME_H

SOF = 0x00
HAS_FRAME_ID = True  # set False if Arduino sends only SOF + payload

# Display / processing
UPSCALE = 128
INTERP_METHOD = "zoom"  # "zoom", "griddata", or None (None => show 48x48 directly via imshow)
ROTATE_CW = True

# Colour scaling
VMAX = 250
USE_LOG_COLORS = True
LOG_VMIN = 1.0  # must be >0 for LogNorm

# Calibration
CALIB_FRAMES = 5

# Debug
PRINT_STATS_EVERY = 0  # e.g. 30; 0 disables


# =========================
# Globals
# =========================
pressure_relief_mode = False
calibration_matrix = np.zeros((FRAME_H, FRAME_W), dtype=np.float32)

_frame_counter = 0
_last_frame_id_ui = None

# "Dropped on-wire" estimate from reader thread (more meaningful than UI-side)
_dropped_frame_estimate = 0
_last_frame_id_wire = None

# Latest frame cache (written by reader thread, read by UI thread)
_latest_mat_u8 = None
_latest_fid = None
_latest_t = 0.0
_lock = threading.Lock()
_cond = threading.Condition(_lock)

# For UI generator to avoid reusing the same frame repeatedly
_last_consumed_fid = None
_last_consumed_t = 0.0


# =========================
# Serial setup
# =========================
try:
    ser = serial.Serial(PORT, BAUD, timeout=TIMEOUT_S)
    # Arduino often resets when the port opens:
    time.sleep(2.0)
    ser.reset_input_buffer()
    # Optional: make RX buffer larger on Windows (helps if available).
    try:
        ser.set_buffer_size(rx_size=262144)
    except Exception:
        pass
except serial.SerialException as e:
    raise SystemExit(
        f"Failed to open {PORT}. If you see 'Access is denied', close Arduino Serial Monitor/Plotter, "
        f"VSCode serial tools, other Python scripts, etc.\n\nOriginal error:\n{e}"
    )

print("port open")

# =========================
# Serial frame reader (low-level)
# =========================
def _read_exact(n: int) -> bytes:
    """Read exactly n bytes or return b'' if timeout/short read."""
    data = ser.read(n)
    if len(data) != n:
        return b""
    return data


def read_frame_from_serial():
    """
    Blocking read from serial.
    Returns (matrix_48x48_uint8, frame_id or None) or (None, None) on failure.
    Resyncs on SOF marker (0x00). Payload is expected to NEVER contain 0x00.
    """
    # 1) find SOF
    while True:
        b = ser.read(1)
        if not b:
            return None, None
        if b[0] == SOF:
            break

    # 2) optional frame id
    frame_id = None
    if HAS_FRAME_ID:
        fid = _read_exact(1)
        if not fid:
            return None, None
        frame_id = fid[0]
        if frame_id == 0:
            return None, None

    # 3) payload
    payload = _read_exact(FRAME_N)
    if not payload:
        return None, frame_id

    # Sanity: payload should never contain SOF=0 if protocol is correct.
    if SOF in payload:
        return None, frame_id

    arr = np.frombuffer(payload, dtype=np.uint8)
    mat = arr.reshape(FRAME_H, FRAME_W)
    return mat, frame_id


# =========================
# Background reader thread
# =========================
def _reader_thread():
    global _latest_mat_u8, _latest_fid, _latest_t
    global _dropped_frame_estimate, _last_frame_id_wire

    while True:
        mat_u8, fid = read_frame_from_serial()
        if mat_u8 is None:
            continue

        # Estimate dropped frames on-wire using fid sequence (best-effort)
        if HAS_FRAME_ID and fid is not None and _last_frame_id_wire is not None:
            expected = (_last_frame_id_wire % 255) + 1
            if fid != expected:
                delta = (fid - expected) % 255
                _dropped_frame_estimate += delta
        if HAS_FRAME_ID and fid is not None:
            _last_frame_id_wire = fid

        with _cond:
            _latest_mat_u8 = mat_u8
            _latest_fid = fid
            _latest_t = time.time()
            _cond.notify_all()


threading.Thread(target=_reader_thread, daemon=True).start()


def get_latest_frame(wait: bool = False, timeout: float = 0.5):
    """
    Return (mat_u8, fid, t) for the most recent frame.
    If wait=True, blocks until at least one frame is available or timeout.
    """
    with _cond:
        if wait and _latest_mat_u8 is None:
            _cond.wait(timeout=timeout)
        if _latest_mat_u8 is None:
            return None, None, 0.0
        return _latest_mat_u8.copy(), _latest_fid, _latest_t


# =========================
# Calibration
# =========================
def calibrate_sensors(frames: int = CALIB_FRAMES) -> np.ndarray:
    """
    Average a few NEW frames (float32 matrix baseline).
    Uses the reader thread output (does not read serial directly).
    """
    acc = np.zeros((FRAME_H, FRAME_W), dtype=np.float32)
    got = 0
    last_seen = None

    # Wait until we have at least one frame
    mat_u8, fid, t = get_latest_frame(wait=True, timeout=2.0)
    if mat_u8 is None:
        return acc  # fallback baseline (zeros)

    last_seen = (fid, t)

    while got < frames:
        mat_u8, fid, t = get_latest_frame(wait=True, timeout=2.0)
        if mat_u8 is None:
            continue

        # Only count truly new frames
        if last_seen == (fid, t):
            time.sleep(0.005)
            continue

        last_seen = (fid, t)
        acc += mat_u8.astype(np.float32)
        got += 1

    return acc / float(frames)


# Initialize calibration at start
calibration_matrix = calibrate_sensors()


# =========================
# UI callbacks
# =========================
def pressure_relief(event):
    global pressure_relief_mode
    pressure_relief_mode = not pressure_relief_mode
    bpressure.label.set_text("Pressure Relief ON" if pressure_relief_mode else "Pressure Relief OFF")
    bpressure.ax.figure.canvas.draw_idle()


def calibrate(event):
    global calibration_matrix
    calibration_matrix = calibrate_sensors()
    status_text.set_text("Status: Recalibrated")
    fig.canvas.draw_idle()


# =========================
# Processing (precompute for griddata)
# =========================
_GRID_POINTS = None
_GRID_POINTS_NEW = None
if INTERP_METHOD == "griddata":
    y = np.arange(FRAME_H)
    x = np.arange(FRAME_W)
    _GRID_POINTS = np.array(np.meshgrid(y, x)).T.reshape(-1, 2)

    y_new = np.linspace(0, FRAME_H - 1, UPSCALE)
    x_new = np.linspace(0, FRAME_W - 1, UPSCALE)
    _GRID_POINTS_NEW = np.array(np.meshgrid(y_new, x_new)).T.reshape(-1, 2)


def upscale_matrix(mat48: np.ndarray) -> np.ndarray:
    """
    If INTERP_METHOD is:
      - "zoom":    returns UPSCALE x UPSCALE
      - "griddata":returns UPSCALE x UPSCALE
      - None:      returns mat48 unchanged (48 x 48), relying on imshow interpolation
    """
    if INTERP_METHOD is None:
        return mat48.astype(np.float32)

    if INTERP_METHOD == "zoom":
        zy = UPSCALE / FRAME_H
        zx = UPSCALE / FRAME_W
        return zoom(mat48, (zy, zx), order=1).astype(np.float32)

    # griddata option (slower)
    out = griddata(_GRID_POINTS, mat48.flatten(), _GRID_POINTS_NEW, method="cubic")
    return out.reshape(UPSCALE, UPSCALE).astype(np.float32)


def compute_thirds_stats(display_mat: np.ndarray):
    third = display_mat.shape[0] // 3

    top = display_mat[:third, :]
    mid = display_mat[third:2 * third, :]
    bot = display_mat[2 * third:, :]

    def stats(x):
        return float(np.round(np.mean(x))), float(np.round(np.max(x)))

    return stats(top) + stats(mid) + stats(bot)


def generate_data():
    """
    Pull the latest frame from the reader thread (no serial I/O here),
    apply calibration, optional upscale, rotate for display,
    compute stats, and return everything needed for update().
    """
    global _frame_counter, _last_frame_id_ui
    global _last_consumed_fid, _last_consumed_t

    mat_u8, frame_id, t = get_latest_frame(wait=True, timeout=1.0)
    if mat_u8 is None:
        return None

    # Avoid reprocessing the exact same frame repeatedly
    if (_last_consumed_fid, _last_consumed_t) == (frame_id, t):
        return None
    _last_consumed_fid, _last_consumed_t = frame_id, t

    # UI-side dropped estimate (purely from what UI consumes; less important than on-wire)
    if HAS_FRAME_ID and frame_id is not None and _last_frame_id_ui is not None:
        expected = (_last_frame_id_ui % 255) + 1
        # We don't increment a UI-side counter here; we display the on-wire estimate.
    if HAS_FRAME_ID and frame_id is not None:
        _last_frame_id_ui = frame_id

    # Apply calibration and clamp
    mat = mat_u8.astype(np.float32) - calibration_matrix
    mat[mat < 0] = 0.0

    # Upscale (or not)
    mat_disp = upscale_matrix(mat)

    # Optional rotate to match your physical orientation
    if ROTATE_CW:
        mat_disp = np.rot90(mat_disp, -1)

    mat_disp = np.fliplr(mat_disp)

    top_avg, top_peak, mid_avg, mid_peak, bot_avg, bot_peak = compute_thirds_stats(mat_disp)

    _frame_counter += 1
    if PRINT_STATS_EVERY and (_frame_counter % PRINT_STATS_EVERY == 0):
        print(
            f"frame={_frame_counter} fid={frame_id} "
            f"min={mat_disp.min():.1f} max={mat_disp.max():.1f} "
            f"dropped_onwire_est={_dropped_frame_estimate}"
        )

    return mat_disp, top_avg, mid_avg, bot_avg, top_peak, mid_peak, bot_peak, frame_id


def data_gen():
    while True:
        d = generate_data()
        if d is None:
            continue
        yield d


# =========================
# Matplotlib figure
# =========================
fig, ax = plt.subplots(figsize=(12, 8))
plt.subplots_adjust(bottom=0.2)

# Buttons
axcalib = plt.axes([0.7, 0.05, 0.2, 0.075])
bcalib = Button(axcalib, "Recalibrate")
bcalib.on_clicked(calibrate)

axpressure = plt.axes([0.3, 0.05, 0.25, 0.075])
bpressure = Button(axpressure, "Pressure Relief OFF")
bpressure.on_clicked(pressure_relief)

# Text panel
ax_text = fig.add_axes([0.01, 0.2, 0.22, 0.6])
ax_text.axis("off")

top_text = ax_text.text(0, 0.80, "", transform=ax_text.transAxes)
mid_text = ax_text.text(0, 0.50, "", transform=ax_text.transAxes)
bot_text = ax_text.text(0, 0.20, "", transform=ax_text.transAxes)
status_text = ax_text.text(0, 0.05, "Status: OK", transform=ax_text.transAxes)

# Get initial frame
init = None
while init is None:
    init = generate_data()

data0, top_avg0, mid_avg0, bot_avg0, top_peak0, mid_peak0, bot_peak0, fid0 = init

# Choose display extent based on whether we're upscaling
if INTERP_METHOD is None:
    disp_w, disp_h = FRAME_W, FRAME_H
else:
    disp_w, disp_h = UPSCALE, UPSCALE

# Colour normalisation
if USE_LOG_COLORS:
    norm = LogNorm(vmin=LOG_VMIN, vmax=VMAX)
    display0 = np.clip(data0, 0, None)
    display0[display0 < LOG_VMIN] = LOG_VMIN
else:
    norm = None
    display0 = data0

im = ax.imshow(
    display0,
    origin="lower",
    interpolation="bilinear",  # imshow scaling; if INTERP_METHOD=None this is the main "smoothing"
    norm=norm,
    vmin=None if norm else 0,
    vmax=None if norm else VMAX,
    extent=[0, disp_w, 0, disp_h],
)

ax.set_title("Pressure Map")
cbar = fig.colorbar(im, ax=ax)
cbar.set_label("Pressure (a.u.)")

# Populate initial text
top_text.set_text(f"Top third avg: {top_avg0:.0f}\nTop third peak: {top_peak0:.0f}")
mid_text.set_text(f"Middle third avg: {mid_avg0:.0f}\nMiddle third peak: {mid_peak0:.0f}")
bot_text.set_text(f"Bottom third avg: {bot_avg0:.0f}\nBottom third peak: {bot_peak0:.0f}")
status_text.set_text(f"Status: OK (fid={fid0}, dropped_onwire≈{_dropped_frame_estimate})")


def update(d):
    data, top_avg, mid_avg, bot_avg, top_peak, mid_peak, bot_peak, fid = d

    if USE_LOG_COLORS:
        disp = np.clip(data, 0, None)
        disp[disp < LOG_VMIN] = LOG_VMIN
        im.set_data(disp)
    else:
        im.set_data(data)

    top_text.set_text(f"Top third avg: {top_avg:.0f}\nTop third peak: {top_peak:.0f}")
    mid_text.set_text(f"Middle third avg: {mid_avg:.0f}\nMiddle third peak: {mid_peak:.0f}")
    bot_text.set_text(f"Bottom third avg: {bot_avg:.0f}\nBottom third peak: {bot_peak:.0f}")

    if HAS_FRAME_ID:
        status_text.set_text(f"Status: OK (fid={fid}, dropped_onwire≈{_dropped_frame_estimate})")
    else:
        status_text.set_text("Status: OK")

    return im, top_text, mid_text, bot_text, status_text


def _on_close(event):
    try:
        ser.close()
    except Exception:
        pass


fig.canvas.mpl_connect("close_event", _on_close)

ani = animation.FuncAnimation(fig, update, data_gen, blit=True)
plt.show()

"""
AsphaltAi - Step 1 build
Upload a road photo -> YOLO finds potholes -> save a geotagged report -> see it on a Bengaluru map.

Run with:  streamlit run app.py
"""

import base64
import html
import hashlib
import io
import json
import math
import os
import re
import time
import urllib.parse
import urllib.request
from datetime import datetime
from pathlib import Path

import folium
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw, ImageFont, ImageOps
from sqlalchemy import create_engine, inspect as sql_inspect, text as sql_text
from streamlit_folium import st_folium
from streamlit_geolocation import streamlit_geolocation
from streamlit_searchbox import st_searchbox

# ----------------------------------------------------------------------
# 1. SETTINGS - everything you might want to change lives here
# ----------------------------------------------------------------------
APP_NAME = "AsphaltAi"  # change the project name here; it sets the browser tab and the page heading
st.set_page_config(page_title=APP_NAME, page_icon="🕳️", layout="wide",
                   initial_sidebar_state="expanded")   # the page menu lives in the sidebar

# Everything is stored next to this file, so your saved reports are found again no matter
# which folder you start Streamlit from. (A plain relative path would silently create a new,
# empty database whenever Streamlit is started from a different folder.)
BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "potholeiq.db"                  # SQLite database file (created automatically)
UPLOAD_DIR = BASE_DIR / "data" / "uploads"           # original photos of saved reports
ANNOTATED_DIR = BASE_DIR / "data" / "annotated"      # photos with boxes drawn on them
# Is the Dashboard page shown? True = yes (the statistics, hotspot list and table of reports).
SHOW_DASHBOARD = True

# Are the repair and delete tools on the Dashboard available? This version has no login, so on a
# public website anyone could use them. Set this to False before you put the app online: the
# Dashboard still shows the numbers and tables, but nobody can mark reports repaired or delete them.
SHOW_MANAGE_TOOLS = False
LOCAL_WEIGHTS = BASE_DIR / "models" / "best.pt"      # model file; downloaded here on first run

# Free, public pothole model on Hugging Face (no account or API key needed).
# To try a different model later, change these two lines.
HF_REPO = "Samdutse/pothole-yolov8"
HF_FILE = "best.pt"

# There is no "how sure" cutoff. Every pothole the model finds is shown with its own
# confidence, whether that is 30%, 50% or 100%. Only detections below NOISE_FLOOR are
# ignored, because below about 10% they are almost always random noise. Set it to 0.01
# to see everything the model produces (a clean road may then show several junk boxes).
# Set ONLY_MOST_CONFIDENT = True to keep just the single most confident detection.
NOISE_FLOOR = 0.10
ONLY_MOST_CONFIDENT = False

BENGALURU_CENTER = (12.9716, 77.5946)
BENGALURU_BOUNDS = (12.7, 13.3, 77.3, 77.9)   # south, north, west, east limits for saved reports

# OpenStreetMap's free address lookup (no key) asks every app to identify itself.
# Put your own email or GitHub link in the brackets before you share the project.
NOMINATIM_USER_AGENT = "AsphaltAi-student-project/1.0 zaibasuzain@gmail.com"
POTHOLE_COLOR = "#ffd400"   # every pothole report is drawn as a warning triangle in this one colour
SEVERITY_COLORS = {"Low": "#2e9e4f", "Medium": "#f39c12", "High": "#d62728", "Unclear": "#7f7f7f"}

# Severity rules (explained in estimate_severity). Sizes are the share of the PHOTO a pothole covers.
SURE_ENOUGH = 0.50      # detections at or above this count as confirmed potholes
MODERATE_SHARE = 0.03   # a pothole covering 3% or more of the photo counts as moderate in size
LARGE_SHARE = 0.10      # 10% or more counts as large
MANY_POTHOLES = 4       # this many confirmed potholes in one photo counts as High
IMAGE_SIZE = 640        # model input size: smaller is faster but may miss small potholes

for folder in (UPLOAD_DIR, ANNOTATED_DIR, LOCAL_WEIGHTS.parent):
    folder.mkdir(parents=True, exist_ok=True)

# ----------------------------------------------------------------------
# 2. POPULAR PLACES - well-known Bengaluru places. They are offered as ready choices in the
#    route search boxes, and they still work when the online place search cannot be reached.
# ----------------------------------------------------------------------
POPULAR_PLACES = [
    ("Silk Board Junction", 12.9177, 77.6238),
    ("Hebbal Flyover", 13.0358, 77.597),
    ("Marathahalli Bridge", 12.9591, 77.6974),
    ("KR Puram Hanging Bridge", 13.007, 77.696),
    ("Electronic City Phase 1", 12.8452, 77.6602),
    ("Majestic (KG Road)", 12.9767, 77.5713),
    ("Indiranagar 100 Feet Road", 12.9784, 77.6408),
    ("Koramangala 80 Feet Road", 12.9352, 77.6245),
    ("Jayanagar 4th Block", 12.9308, 77.5838),
    ("Yeshwanthpur Circle", 13.0285, 77.5409),
    ("Whitefield Main Road", 12.9698, 77.75),
    ("Bannerghatta Road", 12.895, 77.599),
    ("HSR Layout Sector 2", 12.9116, 77.6389),
    ("BTM 2nd Stage", 12.9166, 77.6101),
    ("Banashankari Bus Stand", 12.9255, 77.5468),
    ("Malleshwaram 8th Cross", 13.0035, 77.5647),
    ("Rajajinagar Industrial Town", 12.991, 77.552),
    ("Yelahanka New Town", 13.1007, 77.5963),
    ("Sarjapur Road", 12.91, 77.687),
    ("Bellandur Outer Ring Road", 12.9304, 77.6784),
    ("Hennur Main Road", 13.0358, 77.64),
    ("Domlur Flyover", 12.9609, 77.6387),
    ("Basavanagudi Bull Temple Road", 12.9422, 77.575),
    ("JP Nagar 6th Phase", 12.9063, 77.5857),
    ("Peenya Industrial Area", 13.0285, 77.5197),
]


# ----------------------------------------------------------------------
# 3. DATABASE - every report lives in one table called "reports"
#    On your own computer it is a SQLite file next to this script.
#    When a hosted database address is provided (database_url), the same code uses that
#    instead, so the reports survive restarts and redeploys of a hosted app.
# ----------------------------------------------------------------------
def _setting(name):
    """Reads a setting from .streamlit/secrets.toml, or from an environment variable."""
    try:
        value = st.secrets.get(name)
    except Exception:  # noqa: BLE001 - no secrets file is normal on a laptop
        value = None
    return value or os.environ.get(name.upper())


def using_hosted_database():
    return bool(_setting("database_url"))


@st.cache_resource(show_spinner=False)
def get_engine():
    url = _setting("database_url")
    if url:
        url = str(url).strip()
        for prefix in ("postgres://", "postgresql://"):   # many providers give it in this short form
            if url.startswith(prefix):
                url = "postgresql+psycopg2://" + url[len(prefix):]
        return create_engine(url, pool_pre_ping=True, pool_recycle=1800)
    return create_engine(f"sqlite:///{DB_PATH}")


INSERT_REPORT_SQL = """INSERT INTO reports
    (created_at, latitude, longitude, locality, description,
     pothole_count, max_confidence, severity, image_path, annotated_path)
    VALUES (:created_at, :latitude, :longitude, :locality, :description,
            :pothole_count, :max_confidence, :severity, :image_path, :annotated_path)"""


def db_execute(sql, params=None):
    """Run one write statement. Values go in as named parameters, e.g. WHERE id = :id."""
    with get_engine().begin() as conn:
        conn.execute(sql_text(sql), params or {})


def db_read(sql, params=None):
    """Run a SELECT and return the result as a pandas table."""
    with get_engine().connect() as conn:
        return pd.read_sql_query(sql_text(sql), conn, params=params or {})


@st.cache_resource(show_spinner=False)
def _init_db_once():
    """Creates the table if needed (and adds newer columns to an older table). Runs once."""
    engine = get_engine()
    key = "SERIAL PRIMARY KEY" if engine.dialect.name == "postgresql" else "INTEGER PRIMARY KEY AUTOINCREMENT"
    db_execute(
        f"""CREATE TABLE IF NOT EXISTS reports (
               id {key},
               created_at TEXT NOT NULL,
               latitude DOUBLE PRECISION NOT NULL,
               longitude DOUBLE PRECISION NOT NULL,
               locality TEXT,
               description TEXT,
               pothole_count INTEGER NOT NULL,
               max_confidence DOUBLE PRECISION,
               severity TEXT NOT NULL,
               image_path TEXT,
               annotated_path TEXT,
               status TEXT NOT NULL DEFAULT 'Open',
               repaired_at TEXT
           )"""
    )
    # Databases made by older versions of the app do not have the two newest columns yet.
    existing = {column["name"] for column in sql_inspect(engine).get_columns("reports")}
    if "status" not in existing:
        db_execute("ALTER TABLE reports ADD COLUMN status TEXT NOT NULL DEFAULT 'Open'")
    if "repaired_at" not in existing:
        db_execute("ALTER TABLE reports ADD COLUMN repaired_at TEXT")
    return True


def init_db():
    _init_db_once()


# ----------------------------------------------------------------------
# 4. THE AI MODEL
# ----------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading pothole model (first run downloads it)...")
def _load_model():
    """Load YOLO once and keep it in memory. Downloads the weights if missing."""
    from ultralytics import YOLO

    if not LOCAL_WEIGHTS.exists():
        from huggingface_hub import hf_hub_download

        hf_hub_download(repo_id=HF_REPO, filename=HF_FILE, local_dir=str(LOCAL_WEIGHTS.parent))
    model = YOLO(str(LOCAL_WEIGHTS))
    # One practice run now, so the first real photo does not pay the slow start-up cost.
    model.predict(Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE)), imgsz=IMAGE_SIZE, verbose=False)
    return model


def get_model():
    """Returns (model, None) on success or (None, error_text) so the app never crashes."""
    try:
        return _load_model(), None
    except Exception as exc:  # noqa: BLE001 - we want to show any failure nicely
        return None, str(exc)


def draw_detections(image, boxes, confs):
    """Return a copy of the photo with a blue box and the confidence on every detection."""
    picture = image.copy()
    draw = ImageDraw.Draw(picture)
    line = max(2, picture.width // 250)
    size = max(14, picture.width // 40)
    try:
        font = ImageFont.load_default(size=size)
    except TypeError:  # very old Pillow without a font size option
        font = ImageFont.load_default()
    for (x1, y1, x2, y2), conf in zip(boxes, confs):
        draw.rectangle([x1, y1, x2, y2], outline="#1f3fff", width=line)
        draw.text((x1 + 3, max(0, y1 - size - 2)), f"Pothole {conf:.2f}", fill="white",
                  font=font, stroke_width=2, stroke_fill="#1f3fff")
    return picture


def run_detection(model, image, conf):
    """
    Run YOLO on one image. Returns boxes, confidences, a photo with ALL detections drawn,
    time in ms, and a photo with only the confirmed detections (SURE_ENOUGH or more) drawn.
    """
    start = time.perf_counter()
    result = model.predict(image, conf=conf, imgsz=IMAGE_SIZE, verbose=False)[0]
    elapsed_ms = (time.perf_counter() - start) * 1000
    all_confs = result.boxes.conf.tolist()
    if ONLY_MOST_CONFIDENT and len(all_confs) > 1:
        best = max(range(len(all_confs)), key=lambda i: all_confs[i])
        result = result[[best]]           # keep only the detection the model is most sure about
    boxes = result.boxes.xyxy.tolist()    # [x1, y1, x2, y2] for each pothole
    confs = result.boxes.conf.tolist()    # how sure the model is (0 to 1)
    strong = [i for i, c in enumerate(confs) if c >= SURE_ENOUGH]
    annotated_all = draw_detections(image, boxes, confs)
    annotated_strong = draw_detections(image, [boxes[i] for i in strong], [confs[i] for i in strong])
    return boxes, confs, annotated_all, elapsed_ms, annotated_strong


def estimate_severity(boxes, confs, image_w, image_h):
    """
    Rule-based severity estimate. Returns a dict: label, reasons (plain-English list),
    reliability, and how many potholes were confirmed.

    What it uses
      - Size: the share of the PHOTO each pothole covers (a stand-in for real size).
      - Number: how many potholes are in the photo.
    What it deliberately does NOT use
      - Confidence. A pothole the model is 95% sure about can still be small. Confidence
        only decides which detections count (SURE_ENOUGH) and how far to trust the estimate.
      - Depth. A flat photo cannot show how deep a hole is, so depth is never claimed.
    Known limits
      - The same pothole looks bigger in a close-up photo than in a far-away one.
      - Road damage around the pothole (cracks, patches) is not considered yet.

    Rules, using only confirmed detections (confidence at or above SURE_ENOUGH)
      High    : any pothole covers LARGE_SHARE or more of the photo, OR two or more potholes
                are each at least moderate in size, OR there are MANY_POTHOLES or more.
      Medium  : any pothole is at least moderate in size, OR there are two or more potholes.
      Low     : a single small pothole.
      Unclear : nothing reaches SURE_ENOUGH, so a person should look at the photo.
    """
    photo_area = image_w * image_h
    confirmed = [(conf, (x2 - x1) * (y2 - y1) / photo_area)
                 for conf, (x1, y1, x2, y2) in zip(confs, boxes) if conf >= SURE_ENOUGH]

    if not confirmed:
        if not boxes:
            return {"label": "None", "reasons": ["No pothole was detected."],
                    "reliability": "-", "confirmed": 0}
        return {"label": "Unclear",
                "reasons": [f"The model's best detection is only {max(confs):.0%} sure, below the "
                            f"{SURE_ENOUGH:.0%} needed to judge severity. Check the photo yourself."],
                "reliability": "Low", "confirmed": 0}

    shares = [share for _, share in confirmed]
    largest = max(shares)
    count = len(confirmed)
    moderate_or_bigger = sum(1 for share in shares if share >= MODERATE_SHARE)

    reasons = [f"Confirmed potholes (model at least {SURE_ENOUGH:.0%} sure): {count}",
               f"The largest covers {largest:.1%} of the photo"]
    if largest >= LARGE_SHARE or moderate_or_bigger >= 2 or count >= MANY_POTHOLES:
        label = "High"
        if largest >= LARGE_SHARE:
            reasons.append(f"High: the largest pothole covers {LARGE_SHARE:.0%} or more of the photo")
        if moderate_or_bigger >= 2:
            reasons.append("High: two or more potholes are each at least moderate in size")
        if count >= MANY_POTHOLES:
            reasons.append(f"High: there are {MANY_POTHOLES} or more potholes in the photo")
    elif largest >= MODERATE_SHARE or count >= 2:
        label = "Medium"
        if largest >= MODERATE_SHARE:
            reasons.append(f"Medium: the largest pothole covers {MODERATE_SHARE:.0%} or more of the photo")
        if count >= 2:
            reasons.append("Medium: there are two or more potholes")
    else:
        label = "Low"
        reasons.append("Low: a single small pothole")

    weaker = len(boxes) - count
    if weaker:
        reasons.append(f"{weaker} weaker detection(s) below {SURE_ENOUGH:.0%} were not counted")

    reliability = "Good" if min(conf for conf, _ in confirmed) >= 0.60 else "Fair"
    return {"label": label, "reasons": reasons, "reliability": reliability, "confirmed": count}


def read_gps_from_exif(image):
    """Phone cameras can store GPS inside the photo. Returns (lat, lon) or None."""
    try:
        gps = image.getexif().get_ifd(0x8825)  # 0x8825 = the GPS section of EXIF
        if not gps or 2 not in gps or 4 not in gps:
            return None

        def to_degrees(value):
            d, m, s = (float(x) for x in value)
            return d + m / 60 + s / 3600

        lat, lon = to_degrees(gps[2]), to_degrees(gps[4])
        if gps.get(1) == "S":
            lat = -lat
        if gps.get(3) == "W":
            lon = -lon
        return lat, lon
    except Exception:  # noqa: BLE001
        return None


def short_locality_from_address(data):
    """Turn an OpenStreetMap reply into a short place name such as 'Kaveri Nagar'."""
    address = data.get("address", {})
    parts = [address.get("road"), address.get("neighbourhood") or address.get("suburb")]
    parts = [p for p in parts if p]
    if not parts and data.get("display_name"):
        parts = [p.strip() for p in data["display_name"].split(",")[:2]]
    return ", ".join(dict.fromkeys(parts)) or None   # dict.fromkeys drops repeated words


@st.cache_data(show_spinner=False, ttl=86400)
def lookup_locality(lat, lon):
    """
    Ask OpenStreetMap (free, no key) which place these coordinates are in. Only the
    coordinates are sent, never the photo. Returns a short place name, or None if the
    lookup fails (for example when there is no internet).
    """
    query = urllib.parse.urlencode({"format": "jsonv2", "lat": lat, "lon": lon,
                                    "zoom": 16, "addressdetails": 1})
    request = urllib.request.Request(
        f"https://nominatim.openstreetmap.org/reverse?{query}",
        headers={"User-Agent": NOMINATIM_USER_AGENT},
    )
    try:
        with urllib.request.urlopen(request, timeout=6) as response:
            return short_locality_from_address(json.load(response))
    except Exception:  # noqa: BLE001 - a failed lookup must never break the app
        return None


def find_place(text):
    """
    Finds coordinates for a place typed in as text. Looks at the popular places first, then asks
    the free Photon search (OpenStreetMap). Returns (lat, lon) inside Bengaluru, or None.
    """
    wanted = text.strip().lower()
    for name, lat, lon in POPULAR_PLACES:
        if name.lower() == wanted:
            return lat, lon
    try:
        for _label, lat, lon in _photon_search(text.strip()):
            if _inside_bengaluru(lat, lon):
                return lat, lon
    except Exception:  # noqa: BLE001 - a failed lookup must never break the page
        pass
    return None


def save_report(image, annotated, lat, lon, locality, description, confs, boxes, severity):
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    img_path = UPLOAD_DIR / f"{stamp}_original.jpg"
    ann_path = ANNOTATED_DIR / f"{stamp}_annotated.jpg"
    image.save(img_path, quality=90)
    annotated.save(ann_path, quality=90)
    with get_engine().begin() as conn:
        result = conn.execute(sql_text(INSERT_REPORT_SQL + " RETURNING id"), {
            "created_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "latitude": float(lat),
            "longitude": float(lon),
            "locality": locality.strip() or None,
            "description": description.strip() or None,
            "pothole_count": len([c for c in confs if c >= SURE_ENOUGH]) or len(boxes),
            "max_confidence": round(float(max(confs)), 2),
            "severity": severity,
            "image_path": str(img_path),
            "annotated_path": str(ann_path),
        })
        return int(result.scalar())


try:
    # The package's own helper always uses the same widget key ("loc"), which can confuse the
    # browser when two pages show the button. This gives each page its own key.
    from streamlit_geolocation import _streamlit_geolocation
except ImportError:  # noqa: BLE001 - fall back to the package's helper
    _streamlit_geolocation = None


try:
    # Asks the browser for the position by itself, as soon as the page shows (the browser still
    # asks the person to allow it). Optional: without this package only the button is offered.
    from streamlit_js_eval import get_geolocation as _auto_geolocation
except ImportError:  # noqa: BLE001
    _auto_geolocation = None


def fetch_location_automatically(page):
    """Starts the browser's location request without anyone clicking a button, and remembers
    the answer for the visit. Does nothing visible. Returns True once a position is known."""
    if _auto_geolocation is not None:
        result = _auto_geolocation(component_key=f"auto_location_{page}")
        coords = result.get("coords") if isinstance(result, dict) else None
        if coords and coords.get("latitude") is not None and coords.get("longitude") is not None:
            st.session_state["device_location"] = {"latitude": float(coords["latitude"]),
                                                   "longitude": float(coords["longitude"]),
                                                   "accuracy": coords.get("accuracy")}
    return "device_location" in st.session_state


def get_device_location(page):
    """
    Shows the browser's location button and remembers the position for the whole visit, so a
    location fetched on one page is also available on the other page. Returns a dict with
    latitude, longitude and accuracy (metres), or None if no location has been given yet.
    """
    if _streamlit_geolocation is not None:
        here = _streamlit_geolocation(key=f"location_button_{page}", default={
            "latitude": None, "longitude": None, "altitude": None, "accuracy": None,
            "altitudeAccuracy": None, "heading": None, "speed": None})
    else:
        here = streamlit_geolocation()
    if here and here.get("latitude") is not None and here.get("longitude") is not None:
        st.session_state["device_location"] = {"latitude": float(here["latitude"]),
                                               "longitude": float(here["longitude"]),
                                               "accuracy": here.get("accuracy")}
    return st.session_state.get("device_location")


# ----------------------------------------------------------------------
# 5. PAGE: DETECT & REPORT
# ----------------------------------------------------------------------
def page_detect():
    st.header("Detect potholes and file a report")

    model, load_error = get_model()
    if model is None:
        st.error("The pothole model could not be loaded, so detection is unavailable.")
        st.write(
            "Common fixes: check your internet connection (the model downloads on first run), "
            "or download `best.pt` manually from the Hugging Face page of the model and "
            "place it at `models/best.pt`, then refresh this page."
        )
        with st.expander("Technical details"):
            st.code(load_error)
        return

    st.sidebar.caption("Model classes: " + ", ".join(model.names.values()))
    conf = NOISE_FLOOR
    st.sidebar.caption(f"Potholes the model is at least {SURE_ENOUGH:.0%} sure about are drawn "
                       f"and counted. Anything below {NOISE_FLOOR:.0%} is ignored as noise.")

    flash = st.session_state.pop("saved_flash", None)
    if flash:
        st.success(flash)
    version = st.session_state.get("uploader_version", 0)   # changes after every save, which empties the photo box

    source = st.radio("Photo source", ["Upload a photo", "Take a photo with the camera"],
                      horizontal=True, label_visibility="collapsed")
    from_camera = source.startswith("Take")
    device_location = None
    if from_camera:
        st.caption("A camera photo has no location stored in it, so the app asks your browser where "
                   "you are. Choose Allow when it asks.")
        fetch_location_automatically("detect")   # asks as soon as the camera opens, no click needed
        uploaded = st.camera_input("Take a photo of the pothole", key=f"camera_{version}")
        if "device_location" not in st.session_state:
            # The automatic request did not give a position (yet): offer the button under the photo.
            st.caption("Location not found yet. If your browser did not ask for permission, click the "
                       "location button below. If you blocked it earlier, allow location for this site "
                       "with the padlock icon in the address bar, then reload the page.")
            get_device_location("detect")
        here = st.session_state.get("device_location")
        if here:
            device_location = (here["latitude"], here["longitude"], here.get("accuracy"))
    else:
        uploaded = st.file_uploader("Upload a road photo (JPG or PNG)", type=["jpg", "jpeg", "png"],
                                    key=f"upload_{version}")
    if uploaded is None:
        st.info("Take or upload a photo to begin.")
        return

    # Open the image safely - a corrupt file shows a message instead of crashing.
    photo_bytes = uploaded.getvalue()
    try:
        original = Image.open(io.BytesIO(photo_bytes))
        gps = read_gps_from_exif(original)                 # read GPS before any editing
        image = ImageOps.exif_transpose(original).convert("RGB")  # fix phone rotation
    except Exception:  # noqa: BLE001
        st.error("This file could not be read as an image. Please upload a valid JPG or PNG.")
        return

    # Only re-run the AI when the photo or threshold changes (not when you type in a box).
    key = (hashlib.md5(photo_bytes).hexdigest(), conf, IMAGE_SIZE, "v3")
    if st.session_state.get("det_key") != key:
        with st.spinner("Detecting potholes..."):
            st.session_state["det"] = run_detection(model, image, conf)
        st.session_state["det_key"] = key
    boxes, confs, annotated_all, elapsed_ms, annotated_strong = st.session_state["det"]

    severity_info = estimate_severity(boxes, confs, *image.size)
    severity = severity_info["label"]

    # Confirmed = the model is at least SURE_ENOUGH sure. Weaker detections stay in the table.
    strong_count = sum(1 for c in confs if c >= SURE_ENOUGH)
    weaker = len(boxes) - strong_count
    # Only confirmed detections are drawn. If nothing is confirmed, whatever the model did find
    # is drawn so the person can see why it was not sure.
    annotated = annotated_strong if strong_count else annotated_all

    left, right = st.columns(2)
    left.image(image, caption="Original photo")
    right.image(annotated, caption="Detections")

    m1, m2, m3, m4 = st.columns(4)
    low_confidence = bool(confs) and max(confs) < SURE_ENOUGH   # the model is not very sure
    if strong_count:
        m1.metric("Confirmed potholes", strong_count)
    else:
        m1.metric("Possible pothole (unsure)" if boxes else "Potholes detected", len(boxes))
    m2.metric("Highest confidence", f"{max(confs):.0%}" if confs else "-")
    m3.metric("Severity (estimate)", severity)
    m4.metric("Inference time", f"{elapsed_ms:.0f} ms")
    if weaker and strong_count:
        st.caption(f"Plus {weaker} weaker detection(s) below {SURE_ENOUGH:.0%}. They are not drawn "
                   "or counted. They are listed under the technical details.")

    if not boxes:
        st.info("The model did not find any pothole in this photo, so there is nothing to report.")
        return

    photo_area = image.size[0] * image.size[1]
    detections = pd.DataFrame({
        "Pothole": list(range(1, len(boxes) + 1)),
        "Confidence": [f"{c:.0%}" for c in confs],
        "Share of photo": [f"{(x2 - x1) * (y2 - y1) / photo_area:.1%}" for x1, y1, x2, y2 in boxes],
    })
    st.caption("Severity is a rough estimate from the photo: it cannot measure how deep a pothole "
               "is, and a close-up makes any pothole look bigger.")
    with st.expander("Detection details (technical)"):
        st.dataframe(detections, hide_index=True)
        st.caption("Confidence = how sure the AI is that something is a pothole (not how bad it is). "
                   "Share of photo = how much of the picture the detected box covers.")

    if low_confidence:
        st.warning(f"The model is only {max(confs):.0%} sure about this detection. "
                   "Check the photo yourself before saving a report.")

    st.subheader("Save as a report")
    suggested_locality = ""
    if gps:
        st.success(f"Location read from the photo's GPS data: {gps[0]:.5f}, {gps[1]:.5f}")
        suggested_locality = lookup_locality(round(gps[0], 5), round(gps[1], 5)) or ""
        if suggested_locality:
            st.caption("Locality suggested from those coordinates using OpenStreetMap. "
                       "Check it and edit it if needed.")
        else:
            st.caption("Could not look up the locality (this needs an internet connection). "
                       "Please type it in.")
    elif device_location is not None:
        gps = device_location[:2]
        accuracy = device_location[2]
        st.success(f"Location taken from your device: {gps[0]:.5f}, {gps[1]:.5f}"
                   + (f" (accurate to about {accuracy:.0f} m)" if accuracy else ""))
        if accuracy and accuracy > 1000:
            st.caption("This location is only roughly known. Check the coordinates below.")
        suggested_locality = lookup_locality(round(gps[0], 5), round(gps[1], 5)) or ""
    elif from_camera:
        st.caption("No location yet. Allow location access, or type the coordinates or the "
                   "locality below.")
    else:
        st.caption("This photo has no GPS data stored in the file (WhatsApp and screenshots remove it). "
                   "If coordinates are printed on the photo, type them in below. Otherwise "
                   "right-click the spot in Google Maps and copy the coordinates.")
    # With GPS in the photo the boxes are filled in. Without it they start EMPTY, so a report
    # can never be saved at a made-up default location by accident.
    default_lat, default_lon = gps if gps else (None, None)

    st.caption("Fill in the coordinates, the locality, or both. If you give only one, the app finds "
               "the other from OpenStreetMap (this needs an internet connection).")
    with st.form("report_form"):
        lat = st.number_input("Latitude", value=default_lat, step=0.0001,
                              format="%.6f", placeholder="e.g. 12.9177")
        lon = st.number_input("Longitude", value=default_lon, step=0.0001,
                              format="%.6f", placeholder="e.g. 77.6238")
        locality = st.text_input("Locality / road name", value=suggested_locality,
                                 placeholder="e.g. Silk Board Junction")
        description = st.text_area("Description (optional)")
        confirmed_ok = st.checkbox("This is a photo of a road. It does not show faces or number plates.",
                                   key=f"confirm_road_{version}")
        submitted = st.form_submit_button("Save report")

    if submitted:
        locality_text = locality.strip()
        has_lat, has_lon = lat is not None, lon is not None
        problem = None
        if not confirmed_ok:
            problem = ("Please tick the box to confirm the photo shows a road, with no faces or "
                       "number plates, before saving.")
        elif has_lat != has_lon:
            problem = ("Please enter both the latitude and the longitude, or leave both empty and "
                       "type a locality instead.")
        elif not has_lat and not locality_text:
            problem = ("Please enter the coordinates, or the locality / road name, or both. "
                       "The missing one is filled in automatically.")
        elif has_lat:
            if not _inside_bengaluru(lat, lon):
                problem = ("These coordinates are outside Bengaluru, so the report was NOT saved. "
                           "Latitude is the north-south number (about 12.9 in Bengaluru) and "
                           "longitude is the east-west number (about 77.6). Check both, and that "
                           "they are not swapped.")
            elif not locality_text:
                locality_text = lookup_locality(round(lat, 5), round(lon, 5)) or ""
                if not locality_text:
                    problem = ("Could not find the locality for these coordinates (this needs an "
                               "internet connection). Please type the locality in.")
        else:
            match = find_place(locality_text)
            if match is None:
                problem = (f"Could not find \"{locality_text}\" in Bengaluru. Check the spelling, "
                           "or enter the coordinates instead.")
            else:
                lat, lon = match
        if problem:
            st.error(problem)
        else:
            photo_key = (hashlib.md5(photo_bytes).hexdigest(), round(float(lat), 5), round(float(lon), 5))
            saved_before = st.session_state.setdefault("saved_photo_keys", {})
            if photo_key in saved_before:
                st.info(f"This photo is already saved as report #{saved_before[photo_key]} at these "
                        "coordinates, so it was not saved again.")
            else:
                new_id = save_report(image, annotated, lat, lon, locality_text, description,
                                     confs, boxes, severity)
                saved_before[photo_key] = new_id
                st.session_state["uploader_version"] = version + 1
                st.session_state["saved_flash"] = (
                    f"Report #{new_id} saved at {locality_text} ({lat:.5f}, {lon:.5f}). Open the "
                    "Map & routes page to see it on the map.")
                st.rerun()


# ----------------------------------------------------------------------
# 6. PAGE: DASHBOARD
# ----------------------------------------------------------------------
def clean_text(value):
    """Blank database fields can come back as None or NaN; turn both into an empty string."""
    return "" if pd.isna(value) else str(value)


def set_status(report_id, status):
    repaired_at = datetime.now().strftime("%Y-%m-%d %H:%M") if status == "Repaired" else None
    db_execute("UPDATE reports SET status = :status, repaired_at = :repaired_at WHERE id = :id",
               {"status": status, "repaired_at": repaired_at, "id": int(report_id)})


def delete_report(report_id):
    """Removes the report and its saved photos (only files inside the app's own photo folders)."""
    row = db_read("SELECT image_path, annotated_path FROM reports WHERE id = :id", {"id": int(report_id)})
    db_execute("DELETE FROM reports WHERE id = :id", {"id": int(report_id)})
    safe_folders = {UPLOAD_DIR.resolve(), ANNOTATED_DIR.resolve()}
    for column in ("image_path", "annotated_path"):
        path = None if row.empty else row[column].iloc[0]
        if path and not pd.isna(path):
            photo = Path(path).resolve()
            if photo.is_file() and photo.parent in safe_folders:
                photo.unlink()


def page_dashboard():
    if not SHOW_DASHBOARD:
        st.warning("The Dashboard is switched off on this site.")
        return
    st.header("Pothole report statistics")
    flash = st.session_state.pop("flash", None)
    if flash:
        st.success(flash)

    df = db_read("SELECT * FROM reports ORDER BY created_at DESC")
    if df.empty:
        st.info("No reports yet. Save one from the Detect & report page.")
        return

    open_reports = df[df["status"] != "Repaired"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Open reports", len(open_reports))
    c2.metric("Repaired", len(df) - len(open_reports))
    c3.metric("High severity (open)", int((open_reports["severity"] == "High").sum()))
    c4.metric("Potholes detected (open)", int(open_reports["pothole_count"].sum()))
    st.caption("To see open reports on a map, open the Map & routes page. Repaired reports are "
               "left off the map and out of the route scores. Severity is a rough estimate from "
               "the photo and never measures depth.")

    # Hotspots: split the city into ~500 m squares and count open reports in each.
    st.subheader("Areas with repeated reports")
    grid = open_reports.assign(cell_lat=open_reports["latitude"] // 0.005,
                               cell_lon=open_reports["longitude"] // 0.005)
    hotspots = (
        grid.groupby(["cell_lat", "cell_lon"])
        .agg(area=("locality", "first"), reports=("id", "count"), potholes=("pothole_count", "sum"))
        .reset_index()
    )
    hotspots = hotspots[hotspots["reports"] >= 2].sort_values("reports", ascending=False)
    if hotspots.empty:
        st.caption("No area has more than one open report yet.")
    else:
        st.dataframe(hotspots[["area", "reports", "potholes"]], hide_index=True)

    st.subheader("All reports")
    st.dataframe(
        df[["id", "created_at", "locality", "severity", "pothole_count",
            "max_confidence", "status", "repaired_at", "description"]],
        hide_index=True,
    )

    if not SHOW_MANAGE_TOOLS:
        return

    with st.expander("Manage reports: mark one as repaired, or delete it"):
        labels = {int(r.id): f"#{r.id} | {clean_text(r.locality) or 'Unnamed'} | {r.severity} | "
                             f"{r.created_at} | {r.status}" for r in df.itertuples()}
        chosen = st.selectbox("Report", list(labels), format_func=lambda i: labels[i])
        is_repaired = df.loc[df["id"] == chosen, "status"].iloc[0] == "Repaired"
        photo = safe_photo(df.loc[df["id"] == chosen, "annotated_path"].iloc[0])
        if photo is not None:
            st.image(str(photo), caption=f"Report #{chosen}: photo with the AI's boxes", width=360)
        else:
            st.caption("No photo is available for this report.")
        left, right = st.columns(2)
        if is_repaired:
            if left.button("Reopen this report"):
                set_status(chosen, "Open")
                st.session_state["flash"] = f"Report #{chosen} reopened."
                st.rerun()
        elif left.button("Mark as repaired"):
            set_status(chosen, "Repaired")
            st.session_state["flash"] = f"Report #{chosen} marked as repaired."
            st.rerun()
        confirm = right.checkbox("Yes, delete this report for good", key=f"confirm_{chosen}")
        if right.button("Delete report", disabled=not confirm):
            delete_report(chosen)
            st.session_state["flash"] = f"Report #{chosen} deleted."
            st.rerun()


# ----------------------------------------------------------------------
# 6B. PAGE: ROUTES - compare the fastest route with routes that pass fewer reported potholes
# ----------------------------------------------------------------------
OSRM_URL = "https://router.project-osrm.org/route/v1/driving"  # free public server, no key
ROUTE_RADIUS_M = 50             # a report counts as "on the route" if it is within this many metres
FRESHNESS_HALF_LIFE_DAYS = 45   # a report loses half of its weight every 45 days
SEVERITY_WEIGHT = {"Low": 1, "Medium": 2, "High": 3, "Unclear": 1}
# How many minutes of extra travel one "pothole point" is worth when picking the recommended route.
# Example: with 2.0, a route that takes 6 minutes longer is recommended only if it has at least
# 3 fewer pothole points than the fastest one.
MINUTES_PER_POINT = 2.0

# How many different routes to look for, and what counts as "a different route".
MAX_ROUTES = 5            # show at most this many routes
MAX_SLOWER_FACTOR = 1.6   # ignore extra routes that take more than 1.6x the fastest time
SAME_ROUTE_SHARE = 0.85   # two routes are "the same" if this share of one lies near the other
SAME_ROUTE_M = 120        # ...where "near" means within this many metres
# Colours (and the matching emoji square shown in the table) for routes that are neither the
# recommended one (green) nor the fastest one (blue).
OTHER_ROUTE_STYLES = [("#9467bd", "🟪"), ("#8c564b", "🟫"), ("#222222", "⬛"), ("#ff7f0e", "🟧")]
RISK_LOW_BELOW = 1.5      # pothole score under this = "Low" risk
RISK_MEDIUM_BELOW = 3.5   # under this = "Medium"; above = "High"


def distance_to_route_m(lat, lon, route):
    """Shortest distance in metres from a point to a route. route = [(lat, lon), ...]."""
    kx = 111320 * math.cos(math.radians(lat))   # metres per degree of longitude at this latitude
    ky = 110540                                 # metres per degree of latitude
    best = float("inf")
    previous = None
    for route_lat, route_lon in route:
        x, y = (route_lon - lon) * kx, (route_lat - lat) * ky   # the point itself is at (0, 0)
        if previous is not None:
            ax, ay = previous
            dx, dy = x - ax, y - ay
            length2 = dx * dx + dy * dy
            t = 0.0 if length2 == 0 else max(0.0, min(1.0, -(ax * dx + ay * dy) / length2))
            best = min(best, math.hypot(ax + t * dx, ay + t * dy))
        previous = (x, y)
    if best == float("inf") and previous is not None:
        best = math.hypot(*previous)
    return best


def report_weight(severity, confidence, created_at, now):
    """
    How much one saved report counts against a road:
    severity (Low 1, Medium 2, High 3) x model confidence x freshness.
    Freshness halves every FRESHNESS_HALF_LIFE_DAYS, so old reports matter less.
    """
    try:
        age_days = max(0.0, (now - datetime.strptime(created_at, "%Y-%m-%d %H:%M")).total_seconds() / 86400)
    except (TypeError, ValueError):
        age_days = 0.0
    freshness = 0.5 ** (age_days / FRESHNESS_HALF_LIFE_DAYS)
    sure = 0.5 if confidence is None or pd.isna(confidence) else float(confidence)
    return SEVERITY_WEIGHT.get(severity, 1) * sure * freshness


def score_route(route, reports, now=None):
    """Adds up the weight of every saved report near the route. Returns (score, [report ids])."""
    now = now or datetime.now()
    lats = [p[0] for p in route]
    lons = [p[1] for p in route]
    margin = 0.001   # about 110 m: skip reports that are clearly far away, to save time
    score, near_ids = 0.0, []
    for row in reports.itertuples():
        if not (min(lats) - margin <= row.latitude <= max(lats) + margin
                and min(lons) - margin <= row.longitude <= max(lons) + margin):
            continue
        if distance_to_route_m(row.latitude, row.longitude, route) <= ROUTE_RADIUS_M:
            score += report_weight(row.severity, row.max_confidence, row.created_at, now)
            near_ids.append(row.id)
    return score, near_ids


def choose_routes(routes, minutes_per_point):
    """
    Returns the positions of the fastest route, the route with the lowest pothole score,
    and the recommended route: lowest (travel minutes + minutes_per_point x pothole score).
    """
    fastest = min(range(len(routes)), key=lambda i: routes[i]["minutes"])
    smoothest = min(range(len(routes)), key=lambda i: (routes[i]["score"], routes[i]["minutes"]))
    best = min(range(len(routes)),
               key=lambda i: routes[i]["minutes"] + minutes_per_point * routes[i]["score"])
    return fastest, smoothest, best


def parse_osrm_routes(data):
    """Turn an OSRM reply into a list of {minutes, km, coords}, with coords as (lat, lon)."""
    if data.get("code") != "Ok":
        raise ValueError(data.get("message") or data.get("code") or "no route found")
    routes = []
    for item in data.get("routes", []):
        coords = [(lat, lon) for lon, lat in item["geometry"]["coordinates"]]
        routes.append({"minutes": item["duration"] / 60, "km": item["distance"] / 1000,
                       "coords": coords})
    return routes


def _osrm_request(points, alternatives):
    """One call to the OSRM server. points = [(lat, lon), ...]. Returns the parsed routes."""
    coords = ";".join(f"{lon},{lat}" for lat, lon in points)
    query = urllib.parse.urlencode({"alternatives": 3 if alternatives else "false",
                                    "overview": "full", "geometries": "geojson",
                                    "steps": "false"})
    request = urllib.request.Request(
        f"{OSRM_URL}/{coords}?{query}",
        headers={"User-Agent": NOMINATIM_USER_AGENT},
    )
    with urllib.request.urlopen(request, timeout=15) as response:
        return parse_osrm_routes(json.load(response))


def _is_same_route(a, b):
    """True if most of route a runs along route b, so showing both adds nothing."""
    step = max(1, len(a) // 30)
    checked = a[::step]
    near = sum(1 for lat, lon in checked if distance_to_route_m(lat, lon, b) <= SAME_ROUTE_M)
    return near / len(checked) >= SAME_ROUTE_SHARE


def _via_points(start, end):
    """
    Points to the left and right of the straight line from start to end, at two distances.
    Sending the trip through one of them forces OSRM to try a different road.
    """
    mid_lat, mid_lon = (start[0] + end[0]) / 2, (start[1] + end[1]) / 2
    kx = 111320 * math.cos(math.radians(mid_lat))
    ky = 110540
    dx, dy = (end[1] - start[1]) * kx, (end[0] - start[0]) * ky   # the trip as a vector in metres
    length = math.hypot(dx, dy) or 1.0
    px, py = -dy / length, dx / length                            # unit vector at right angles to it
    points = []
    for fraction in (0.2, 0.4):
        for side in (1, -1):
            shift = side * fraction * length
            points.append((mid_lat + py * shift / ky, mid_lon + px * shift / kx))
    return points


@st.cache_data(show_spinner=False, ttl=600)
def _fetch_routes(start_lat, start_lon, end_lat, end_lon):
    """
    Ask OSRM for its alternatives first. If that gives fewer than MAX_ROUTES, also try routes
    through via points beside the straight line, then drop near-duplicates and huge detours.
    """
    start, end = (start_lat, start_lon), (end_lat, end_lon)
    found = _osrm_request([start, end], alternatives=True)   # an error here shows the usual message
    found.sort(key=lambda r: r["minutes"])
    unique = []
    for route in found:
        if not any(_is_same_route(route["coords"], u["coords"]) for u in unique):
            unique.append(route)

    if len(unique) < MAX_ROUTES:
        candidates = []
        for via in _via_points(start, end):
            try:
                candidates += _osrm_request([start, via, end], alternatives=False)
            except Exception:  # noqa: BLE001 - one failed extra route must not break the page
                continue
        fastest_minutes = unique[0]["minutes"] if unique else float("inf")
        candidates.sort(key=lambda r: r["minutes"])
        for route in candidates:
            if len(unique) >= MAX_ROUTES:
                break
            if route["minutes"] > MAX_SLOWER_FACTOR * fastest_minutes:
                continue   # a huge detour is not a useful choice
            if not any(_is_same_route(route["coords"], u["coords"]) for u in unique):
                unique.append(route)
    return unique


DODGE_SPOTS = 2           # how many of the worst reported spots on the fastest route to try to steer around
DODGE_OFFSET_M = 400      # how far to the side of such a spot the detour is aimed
MAX_DODGE_ROUTES = 2      # keep at most this many such detours


@st.cache_data(show_spinner=False, ttl=600)
def _fetch_via_route(start, via, end):
    return _osrm_request([start, via, end], alternatives=False)


def _is_identical(a, b):
    """True if route a follows route b almost exactly (within 30 m nearly everywhere)."""
    step = max(1, len(a) // 30)
    checked = a[::step]
    near = sum(1 for lat, lon in checked if distance_to_route_m(lat, lon, b) <= 30)
    return near / len(checked) >= 0.97


def add_dodge_routes(routes, reports, start, end, now):
    """
    The fastest route may pass a few bad spots. Ask for routes that go round the worst ones
    (through a point to the side of each spot) and keep those that really have a lower pothole
    score. Such a route shares most of its road with the fastest one, so it is judged by its
    score, not by how different it looks. Returns (routes sorted by time, number added).
    """
    fastest = routes[0]
    if fastest["score"] <= 0 or not fastest["near_ids"]:
        return routes, 0
    on_route = reports[reports["id"].isin(fastest["near_ids"])].copy()
    on_route["weight"] = [report_weight(r.severity, r.max_confidence, r.created_at, now)
                          for r in on_route.itertuples()]
    spots = []
    for row in on_route.sort_values("weight", ascending=False).itertuples():
        if all(distance_to_route_m(row.latitude, row.longitude, [spot]) > 200 for spot in spots):
            spots.append((row.latitude, row.longitude))
        if len(spots) >= DODGE_SPOTS:
            break

    coords = fastest["coords"]
    vias = []
    for lat, lon in spots:
        kx, ky = 111320 * math.cos(math.radians(lat)), 110540
        i = min(range(len(coords)),
                key=lambda k: ((coords[k][0] - lat) * ky) ** 2 + ((coords[k][1] - lon) * kx) ** 2)
        before, after = coords[max(0, i - 5)], coords[min(len(coords) - 1, i + 5)]
        dx, dy = (after[1] - before[1]) * kx, (after[0] - before[0]) * ky   # road direction in metres
        length = math.hypot(dx, dy)
        if length == 0:
            continue
        px, py = -dy / length, dx / length                                  # at right angles to the road
        for side in (1, -1):
            vias.append((lat + side * py * DODGE_OFFSET_M / ky, lon + side * px * DODGE_OFFSET_M / kx))

    added = []
    for via in vias:
        try:
            found = _fetch_via_route(tuple(start), via, tuple(end))
        except Exception:  # noqa: BLE001 - a failed detour must not break the page
            continue
        for route in found:
            if route["minutes"] > MAX_SLOWER_FACTOR * fastest["minutes"]:
                continue
            if any(_is_identical(route["coords"], other["coords"]) for other in routes + added):
                continue
            route["score"], route["near_ids"] = score_route(route["coords"], reports, now)
            if route["score"] < fastest["score"]:
                added.append(route)
    added.sort(key=lambda r: r["score"])
    added = added[:MAX_DODGE_ROUTES]
    return sorted(routes + added, key=lambda r: r["minutes"]), len(added)


def risk_label(score):
    """Plain-words version of a pothole score. A rough guide only, not validated."""
    if score < 0.05:
        return "None reported"
    if score < RISK_LOW_BELOW:
        return "Low"
    if score < RISK_MEDIUM_BELOW:
        return "Medium"
    return "High"


def get_routes(start, end):
    """Returns (routes, None) or ([], error text). A failure never breaks the page."""
    try:
        return _fetch_routes(start[0], start[1], end[0], end[1]), None
    except Exception as exc:  # noqa: BLE001
        return [], str(exc)


PHOTON_URL = "https://photon.komoot.io/api/"   # free OpenStreetMap search built for type-as-you-type, no key
MIN_SEARCH_CHARS = 3      # start asking the online search after this many typed characters
MAX_SUGGESTIONS = 8       # online suggestions per search


@st.cache_data(show_spinner=False, ttl=3600)
def _photon_search(text):
    """Returns [(label, lat, lon), ...] for places in Bengaluru that match the typed text."""
    south, north, west, east = BENGALURU_BOUNDS
    query = urllib.parse.urlencode({"q": text, "limit": MAX_SUGGESTIONS, "lang": "en",
                                    "bbox": f"{west},{south},{east},{north}",
                                    "lat": BENGALURU_CENTER[0], "lon": BENGALURU_CENTER[1]})
    request = urllib.request.Request(f"{PHOTON_URL}?{query}",
                                     headers={"User-Agent": NOMINATIM_USER_AGENT})
    with urllib.request.urlopen(request, timeout=5) as response:
        data = json.load(response)
    results = []
    for feature in data.get("features", []):
        lon, lat = feature["geometry"]["coordinates"]
        props = feature.get("properties", {})
        street = props.get("street")
        if props.get("housenumber") and street:
            street = f"{props['housenumber']} {street}"
        parts = [props.get("name") or street, street if props.get("name") else None,
                 props.get("district") or props.get("locality"), props.get("city")]
        label = ", ".join(dict.fromkeys(p for p in parts if p))   # drops empty and repeated parts
        if label:
            results.append((label, lat, lon))
    return results


def _parse_coordinates(text):
    """Understands 'lat, lon' pasted from Google Maps. Returns (lat, lon) inside Bengaluru, or None."""
    match = re.fullmatch(r"\s*(-?\d+(?:\.\d+)?)\s*[,;\s]\s*(-?\d+(?:\.\d+)?)\s*", text)
    if not match:
        return None
    first, second = float(match.group(1)), float(match.group(2))
    south, north, west, east = BENGALURU_BOUNDS
    for lat, lon in ((first, second), (second, first)):   # also accepts the numbers the wrong way round
        if south <= lat <= north and west <= lon <= east:
            return lat, lon
    return None


def search_places(text):
    """
    Called by the search box while the person types. Returns [(label shown, (name, (lat, lon)))].
    Order: pasted coordinates, then the popular places that match, then OpenStreetMap suggestions.
    If the online search fails, the popular places still work.
    """
    text = (text or "").strip()
    if not text:
        return []
    options = []
    coords = _parse_coordinates(text)
    if coords:
        name = f"{coords[0]:.5f}, {coords[1]:.5f}"
        options.append((f"Use coordinates {name}", (name, coords)))
    for name, lat, lon in POPULAR_PLACES:
        if text.lower() in name.lower():
            options.append((f"{name} (popular place)", (name, (lat, lon))))
    if len(text) >= MIN_SEARCH_CHARS:
        found, closest = [], False
        try:
            found = _photon_search(text)
            if not found:
                # Full home addresses (house number, flat name) are rarely in OpenStreetMap.
                # Try again with the first part dropped, so a street or area can still match.
                parts = [p.strip() for p in text.split(",") if p.strip()]
                shorter = [", ".join(parts[i:]) for i in range(1, len(parts))]
                if len(parts) < 2:
                    words = text.split()
                    shorter = [" ".join(words[k:]) for k in range(1, min(3, len(words) - 1) + 1)]
                for attempt in shorter[:3]:
                    if len(attempt) >= MIN_SEARCH_CHARS:
                        found = _photon_search(attempt)
                        if found:
                            closest = True
                            break
        except Exception:  # noqa: BLE001 - suggestions failing must never break the page
            found = []
        shown = {label for label, _ in options}
        for label, lat, lon in found:
            if label not in shown:
                shown.add(label)
                shown_label = f"{label} (closest match)" if closest else label
                options.append((shown_label, (label, (lat, lon))))
    return options


def _with_override(which, box_value):
    """
    The person can press "Use my location as the start" instead of picking a start in the
    search box. That choice stays in force until they pick something different in the box.
    """
    override = st.session_state.get(f"{which}_override")
    if override is not None and box_value == st.session_state.get(f"{which}_override_base"):
        return override
    return box_value


def _inside_bengaluru(lat, lon):
    south, north, west, east = BENGALURU_BOUNDS
    return south <= lat <= north and west <= lon <= east


def safe_photo(path):
    """Returns the saved photo as a Path, only if it is an existing file inside the app's own
    photo folders, otherwise None."""
    if path is None or pd.isna(path) or not str(path).strip():
        return None
    photo = Path(str(path)).resolve()
    if photo.is_file() and photo.parent in {UPLOAD_DIR.resolve(), ANNOTATED_DIR.resolve()}:
        return photo
    return None


@st.cache_data(show_spinner=False, max_entries=500)
def _thumbnail_data_uri(path, modified, width=240):
    """A small copy of a photo, packed into text so it can sit inside a map popup."""
    try:
        with Image.open(path) as img:
            img = ImageOps.exif_transpose(img).convert("RGB")
            img.thumbnail((width, width * 3))
            buffer = io.BytesIO()
            img.save(buffer, format="JPEG", quality=70)
        return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()
    except Exception:  # noqa: BLE001 - a missing or broken photo must never break the map
        return ""


def photo_popup_html(path, width="100%"):
    photo = safe_photo(path)
    if photo is None:
        return ""
    uri = _thumbnail_data_uri(str(photo), photo.stat().st_mtime)
    return (f'<img src="{uri}" alt="Report photo" style="width:{width};border-radius:4px;'
            'margin-top:6px">') if uri else ""


def load_reports():
    return db_read("SELECT id, latitude, longitude, locality, description, pothole_count, severity, "
                   "max_confidence, created_at, image_path, annotated_path FROM reports "
                   "WHERE status != 'Repaired'")


def pothole_icon(big):
    """A warning triangle with an exclamation mark. One colour for every pothole report, so it
    cannot be mistaken for a route line. Reports on a route shown on the map are drawn bigger."""
    size = 34 if big else 22
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24">'
           f'<path d="M12 2 L23 21 H1 Z" fill="{POTHOLE_COLOR}" stroke="#111111" stroke-width="1.8" '
           'stroke-linejoin="round"/><rect x="11" y="8.5" width="2" height="6.5" fill="#111111"/>'
           '<rect x="11" y="16.5" width="2" height="2" fill="#111111"/></svg>')
    return folium.DivIcon(html=svg, icon_size=(size, size), icon_anchor=(size // 2, size // 2),
                          popup_anchor=(0, -size // 2))


def add_report_markers(fmap, reports, on_route_ids=()):
    """
    Draws every saved report as a warning triangle (all the same colour). Reports that lie on
    one of the routes are drawn bigger. Click one for the severity, details and photo.
    """
    on_route_ids = set(on_route_ids)
    ordered = sorted(reports.itertuples(), key=lambda row: row.id in on_route_ids)   # on-route on top
    for row in ordered:
        place = html.escape(clean_text(row.locality)) or "Unnamed location"
        note = html.escape(clean_text(row.description))
        on_route = row.id in on_route_ids
        popup_html = (f"<b>{place}</b><br>Severity: {row.severity}<br>Potholes: {row.pothole_count}"
                      f"<br>Reported: {row.created_at}<br>{note}"
                      + ("<br><b>On a route shown here</b>" if on_route else "")
                      + photo_popup_html(getattr(row, "annotated_path", None)))
        photo = getattr(row, "annotated_path", None)
        hover = folium.Tooltip(f"<b>{place}</b> - {row.severity}"
                               + (("<br>" + photo_popup_html(photo, "200px"))
                                  if safe_photo(photo) is not None else ""))
        folium.Marker(location=(row.latitude, row.longitude), icon=pothole_icon(on_route),
                      tooltip=hover, popup=folium.Popup(popup_html, max_width=280)).add_to(fmap)


def page_routes():
    # Shown when a box is empty and clicked: the popular places. Typing gives live suggestions.
    default_options = [(name, (name, (lat, lon))) for name, lat, lon in POPULAR_PLACES]
    left, right = st.columns(2)
    with left:
        start_choice = st_searchbox(search_places, label="From",
                                    placeholder="Start typing a place in Bengaluru...",
                                    default_options=default_options, debounce=250,
                                    key="route_from")
    with right:
        end_choice = st_searchbox(search_places, label="To",
                                  placeholder="Start typing a destination...",
                                  default_options=default_options, debounce=250,
                                  key="route_to")
    # Your own location: the browser asks permission, and the position never leaves your
    # computer until a route is requested (then only the two coordinates go to the OSRM server).
    here = get_device_location("map")
    my_pos = (here["latitude"], here["longitude"]) if here else None
    if my_pos is None:
        st.caption("To use your current location as the start, click the location button above "
                   "and give access to your location.")
    elif not _inside_bengaluru(*my_pos):
        st.warning(f"Your location ({my_pos[0]:.4f}, {my_pos[1]:.4f}) is outside Bengaluru, and "
                   "this app only plans routes inside Bengaluru. Pick places from the search boxes.")
    else:
        accuracy = here.get("accuracy")
        if accuracy and accuracy > 1000:
            st.caption("This location is only roughly known (a laptop without GPS often gives "
                       "the area of your internet connection). Use it with care, or search instead.")
        here_name = f"My location ({my_pos[0]:.5f}, {my_pos[1]:.5f})"
        if st.button(f"Use my location as the start ({my_pos[0]:.4f}, {my_pos[1]:.4f})"):
            st.session_state["from_override"] = (here_name, my_pos)
            st.session_state["from_override_base"] = start_choice
            st.toast("Start set to your current location.")

    start_choice = _with_override("from", start_choice)
    if st.button("Find routes", type="primary"):
        if start_choice is None or end_choice is None:
            st.error("Please pick both places from the suggestion lists, or use your location, first.")
        elif start_choice[1] == end_choice[1]:
            st.error("The start and the destination are the same place.")
        else:
            st.session_state["route_request"] = (start_choice, end_choice)

    if "route_request" not in st.session_state:   # nothing searched yet
        st.info("Choose a start and a destination above (or use your location as the start), "
                "then click Find routes. Until then, the map shows every saved pothole report.")
        reports = load_reports()
        overview = folium.Map(location=BENGALURU_CENTER, zoom_start=11, tiles="OpenStreetMap")
        add_report_markers(overview, reports)
        st_folium(overview, height=520, use_container_width=True, returned_objects=[])
        return

    (start_name, start_pos), (end_name, end_pos) = st.session_state["route_request"]
    with st.spinner("Looking for routes (this can take a few seconds the first time)..."):
        routes, error = get_routes(start_pos, end_pos)
    if error:
        st.error("Could not get routes from the free OSRM server. It needs an internet "
                 "connection and can be busy. Try again in a minute.")
        with st.expander("Technical details"):
            st.code(error)
        return
    if not routes:
        st.warning("No route was found between these two places.")
        return

    reports = load_reports()
    now = datetime.now()
    routes.sort(key=lambda r: r["minutes"])
    for route in routes:
        route["score"], route["near_ids"] = score_route(route["coords"], reports, now)
    with st.spinner("Checking for detours around the worst reported spots..."):
        routes, dodge_count = add_dodge_routes(routes, reports, start_pos, end_pos, now)
    fastest, smoothest, best = choose_routes(routes, MINUTES_PER_POINT)
    names = [f"Route {chr(65 + i)}" for i in range(len(routes))]

    if len(routes) == 1:
        st.info("Only one sensible route was found for this pair, so there is nothing to compare. "
                "Try two places that are farther apart.")

    # One colour per route, used in the table and on the map
    styles, spare = {}, 0
    for i in range(len(routes)):
        if i == best:
            styles[i] = ("#2e9e4f", "🟩")
        elif i == fastest:
            styles[i] = ("#1f77b4", "🟦")
        else:
            styles[i] = OTHER_ROUTE_STYLES[spare % len(OTHER_ROUTE_STYLES)]
            spare += 1

    table = []
    for i, route in enumerate(routes):
        notes = [label for label, chosen in (("Fastest", fastest), ("Lowest pothole score", smoothest),
                                             ("Recommended", best)) if chosen == i]
        table.append({"Route": f"{styles[i][1]} {names[i]}", "Time (min)": round(route["minutes"]),
                      "Distance (km)": round(route["km"], 1),
                      "Pothole reports on route": len(route["near_ids"]),
                      "Pothole risk": risk_label(route["score"]),
                      "Score (lower is better)": round(route["score"], 1),
                      "Notes": ", ".join(notes)})
    st.dataframe(pd.DataFrame(table), hide_index=True)
    # Map. Routes that share a road would hide each other, so the lines are drawn with
    # different thicknesses: shared stretches show as coloured stripes, and the thinnest line
    # on top is the recommended route. You can also choose which routes to show.
    shown = list(range(len(routes)))
    all_points = [point for i in shown for point in routes[i]["coords"]]
    route_map = folium.Map(location=BENGALURU_CENTER, zoom_start=11, tiles="OpenStreetMap")
    route_map.fit_bounds([[min(p[0] for p in all_points), min(p[1] for p in all_points)],
                          [max(p[0] for p in all_points), max(p[1] for p in all_points)]])
    others = sorted((i for i in shown if i != best), key=lambda i: -routes[i]["minutes"])
    for k, i in enumerate(others + ([best] if best in shown else [])):
        weight = 5 if i == best else 6 + int(1.5 * (len(others) - 1 - k))
        folium.PolyLine(routes[i]["coords"], color=styles[i][0], weight=weight, opacity=0.9,
                        tooltip=f"{names[i]}: {routes[i]['minutes']:.0f} min, "
                                f"pothole score {routes[i]['score']:.1f}").add_to(route_map)
    on_route_ids = {report_id for i in shown for report_id in routes[i]["near_ids"]}
    add_report_markers(route_map, reports, on_route_ids)
    folium.Marker(start_pos, tooltip=f"Start: {start_name}", icon=folium.Icon(color="green")).add_to(route_map)
    folium.Marker(end_pos, tooltip=f"Destination: {end_name}", icon=folium.Icon(color="red")).add_to(route_map)
    st_folium(route_map, height=520, use_container_width=True, returned_objects=[])

# ----------------------------------------------------------------------
# 7. MAIN - runs every time the page loads or you click something
# ----------------------------------------------------------------------
init_db()

st.title(f"🕳️ {APP_NAME}")
st.caption("Smoother routes for Bengaluru, built on AI pothole detection and citizen reports")

pages = ["Detect & report", "Map & routes"] + (["Dashboard"] if SHOW_DASHBOARD else [])
page = st.sidebar.radio("Go to", pages)

if page == "Detect & report":
    page_detect()
elif page == "Map & routes":
    page_routes()
else:
    page_dashboard()
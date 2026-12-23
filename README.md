# AsphaltAi

Smoother routes for Bengaluru, built on AI pothole detection and citizen reports.

People upload or capture a photo of a pothole, a pretrained YOLOv8 model finds it, and the report (location, count, severity estimate and photo) is saved. All reports show on an interactive map, and a route page compares the fastest route with routes that pass fewer reported potholes.

> **Status:** working prototype. The detection model is pretrained, not trained by me. Evaluation on a full labeled test set is still in progress, so **no accuracy figures are claimed yet**.

**Live demo:** _add the link here after deploying_

![Detect and report](docs/detect.png)
![Map and routes](docs/map.png)
![Dashboard](docs/dashboard.png)

## What it does

### Detect & report
- Upload a JPG or PNG, or take a photo with the camera
- Draws a box and a confidence score on every pothole the model is at least 50% sure about. Weaker detections (10 to 49%) are not drawn or counted, and anything under 10% is ignored as noise
- **Rule-based severity estimate:** Low, Medium, High, or Unclear (see "How severity works")
- Location comes from the photo's GPS data, or from the browser (camera photos), or is typed in. If only coordinates or only a locality is given, the other is found from OpenStreetMap
- A report is refused if it has no location, if the location is outside Bengaluru, if the same photo was already saved at the same place in the visit, or if the person has not ticked the box confirming the photo shows a road with no faces or number plates

### Map & routes
- Every open report is a warning triangle. Click one for its details and photo
- Search for places as you type (OpenStreetMap), paste coordinates from Google Maps, or use your current location as the start
- Finds the fastest route, alternatives, and detours around the worst reported spots, scores each one, and recommends a route (see "How routes are scored")
- The app says "fewest reported potholes", never "pothole-free": it only knows about potholes people have reported

### Dashboard
- Counts of open and repaired reports, high-severity reports, and areas with repeated reports
- A table of all reports
- Tools to mark a report repaired or delete it (can be switched off, see "Settings")

### Evaluation script
`evaluate.py` compares the model with boxes a human drew on test photos and reports precision, recall, F1, AP50, how reliable the confidence numbers are, results per photo type (rain, dark, multiple potholes, none), and speed at different image sizes. It can also save review pictures and draft label files.

## Tech stack

Python, Streamlit, Ultralytics YOLOv8 (PyTorch, CPU), SQLAlchemy (SQLite locally, PostgreSQL when hosted), Folium on OpenStreetMap, Pillow, pandas. Free services: OSRM (routing), Photon (place search), Nominatim (address lookup).

## Run it locally (Windows)

Python 3.10 to 3.12 is recommended, because PyTorch can lag behind the newest Python versions.

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

On first use of the Detect page, the app downloads a free pretrained pothole model from Hugging Face (`Samdutse/pothole-yolov8`). No account or key is needed. If the download fails, download `best.pt` from that model's page and place it at `models/best.pt`.

## Settings

Near the top of `app.py`:

| Setting | Meaning |
|---|---|
| `SHOW_DASHBOARD` | Shows the Dashboard page |
| `SHOW_MANAGE_TOOLS` | Shows the repair and delete tools on the Dashboard. There is no login, so **set this to `False` on any public deployment** |
| `SURE_ENOUGH` | Confidence needed for a detection to count (default 0.50) |
| `NOISE_FLOOR` | Detections below this are ignored (default 0.10) |
| `IMAGE_SIZE` | Size the photo is resized to before detection (default 640) |

To store reports in a hosted PostgreSQL database instead of a local file, add `database_url = "postgresql://..."` to `.streamlit/secrets.toml` (never commit that file).

## How severity works

Only confirmed detections (confidence 50% or more) are used, and only two things: how much of the photo each pothole covers, and how many potholes there are.

| Level | When |
|---|---|
| High | One pothole covers 10% or more of the photo, or two or more each cover 3% or more, or there are four or more |
| Medium | One pothole covers 3% or more, or there are two or more |
| Low | A single small pothole |
| Unclear | Nothing reached 50% confidence, so a person should check the photo |

Confidence is deliberately not part of severity: a pothole the model is sure about can still be small. The thresholds (3%, 10%, 4 potholes) are starting values and have **not** been validated against human ratings.

## How routes are scored

For each route, every saved report within 50 m adds `severity weight (Low 1, Medium 2, High 3) x model confidence x freshness`. Freshness halves every 45 days. The recommended route has the lowest `travel minutes + 2 x pothole score`.

## Evaluating the model

```
python evaluate.py --selftest        check the maths without any photos
python evaluate.py                   run the evaluation
python evaluate.py --draft-labels    let the model draft labels for a human to correct
```

Test photos go in `test_data/images` and YOLO-format labels in `test_data/labels`. Name photos with their type first, for example `rain_01.jpg`.

### Results

Not final yet. To be filled in only after the full test:

| Photos | Real potholes | AP50 | Precision / recall at cutoff [x] | Image size |
|---|---|---|---|---|
| [N] | [N] | [value] | [value] | 640 |

## Known limitations

- **The model is pretrained, not trained by me.** My own work is the app, the severity rules, the routing and the evaluation.
- **Locations are self-reported.** Anyone can type any coordinates, and photo GPS can be edited. The app rejects locations outside Bengaluru but cannot prove where a photo was taken.
- **Severity comes from how large the pothole looks in the photo.** A close-up makes any pothole look bigger. A flat photo cannot show depth, so depth is never claimed.
- **The model can mistake patched or repaired road for a pothole.**
- **Routing is limited to what the free OSRM server returns:** car routing, typical travel times, no live traffic, light use only. Roads with no reports look smooth.
- **Photos saved on a free host may disappear** when the host restarts, because they are stored on its disk. Reports themselves are kept in the database.
- **There is no login.** Anyone can submit a report.
- **The model only knows potholes.** It has no "this is not a road" option, so a photo of something else, such as a face, can be flagged as a pothole.
- **No automatic privacy checks.** The app asks people to confirm that a photo shows a road with no faces or number plates, but it cannot check this itself. Please do not upload photos of people or number plates.

## Credits and licenses

- Detection: [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) (AGPL-3.0) with pretrained weights from Hugging Face (`Samdutse/pothole-yolov8`). Check that model page for its license and training data.
- Map data and tiles: OpenStreetMap contributors. Place search: Photon. Address lookup: Nominatim. Routing: OSRM.

## Project structure

```
app.py             the Streamlit app (pages, detection, database, routes)
evaluate.py        evaluation script
requirements.txt   Python packages
packages.txt       system library needed on Streamlit Community Cloud
docs/              screenshots used in this README
```
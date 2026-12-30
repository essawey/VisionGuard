# VisionGuard AI: Product

Upload a photo of a circuit board and get a decision: **PASS**, **FAIL** or **REFER** (a person must check it).

## Quick Start

1. **Install the packages:**
   ```bash
   cd product
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
2. **Download the team's models:**
   ```bash
   python get_models.py
   ```
   The files come from fixed commits on the `aya` and `menna` branches. No merge is needed.
3. **Start the API:**
   ```bash
   python app.py
   ```
4. **Start the dashboard in a second terminal:**
   ```bash
   source .venv/bin/activate
   streamlit run dashboard.py
   ```

With Docker, do step 2 and then run `docker-compose up --build`.
If a port is in use, choose other ports: `API_PORT=8010 DASHBOARD_PORT=8510 docker-compose up --build`.

| Service | Address | Description |
| :--- | :--- | :--- |
| **Dashboard** | `http://localhost:8501` | Inspect, History and Monitor pages |
| **API** | `http://localhost:8000/docs` | All API requests, with a test page |

## How it works

```
 board photo
      |
      v
 input checks (format, size, light)
      |
      +--> detector v2.0 (Aya) --> score --> PASS / FAIL / REFER
      |
      +--> U-Net (Menna) --> red outline, does not decide
      |
      v
 SQLite record + report --> human review
```

| File | What it does |
| :--- | :--- |
| `app.py` | API |
| `dashboard.py` | Web pages |
| `inspector.py` | Loads the models and inspects one photo |
| `database.py` | Saves inspections and reviews |
| `report.py` | Makes the HTML report |
| `get_models.py` | Downloads the team's models and checks them |
| `config.py` | Settings |
| `test_app.py` | Tests, run with `pytest` |

## Limits

- Only for the VisA `pcb1` board. The app does not know if a photo shows another product.
- v2.0 is not reliable on dark and bright photos, so the app sends them to a person. The light limits come from the
  validation photos and are only for this camera setup.
- The red outline is approximate. The U-Net did not touch 3 of the 21 test defects.
- There is no login, so use it only on your own computer.

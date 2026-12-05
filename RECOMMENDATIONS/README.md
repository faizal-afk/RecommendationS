# Music Recommendation

## Run locally (Windows)

1. Install Python 3.
2. Open a terminal in this folder.
3. Create and activate a virtual environment:

```bash
python -m venv .venv
.venv\Scripts\activate
```

4. Install dependencies:

```bash
pip install -r requirements.txt
```

5. Start the app:

```bash
python app.py
```

6. Open http://127.0.0.1:5000/ in your browser.

## Render

Build command: `pip install -r requirements.txt`

Start command: `gunicorn app:app`

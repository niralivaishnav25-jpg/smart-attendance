# SmartAttendance.AI

Face recognition attendance system: Flask + OpenCV (LBPH) + SQLite.

## Run it

```
python -m venv venv
venv\Scripts\activate          # Windows   (Mac/Linux: source venv/bin/activate)
pip install -r requirements.txt
python app.py
```

Open http://localhost:5000 (use `localhost`, browsers block the camera on other plain-http addresses).

Default login: `admin` / `admin123`. Change it before real use:

```
set ADMIN_USERNAME=teacher        # Mac/Linux: export ADMIN_USERNAME=teacher
set ADMIN_PASSWORD=a-strong-password
```

## How to use

1. Log in at **Admin Login**.
2. **Students** > add a student > the camera page opens and saves 20 face photos, then trains the model.
3. Open the **Kiosk** (`/attendance`), press Start camera. Recognised students are marked present once per day.
4. **Dashboard** shows today's counts. **Reports** shows any date, lets you fix attendance by hand, and exports CSV.

## Notes

- Data lives in the `data/` folder (database, face photos, trained model). Delete it to start fresh.
- If the wrong people get recognised, lower `CONFIDENCE_LIMIT` (default 70); if real students are not recognised, raise it. Set it as an environment variable.
- Do not install both `opencv-python` and `opencv-contrib-python`; this app needs the contrib one.
- For production use a proper server (e.g. waitress or gunicorn) behind HTTPS, not `python app.py`.

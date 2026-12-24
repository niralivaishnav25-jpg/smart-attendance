/* SmartAttendance.AI - camera, kiosk and face capture */

function csrfToken() {
    return document.querySelector('meta[name="csrf-token"]').content;
}

async function postJSON(url, body) {
    let data = {};
    let res;
    try {
        res = await fetch(url, {
            method: "POST",
            headers: { "Content-Type": "application/json", "X-CSRFToken": csrfToken() },
            body: JSON.stringify(body || {}),
        });
    } catch (err) {
        return { ok: false, http: 0, error: "Cannot reach the server. Is the app still running?" };
    }
    try { data = await res.json(); } catch (err) { /* not JSON */ }
    if (!res.ok && !data.error) data.error = "Request failed (" + res.status + ").";
    data.ok = res.ok;
    data.http = res.status;
    return data;
}

function cameraErrorMessage(err) {
    if (err && err.name === "NotAllowedError") return "Camera permission denied. Allow camera access in your browser and try again.";
    if (err && err.name === "NotFoundError") return "No camera was found on this device.";
    if (err && err.name === "NotReadableError") return "The camera is being used by another app.";
    return (err && err.message) || "The camera could not be started.";
}

class Camera {
    constructor(video) {
        this.video = video;
        this.stream = null;
        this.canvas = document.createElement("canvas");
    }

    get running() { return this.stream !== null; }

    async start() {
        if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
            throw new Error("This browser cannot use the camera here. Open the site at http://localhost:5000 or over HTTPS.");
        }
        this.stream = await navigator.mediaDevices.getUserMedia({
            video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" },
            audio: false,
        });
        this.video.srcObject = this.stream;
        await this.video.play();
    }

    stop() {
        if (this.stream) this.stream.getTracks().forEach((t) => t.stop());
        this.stream = null;
        this.video.srcObject = null;
    }

    /** Current video frame as a JPEG data URL, or null if the video is not ready. */
    frame(maxWidth) {
        const w = this.video.videoWidth;
        const h = this.video.videoHeight;
        if (!w || !h) return null;
        const scale = Math.min(1, (maxWidth || 480) / w);
        this.canvas.width = Math.round(w * scale);
        this.canvas.height = Math.round(h * scale);
        this.canvas.getContext("2d").drawImage(this.video, 0, 0, this.canvas.width, this.canvas.height);
        return this.canvas.toDataURL("image/jpeg", 0.85);
    }
}

/* ------------------------------------------------------------------ */
/* Kiosk: scan the camera every 1.5 s and mark attendance             */
/* ------------------------------------------------------------------ */
function initKiosk() {
    const cam = new Camera(document.getElementById("camera"));
    const statusEl = document.getElementById("status");
    const logEl = document.getElementById("log");
    const startBtn = document.getElementById("startBtn");
    const stopBtn = document.getElementById("stopBtn");
    const seen = new Set();
    let timer = null;
    let busy = false;

    function setStatus(text, kind) {
        statusEl.textContent = text;
        statusEl.className = "status " + (kind || "");
    }

    function addToLog(name, rollNo, time) {
        const empty = logEl.querySelector(".empty");
        if (empty) empty.remove();
        const li = document.createElement("li");
        const strong = document.createElement("strong");
        strong.textContent = name;
        const meta = document.createElement("span");
        meta.className = "meta";
        meta.textContent = "Roll no " + rollNo + " at " + time;
        li.append(strong, meta);
        logEl.prepend(li);
    }

    function stop(message) {
        clearInterval(timer);
        timer = null;
        cam.stop();
        startBtn.disabled = false;
        stopBtn.disabled = true;
        setStatus(message || "Camera stopped.");
    }

    async function scan() {
        if (busy || !cam.running) return;
        const image = cam.frame(480);
        if (!image) return;
        busy = true;
        const data = await postJSON("/api/recognize", { image: image });
        busy = false;
        if (!cam.running) return;

        if (data.error) {
            // 409 = nothing trained, 503 = OpenCV missing: scanning cannot work, so stop.
            if (data.http === 409 || data.http === 503) stop(data.error);
            else setStatus(data.error, "bad");
            return;
        }
        if (!data.faces) {
            setStatus("Looking for a face. Face the camera in good light.");
            return;
        }
        for (const r of data.results) {
            if (r.status === "marked") {
                seen.add(r.roll_no);
                addToLog(r.name, r.roll_no, r.time);
                setStatus("Attendance marked: " + r.name + " (" + r.roll_no + ")", "ok");
            } else if (r.status === "already") {
                if (!seen.has(r.roll_no)) {
                    seen.add(r.roll_no);
                    addToLog(r.name, r.roll_no, r.time);
                }
                setStatus(r.name + " is already marked present today.", "ok");
            } else {
                setStatus("Face not recognised. Move closer, or ask an admin to register you.", "warn");
            }
        }
    }

    startBtn.addEventListener("click", async () => {
        startBtn.disabled = true;
        setStatus("Starting camera...");
        try {
            await cam.start();
        } catch (err) {
            startBtn.disabled = false;
            setStatus(cameraErrorMessage(err), "bad");
            return;
        }
        stopBtn.disabled = false;
        setStatus("Looking for a face. Face the camera in good light.");
        timer = setInterval(scan, 1500);
    });

    stopBtn.addEventListener("click", () => stop("Camera stopped."));
    window.addEventListener("beforeunload", () => cam.stop());
}

/* ------------------------------------------------------------------ */
/* Capture: save face photos for one student, then train the model    */
/* ------------------------------------------------------------------ */
function initCapture(studentId, startCount, target) {
    const cam = new Camera(document.getElementById("camera"));
    const statusEl = document.getElementById("status");
    const countEl = document.getElementById("count");
    const bar = document.getElementById("bar");
    const startBtn = document.getElementById("startBtn");
    const stopBtn = document.getElementById("stopBtn");
    let count = startCount;
    let timer = null;
    let busy = false;

    function setStatus(text, kind) {
        statusEl.textContent = text;
        statusEl.className = "status " + (kind || "");
    }

    function render() {
        bar.style.width = Math.min(100, Math.round((count / target) * 100)) + "%";
        countEl.textContent = count + " of " + target + " photos saved.";
    }

    function halt() {
        clearInterval(timer);
        timer = null;
        cam.stop();
        startBtn.disabled = false;
        stopBtn.disabled = true;
    }

    async function finish() {
        halt();
        setStatus("Training the recognition model...");
        const res = await postJSON("/api/train");
        if (res.error) setStatus(res.error, "bad");
        else setStatus("Done. " + res.samples + " face photos trained. This student can now use the kiosk.", "ok");
    }

    async function snap() {
        if (busy || !cam.running) return;
        const image = cam.frame(480);
        if (!image) return;
        busy = true;
        const res = await postJSON("/api/students/" + studentId + "/samples", { image: image });
        busy = false;
        if (!cam.running) return;

        if (res.error) {
            halt();
            setStatus(res.error, "bad");
            return;
        }
        if (res.saved) {
            count = res.count;
            render();
            setStatus("Photo " + count + " saved. Turn your head slightly.", "ok");
            if (count >= target) finish();
        } else if (res.reason === "no_face") {
            setStatus("No face found. Look at the camera in good light.", "warn");
        } else if (res.reason === "many_faces") {
            setStatus("More than one face in view. Only the student should be visible.", "warn");
        } else if (res.reason === "full") {
            finish();
        }
    }

    startBtn.addEventListener("click", async () => {
        startBtn.disabled = true;
        setStatus("Starting camera...");
        try {
            await cam.start();
        } catch (err) {
            startBtn.disabled = false;
            setStatus(cameraErrorMessage(err), "bad");
            return;
        }
        stopBtn.disabled = false;
        setStatus("Look at the camera.");
        timer = setInterval(snap, 500);
    });

    stopBtn.addEventListener("click", () => {
        halt();
        setStatus("Stopped. Press Start capturing to continue.");
        if (count > startCount) postJSON("/api/train");
    });

    window.addEventListener("beforeunload", () => cam.stop());
    render();
}

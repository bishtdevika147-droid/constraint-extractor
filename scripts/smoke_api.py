import json
import urllib.error
import urllib.request

BASE = "http://127.0.0.1:8124"


def post(path, payload):
    req = urllib.request.Request(
        BASE + path, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"}, method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.status, json.loads(r.read())


def get(path):
    with urllib.request.urlopen(BASE + path, timeout=60) as r:
        return r.status, json.loads(r.read())


print("health", get("/health"))

status, body = post("/say", {
    "session_id": "u1",
    "message": "Third year student in Gurgaon. I want LLM agent work with Python. I would never take a sales role.",
})
print("turn1", status, "constraints:", [c["value"] for c in body["profile"]["constraints"]])

status, body = post("/say", {
    "session_id": "u1",
    "message": "Actually remote is fine too, and I know Docker.",
})
print("turn2", status, "constraints:", [c["value"] for c in body["profile"]["constraints"]])
print("skills:", body["profile"]["skills"])
print("usage:", body["usage"])

status, snap = get("/session/u1")
print("snapshot turns:", len(snap["turns"]))

try:
    get("/session/nope")
except urllib.error.HTTPError as e:
    print("404 ok:", e.code)

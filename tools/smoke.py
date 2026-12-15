"""Exercise the real running app on localhost, without dependencies."""
import argparse
import json
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def fetch(base, path, body=None):
    data = None if body is None else json.dumps(body).encode("utf-8")
    req = Request(base + path, data=data, headers={"Content-Type": "application/json"} if data else {})
    try:
        with urlopen(req, timeout=5) as r:
            return r.status, r.read()
    except HTTPError as exc:
        return exc.code, exc.read()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", default=8000, type=int)
    args = ap.parse_args()
    base = f"http://127.0.0.1:{args.port}"
    assert fetch(base, "/")[0] == 200
    assert json.loads(fetch(base, "/health")[1])["status"] == "ok"
    for name, expected in [("low-score", "not_flagged"), ("high-score", "flag_for_review")]:
        status, data = fetch(base, "/api/examples/" + name)
        assert status == 200, data
        status, prediction = fetch(base, "/api/predict", json.loads(data))
        assert status == 200, prediction
        assert json.loads(prediction)["decision"] == expected, prediction
        print(f"{name}: {expected}")
    status, body = fetch(base, "/api/predict", {"Time": 61000})
    assert status == 400 and "Missing:" in json.loads(body)["error"], body
    print("Health, browser page, two predictions, and invalid request verified over HTTP.")


if __name__ == "__main__":
    main()

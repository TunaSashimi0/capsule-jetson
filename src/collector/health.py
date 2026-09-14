"""Docker readiness check for the camera-only collection service."""
import json
import urllib.request


def main():
    try:
        with urllib.request.urlopen("http://127.0.0.1:8001/api/status", timeout=3) as response:
            payload = json.load(response)
        cameras = payload.get("cameras", [])
        return 0 if len(cameras) == 2 and all(c.get("ready") is True for c in cameras) else 1
    except (OSError, ValueError, TypeError, AttributeError):
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

"""Quick test: fetch one snapshot and save it as test_frame.jpg"""
import requests
from requests.auth import HTTPDigestAuth
import numpy as np
import cv2

IP   = "14.195.110.18"
USER = "admin"
PASS = "Roca@2023"
CH   = 1   # Canteen

url  = f"http://{IP}/ISAPI/Streaming/channels/{CH * 100 + 1}/picture"
print(f"Fetching: {url}")

resp = requests.get(url, auth=HTTPDigestAuth(USER, PASS), timeout=8)
print(f"Status : {resp.status_code}")
print(f"Content: {resp.headers.get('Content-Type')}  ({len(resp.content)} bytes)")

if resp.status_code == 200:
    arr   = np.frombuffer(resp.content, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is not None:
        cv2.imwrite("test_frame.jpg", frame)
        print(f"Saved  : test_frame.jpg  ({frame.shape[1]}x{frame.shape[0]})")
        print("SUCCESS — snapshot is working!")
    else:
        print("ERROR: Could not decode image")
else:
    print(f"ERROR: {resp.text[:200]}")

"""
Run this script to diagnose NVR connectivity.
Usage: python3 diagnose.py
"""
import requests
from requests.auth import HTTPDigestAuth, HTTPBasicAuth
import urllib3
urllib3.disable_warnings()

NVR1_IP   = "14.195.110.18"
NVR1_USER = "admin"
NVR1_PASS = "Roca@2023"

NVR2_IP   = "103.154.239.110"
NVR2_USER = "admin"
NVR2_PASS = "roca@123"

TIMEOUT = 8

def test(label, url, auth):
    try:
        r = requests.get(url, auth=auth, timeout=TIMEOUT, verify=False, stream=True)
        ct = r.headers.get("Content-Type", "")
        size = len(r.content[:2000])
        print(f"  [{r.status_code}] {label}")
        print(f"       Content-Type: {ct}  |  bytes received: {size}")
        return r.status_code == 200
    except Exception as e:
        print(f"  [ERR] {label}")
        print(f"       {e}")
        return False

def run_nvr(name, ip, user, password):
    print(f"\n{'='*60}")
    print(f"  NVR: {name}  ({ip})")
    print(f"{'='*60}")

    digest = HTTPDigestAuth(user, password)
    basic  = HTTPBasicAuth(user, password)

    # 1. Web UI reachable?
    print("\n[1] Web UI")
    test("HTTP root", f"http://{ip}/", digest)

    # 2. ISAPI snapshot — digest auth
    print("\n[2] ISAPI Snapshot (Digest Auth) — channel 1")
    ok = test("ch1 /ISAPI/Streaming/channels/101/picture",
              f"http://{ip}/ISAPI/Streaming/channels/101/picture", digest)
    if not ok:
        test("ch1 /ISAPI/Streaming/channels/1/picture",
             f"http://{ip}/ISAPI/Streaming/channels/1/picture", digest)

    # 3. ISAPI snapshot — basic auth
    print("\n[3] ISAPI Snapshot (Basic Auth) — channel 1")
    test("ch1 basic auth",
         f"http://{ip}/ISAPI/Streaming/channels/101/picture", basic)

    # 4. CGI snapshot (older Hikvision)
    print("\n[4] CGI Snapshot (older Hikvision)")
    test("/cgi-bin/snapshot.cgi?channel=0",
         f"http://{ip}/cgi-bin/snapshot.cgi?channel=0", digest)
    test("/cgi-bin/snapshot.cgi?channel=1",
         f"http://{ip}/cgi-bin/snapshot.cgi?channel=1", digest)

    # 5. ONVIF snapshot
    print("\n[5] ONVIF-style snapshot")
    test("/onvif/snapshot?channel=1",
         f"http://{ip}/onvif/snapshot?channel=1", digest)

    # 6. RTSP port check
    print("\n[6] RTSP port 554 TCP check")
    import socket
    try:
        s = socket.create_connection((ip, 554), timeout=4)
        s.close()
        print(f"  [OPEN] port 554 is reachable!")
    except Exception as e:
        print(f"  [CLOSED] port 554 not reachable: {e}")

    # 7. Other common ports
    print("\n[7] Other ports")
    for port in [80, 8080, 8000, 443, 7001]:
        try:
            s = socket.create_connection((ip, port), timeout=3)
            s.close()
            print(f"  [OPEN]   port {port}")
        except:
            print(f"  [closed] port {port}")

run_nvr("NVR 1", NVR1_IP, NVR1_USER, NVR1_PASS)
run_nvr("NVR 2", NVR2_IP, NVR2_USER, NVR2_PASS)

print("\n\nDone. Share the output above so we can fix the issue.\n")

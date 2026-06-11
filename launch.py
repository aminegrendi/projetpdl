"""
launch.py — Ouvre le dashboard et démarre l'API
Commande : python launch.py
"""
import os, sys, time, threading, webbrowser
import http.server, socketserver
from pathlib import Path

ROOT = Path(__file__).parent
PORT = 8080

def serve():
    os.chdir(ROOT)
    handler = http.server.SimpleHTTPRequestHandler
    handler.log_message = lambda *a: None
    with socketserver.TCPServer(("", PORT), handler) as s:
        s.serve_forever()

def open_browser():
    time.sleep(1.0)
    url = f"http://localhost:{PORT}/index.html"
    print(f"\n  ✅  Dashboard → {url}\n")
    webbrowser.open(url)

if __name__ == "__main__":
    print("=" * 50)
    print("  PriceIntel — Démarrage")
    print(f"  http://localhost:{PORT}/index.html")
    print("  Ctrl+C pour quitter")
    print("=" * 50)
    threading.Thread(target=serve, daemon=True).start()
    threading.Thread(target=open_browser, daemon=True).start()
    try:
        import uvicorn
        uvicorn.run("api.app:app", host="0.0.0.0", port=8000, reload=False)
    except ImportError:
        print("  (uvicorn non installé — dashboard OK sans API)")
        try:
            while True: time.sleep(1)
        except KeyboardInterrupt:
            print("\n  Arrêt.")

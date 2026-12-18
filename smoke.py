"""Verify that the local demo opens directly."""

import requests
import app

ui = app.build()
_, url, _ = ui.launch(server_name="127.0.0.1", prevent_thread_lock=True, quiet=True)
try:
    response = requests.get(url + "config", timeout=10)
    response.raise_for_status()
    assert response.json()["components"]
    print("Local dashboard ready")
finally:
    ui.close()

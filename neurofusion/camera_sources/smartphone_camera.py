"""Android / iOS phone used as an RTSP camera.

A phone behaves like any RTSP source; this class exists so that the camera
type is explicit in the UI and logs, and so phone-specific troubleshooting
advice is shown when the connection fails.
"""
from __future__ import annotations

from .rtsp_camera import RTSPCamera


class SmartphoneCamera(RTSPCamera):
    connection_hint = (
        "Make sure the phone and this computer are on the same Wi-Fi network, the "
        "camera app's RTSP server is running, and the IP address, port and path "
        "match the URL shown in the app."
    )

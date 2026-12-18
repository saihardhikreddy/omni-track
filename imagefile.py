"""Reading and saving images for the static scan in app.py.

cv2.imread and cv2.imwrite go through the C runtime's narrow-character file API on Windows,
so a path with characters outside the system code page (a folder named "Stadyum_İzmir" or
"స్టేడియం", or most OneDrive folders under a non-English user name) reads as "could not read
the image" even though the file is there. Reading the bytes with numpy and decoding them in
memory works for any path.
"""

import os
import re
from urllib.parse import unquote, urlsplit

import cv2
import numpy as np


def clean_dropped_path(text, windows=None):
    """The path as typed or dragged into the terminal: surrounding spaces and quotes removed,
    and the "& " that PowerShell puts in front of a dragged-in quoted path.

    On macOS and Linux a dragged-in path comes unquoted with its spaces and brackets escaped
    ("/Users/me/My\\ Photos/crowd\\ (1).jpg"); those backslashes are removed too, or the file
    was "not found". Windows paths keep their backslashes: there they separate folders.

    A typed "~/Pictures/crowd.jpg" has its "~" expanded to the home folder, as a shell would;
    numpy reads paths literally, so it used to look for a folder named "~".

    A file:// URL (what a path copied from a file manager or a browser's address bar looks
    like: "file:///home/me/My%20Photos/crowd.jpg") is turned back into a plain path."""
    windows = os.name == "nt" if windows is None else windows
    text = text.strip()
    if text.startswith("& "):
        text = text[2:].lstrip()
    quoted = text[:1] in ("'", '"')
    text = text.strip(" \"'")
    if text[:7].lower() == "file://":
        return _path_from_file_url(text, windows)
    if not windows and not quoted:
        text = re.sub(r"\\(.)", r"\1", text)
    if text.startswith("~"):
        text = os.path.expanduser(text)
    return text


def _path_from_file_url(url, windows):
    parts = urlsplit(url)
    path = unquote(parts.path)
    if windows:
        if re.match(r"/[A-Za-z]:", path):      # file:///C:/Photos/a.jpg
            path = path[1:]
        path = path.replace("/", "\\")
        if parts.netloc and parts.netloc.lower() != "localhost":
            path = "\\\\" + parts.netloc + path  # file://server/share/a.jpg
    elif parts.netloc and parts.netloc.lower() != "localhost":
        path = "//" + parts.netloc + path
    return path


def read_image(path):
    """The image at path as a BGR array, or None when the file is missing or not an image."""
    try:
        data = np.fromfile(path, dtype=np.uint8)
    except OSError:
        return None
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def to_rgb(image):
    """The BGR array read_image gives, in the RGB order SAHI expects of a numpy image.

    SAHI takes an HxWx3 array as RGB and flips it to BGR for YOLO itself, so handing it
    OpenCV's BGR directly ran the static scan on an image with red and blue swapped."""
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def write_image(path, image):
    """Save image to path in the format its extension names. Returns False if that failed.

    An extension OpenCV has no encoder for (".txt", ".heic", a typo) made cv2.imencode raise
    cv2.error instead of returning False, so the caller's "could not save" branch never ran."""
    ext = os.path.splitext(str(path))[1] or ".jpg"
    try:
        ok, encoded = cv2.imencode(ext, image)
    except cv2.error:
        return False
    if not ok:
        return False
    try:
        encoded.tofile(path)
    except OSError:
        return False
    return True

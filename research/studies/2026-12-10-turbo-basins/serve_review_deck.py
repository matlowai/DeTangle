#!/usr/bin/env python3
"""Threaded local HTTP server with HTTP Range (206 Partial Content) support for Review Deck MP4 seeking."""
from __future__ import annotations

import argparse
import os
import re
from functools import partial
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

from moss_turbo_pipe import env_path

RANGE_RE = re.compile(r"bytes=(\d*)-(\d*)")


class RangeRequestHandler(SimpleHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def send_head(self):
        path = self.translate_path(self.path)
        if os.path.isdir(path) or not os.path.exists(path):
            return super().send_head()
        range_hdr = self.headers.get("Range")
        ctype = self.guess_type(path)
        try:
            f = open(path, "rb")
        except OSError:
            self.send_error(HTTPStatus.NOT_FOUND, "File not found")
            return None
        try:
            fs = os.fstat(f.fileno())
            size = fs.st_size
            if range_hdr:
                m = RANGE_RE.match(range_hdr.strip())
                if m:
                    s_str, e_str = m.groups()
                    if s_str:
                        start = int(s_str)
                        end = int(e_str) if e_str else size - 1
                    else:
                        suffix = int(e_str) if e_str else 0
                        start = max(0, size - suffix)
                        end = size - 1
                    end = min(end, size - 1)
                    if start > end or start >= size:
                        f.close()
                        self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                        self.send_header("Content-Range", f"bytes */{size}")
                        self.end_headers()
                        return None
                    length = end - start + 1
                    self.send_response(HTTPStatus.PARTIAL_CONTENT)
                    self.send_header("Content-Type", ctype)
                    self.send_header("Accept-Ranges", "bytes")
                    self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                    self.send_header("Content-Length", str(length))
                    self.send_header("Last-Modified", self.date_time_string(fs.st_mtime))
                    self.end_headers()
                    f.seek(start)
                    self._range_remaining = length
                    return f

            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", ctype)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(size))
            self.send_header("Last-Modified", self.date_time_string(fs.st_mtime))
            self.end_headers()
            self._range_remaining = None
            return f
        except Exception:
            f.close()
            raise

    def copyfile(self, source, outputfile):
        rem = getattr(self, "_range_remaining", None)
        if rem is None:
            return super().copyfile(source, outputfile)
        bufsize = 64 * 1024
        while rem > 0:
            chunk = source.read(min(bufsize, rem))
            if not chunk:
                break
            try:
                outputfile.write(chunk)
            except BrokenPipeError:
                break
            rem -= len(chunk)

    def log_message(self, format, *args):
        return


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bind", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8780)
    ap.add_argument("--directory", default="")
    args = ap.parse_args()
    root = args.directory or str(env_path("DETANGLE_TURBO_OUT"))
    handler = partial(RangeRequestHandler, directory=root)
    httpd = ThreadingHTTPServer((args.bind, args.port), handler)
    print(f"Serving {root} on http://{args.bind}:{args.port} (HTTP Range 206 enabled)", flush=True)
    httpd.serve_forever()


if __name__ == "__main__":
    main()

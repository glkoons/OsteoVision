#!/usr/bin/env python3
"""Fail if a container image carries secrets. Run before any push.

Usage::

    python3 scan_image_secrets.py <image[:tag] | image@digest | image ID> [allow-list]

Exit 0: clean. Exit 1: a secret was found (do not push). Exit 2: tooling
error (the scan is not valid; do not push).

What it reads: ``docker save`` of the image. The layers are taken from the
saved ``manifest.json`` (never by globbing blobs) and each layer is read as a
tar stream (see below for empty and unreadable layers). Every layer is scanned on its own, because a file deleted in a later
layer still ships in the earlier one. The image config (ENV, labels, and the
build history with its ``created_by`` lines) is scanned too.

Checks, in every layer:

1. Key and credential files by name: SSH host keys (/etc/ssh/ssh_host_*), any
   file under a .ssh folder, id_rsa / id_dsa / id_ecdsa / id_ed25519, key
   stores (*.p12, *.pfx, *.jks, *.keystore, *.kdbx, *.der, *.key, *.ppk), and
   credential files (.netrc, .git-credentials, .pypirc, .npmrc, .env,
   .pgpass, .my.cnf, rclone.conf, .docker/config.json, enroot .credentials,
   .aws/credentials, .kube/config, .config/gh/hosts.yml, gcloud
   credentials.json and application_default_credentials.json), pip.conf or
   pip.ini holding a password, token, or user:password@ URL, and .git
   folders.
2. Private key blocks in file contents: a ``-----BEGIN ... PRIVATE KEY-----``
   or ``PGP PRIVATE KEY BLOCK`` marker with key material, that is a run of 64
   or more base64 characters in the 4,000 bytes after it once whitespace,
   quotes, commas, plus signs, and literal ``\\n`` and ``\\r`` are removed;
   PuTTY key files. A marker without key material (library code that parses
   keys, documentation, file-type databases) is listed as a note, every one,
   and does not fail.
3. Token patterns, as whole words: GitHub (ghp_, gho_, ghu_, ghs_, ghr_,
   github_pat_), GitLab (glpat-), Docker Hub (dckr_pat_), Hugging Face (hf_),
   PyPI (pypi-), npm (npm_), Google API (AIza), AWS access keys (AKIA, ASIA),
   Slack (xox[abprs]-).
4. Password hashes in /etc/shadow (any $-hash, locked or not).

Exceptions: a hit in a file that is byte-identical to what its package
shipped is listed, not failed. "Byte-identical" is checked against the
package records found in the image itself: dpkg ``*.md5sums``, pip
``*.dist-info/RECORD`` (sha256), and conda ``conda-meta/*.json`` (sha256, and
sha256_in_prefix for a file conda rewrote at install) and
``pkgs/*/info/paths.json`` (sha256). A file with no matching record fails,
whatever its path, unless a person lists its exact sha256 and path in an
allow-list file given as the second argument (one ``<sha256> <path>`` per
line; the file ships with the build log). Shadow hashes, .git folders, SSH
host keys, .ssh contents, and credential files always fail.

A layer that reads cleanly with no entries (an empty WORKDIR layer, for
example) passes. A layer that is missing, cannot be opened, fails while being
read, or is zstd-compressed is a tooling error.

Known limit: archives inside the image (.whl, .zip, .tar.gz, .conda, .jar)
are not opened. Keep package caches and downloaded archives out of images.
"""
from __future__ import annotations

import base64
import csv
import hashlib
import io
import json
import os
import posixpath
import re
import subprocess
import sys
import tarfile
import tempfile

CHUNK = 64 * 1024 * 1024
OVERLAP = 64 * 1024

MARKER = re.compile(rb"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY(?: BLOCK)?-----")
B64RUN = re.compile(rb"[A-Za-z0-9/=]{64,}")
STRIP = re.compile(rb"[\s\"',+]")
PUTTY = re.compile(rb"PuTTY-User-Key-File-[23]: ")
TOKEN = re.compile(
    rb"(?<![A-Za-z0-9_])(?:"
    rb"gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,}|glpat-[A-Za-z0-9_-]{20,}|"
    rb"dckr_pat_[A-Za-z0-9_-]{20,}|hf_[A-Za-z0-9]{30,}|pypi-[A-Za-z0-9_-]{50,}|"
    rb"npm_[A-Za-z0-9]{36}|AIza[0-9A-Za-z_-]{35}|(?:AKIA|ASIA)[0-9A-Z]{16}|"
    rb"xox[abprs]-[A-Za-z0-9-]{10,}"
    rb")(?![A-Za-z0-9_])")
PIP_SECRET = re.compile(rb"(?i)(password|token)\s*=|://[^/\s:@]+:[^/\s@]+@")
ENV_SECRET = re.compile(r"(?i)(PASSWORD|PASSWD|SECRET|TOKEN|API_?KEY|ACCESS_?KEY|PRIVATE_?KEY)")

ALWAYS_FAIL_NAMES = re.compile(
    r"(^|/)etc/ssh/ssh_host_[^/]*$|(^|/)\.ssh/.+|(^|/)(\.netrc|\.git-credentials|\.pypirc|\.npmrc|"
    r"\.pgpass|\.my\.cnf|rclone\.conf|application_default_credentials\.json)$|"
    r"(^|/)\.docker/config\.json$|(^|/)enroot/\.credentials$|(^|/)\.aws/credentials$|"
    r"(^|/)\.kube/config$|(^|/)\.config/gh/hosts\.yml$|(^|/)\.config/gcloud/.*credentials.*\.json$")
KEYFILE_NAMES = re.compile(
    r"(^|/)(id_rsa|id_dsa|id_ecdsa|id_ed25519)$|\.(p12|pfx|jks|keystore|kdbx|der|key|ppk)$|(^|/)\.env$",
    re.I)
PIP_CONF = re.compile(r"(^|/)pip\.(conf|ini)$")


class ToolError(Exception):
    pass


def norm(name: str) -> str:
    while name.startswith("./"):
        name = name[2:]
    name = name.lstrip("/")
    return posixpath.normpath(name) if name else name


def layer_tar(outer: tarfile.TarFile, name: str) -> tarfile.TarFile:
    try:
        f = outer.extractfile(name)
    except KeyError:
        raise ToolError(f"layer {name} named in manifest.json is not in the saved image")
    if f is None:
        raise ToolError(f"layer {name} is not a regular file in the saved image")
    head = f.read(4)
    f.seek(0)
    if head == b"\x28\xb5\x2f\xfd":
        raise ToolError(f"layer {name} is zstd-compressed; this scanner cannot read it")
    try:
        return tarfile.open(fileobj=f, mode="r:*")
    except tarfile.TarError as e:
        raise ToolError(f"layer {name} could not be read: {e}")


def collect_records(outer, layers):
    """Package records from all layers: path -> set of (algo, digest)."""
    rec: dict[str, set] = {}

    def add(path, algo, digest):
        rec.setdefault(norm(path), set()).add((algo, digest))

    for lname in layers:
        lt = layer_tar(outer, lname)
        for m in lt:
            if not m.isfile():
                continue
            n = norm(m.name)
            try:
                if n.startswith("var/lib/dpkg/info/") and n.endswith(".md5sums"):
                    for line in lt.extractfile(m).read().decode("utf-8", "replace").splitlines():
                        if "  " in line:
                            digest, path = line.split("  ", 1)
                            add(path, "md5", digest.strip())
                elif n.endswith(".dist-info/RECORD"):
                    base = posixpath.dirname(posixpath.dirname(n))
                    text = lt.extractfile(m).read().decode("utf-8", "replace")
                    for row in csv.reader(io.StringIO(text)):
                        if len(row) >= 2 and row[1].startswith("sha256="):
                            b = row[1][7:]
                            digest = base64.urlsafe_b64decode(b + "=" * (-len(b) % 4)).hex()
                            add(posixpath.join(base, row[0]), "sha256", digest)
                elif "/conda-meta/" in "/" + n and n.endswith(".json"):
                    prefix = n.split("conda-meta/")[0].rstrip("/")
                    d = json.loads(lt.extractfile(m).read())
                    for p in (d.get("paths_data") or {}).get("paths", []):
                        # sha256 is the file as packaged; sha256_in_prefix is the
                        # installed file after conda wrote the install prefix in.
                        for key in ("sha256", "sha256_in_prefix"):
                            if p.get(key):
                                add(posixpath.join(prefix, p["_path"]), "sha256", p[key])
                elif re.search(r"(^|/)pkgs/[^/]+/info/paths\.json$", n):
                    pkgdir = n[: -len("/info/paths.json")]
                    d = json.loads(lt.extractfile(m).read())
                    for p in d.get("paths", []):
                        if p.get("sha256"):
                            add(posixpath.join(pkgdir, p["_path"]), "sha256", p["sha256"])
            except (ValueError, KeyError, json.JSONDecodeError, UnicodeError):
                continue
    return rec


def stock(rec, path, md5, sha) -> bool:
    for algo, digest in rec.get(path, ()):
        if (algo == "md5" and digest == md5) or (algo == "sha256" and digest == sha):
            return True
    return False


def scan_bytes(data: bytes):
    """Return (key_with_material, marker_only, putty, token) flags for one buffer."""
    key = marker = False
    for m in MARKER.finditer(data):
        window = data[m.end(): m.end() + 4000]
        stop = min([i for i in (window.find(b"-----END"), window.find(b"-----BEGIN")) if i >= 0] or [len(window)])
        body = STRIP.sub(b"", window[:stop].replace(b"\\n", b"").replace(b"\\r", b""))
        if B64RUN.search(body):
            key = True
        else:
            marker = True
    putty = bool(PUTTY.search(data)) and b"Private-Lines:" in data
    tok = bool(TOKEN.search(data))
    return key, marker, putty, tok


def scan_member(f, size):
    md5, sha = hashlib.md5(), hashlib.sha256()
    flags = [False, False, False, False]
    tail = b""
    head = b""
    while True:
        chunk = f.read(CHUNK)
        if not chunk:
            break
        md5.update(chunk)
        sha.update(chunk)
        if not head:
            head = chunk[:65536]
        buf = tail + chunk
        for i, v in enumerate(scan_bytes(buf)):
            flags[i] = flags[i] or v
        tail = buf[-OVERLAP:]
    return flags, md5.hexdigest(), sha.hexdigest(), head


def main(argv) -> int:
    if len(argv) not in (2, 3):
        print(__doc__.split("\n\n")[1], file=sys.stderr)
        return 2
    img = argv[1]
    allowed = set()
    if len(argv) == 3:
        with open(argv[2], encoding="utf-8") as fh:
            for line in fh:
                line = line.split("#", 1)[0].strip()
                if line:
                    digest, path = line.split(None, 1)
                    allowed.add((digest.lower(), norm(path)))
        print(f"    allow-list {argv[2]}: {len(allowed)} entr{'y' if len(allowed) == 1 else 'ies'}")
    work = tempfile.mkdtemp(prefix="ov_secretscan.", dir=os.environ.get("TMPDIR", "/tmp"))
    tar_path = os.path.join(work, "img.tar")
    print(f">>> secret scan: {img}")
    fail = False
    try:
        r = subprocess.run(["docker", "save", img, "-o", tar_path])
        if r.returncode != 0:
            raise ToolError("docker save failed")
        outer = tarfile.open(tar_path, "r:")
        try:
            manifest = json.load(outer.extractfile("manifest.json"))
        except (KeyError, json.JSONDecodeError) as e:
            raise ToolError(f"no readable manifest.json in the saved image: {e}")
        if len(manifest) != 1:
            raise ToolError(f"expected one image in manifest.json, found {len(manifest)}")
        layers = manifest[0]["Layers"]
        if not layers:
            raise ToolError("manifest.json lists no layers")

        # image config: ENV, labels, history
        cfg_raw = outer.extractfile(manifest[0]["Config"]).read()
        cfg = json.loads(cfg_raw)
        k, mk, pu, tk = scan_bytes(cfg_raw)
        if k or pu or tk:
            print("FAIL config: private key or token pattern in the image config or build history")
            fail = True
        if mk:
            print("FAIL config: private key marker in the image config or build history")
            fail = True
        for e in (cfg.get("config") or {}).get("Env") or []:
            name, _, val = e.partition("=")
            if ENV_SECRET.search(name) and val.strip():
                print(f"FAIL config: ENV {name} has a value (not printed)")
                fail = True
        # build arguments recorded in the history, e.g. "|1 PASSWORD=... /bin/sh -c ..."
        for h in cfg.get("history") or []:
            for name, val in re.findall(r"(?<![A-Za-z0-9_])([A-Za-z_][A-Za-z0-9_]*)=(\S+)", h.get("created_by") or ""):
                if ENV_SECRET.search(name) and val.strip("'\"") not in ("", "$" + name):
                    print(f"FAIL config: build history sets {name} (value not printed)")
                    fail = True

        rec = collect_records(outer, layers)
        print(f"    package records: {sum(len(v) for v in rec.values())} file hashes")

        for n, lname in enumerate(layers, 1):
            lt = layer_tar(outer, lname)
            entries = files = 0
            shadow = None
            for m in lt:
                entries += 1
                p = norm(m.name)
                base = posixpath.basename(p)
                if base.startswith(".wh."):
                    continue
                if m.isdir():
                    if base == ".git":
                        print(f"FAIL layer {n}: .git folder /{p}")
                        fail = True
                    continue
                if not m.isfile():
                    continue
                files += 1
                if ALWAYS_FAIL_NAMES.search(p) and not p.endswith(".pub"):
                    print(f"FAIL layer {n}: secret-bearing path /{p}")
                    fail = True
                f = lt.extractfile(m)
                (key, marker, putty, tok), md5, sha, head = scan_member(f, m.size)
                is_stock = stock(rec, p, md5, sha)
                if p == "etc/shadow":
                    shadow = head.decode("utf-8", "replace")
                if PIP_CONF.search(p) and PIP_SECRET.search(head):
                    print(f"FAIL layer {n}: pip configuration with a password or token /{p}")
                    fail = True
                problems = []
                if KEYFILE_NAMES.search(p) and not p.endswith(".pub"):
                    problems.append("key store or key file by name")
                if key:
                    problems.append("PRIVATE KEY block with key material")
                if putty:
                    problems.append("PuTTY private key")
                if marker and not key:
                    print(f"    note (layer {n}): key marker without key material: /{p}")
                if tok:
                    problems.append("token-like string (value not printed)")
                for what in problems:
                    if is_stock:
                        print(f"    (unmodified package file, layer {n}) {what}: /{p}")
                    elif (sha, p) in allowed:
                        print(f"    (listed by a person in the allow-list, layer {n}) {what}: /{p}")
                    else:
                        print(f"FAIL layer {n}: {what}: /{p}")
                        fail = True
            if entries == 0:
                print(f"    layer {n}/{len(layers)}: empty layer (read cleanly, no entries)")
                continue
            if shadow is not None:
                hashed = [l.split(":")[0] for l in shadow.splitlines() if l.count(":") >= 2 and "$" in l.split(":")[1]]
                if hashed:
                    print(f"FAIL layer {n}: password hash(es) in /etc/shadow for: {' '.join(hashed)}")
                    fail = True
            print(f"    layer {n}/{len(layers)}: {entries} entries, {files} regular files")
    except ToolError as e:
        print(f"TOOLING ERROR: {e}. The scan is not valid: do not push.")
        return 2
    except (tarfile.TarError, OSError, EOFError) as e:
        print(f"TOOLING ERROR: reading the saved image failed: {e!r}. The scan is not valid: do not push.")
        return 2
    finally:
        subprocess.run(["rm", "-rf", work])
    if fail:
        print(f"SECRET SCAN FAILED for {img}: do not push.")
        return 1
    print(f"SECRET SCAN PASSED for {img}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))

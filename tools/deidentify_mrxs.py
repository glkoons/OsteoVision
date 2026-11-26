#!/usr/bin/env python3
"""De-identify one 3DHISTECH MIRAX (.mrxs) slide before sharing it.

Why
---
A MIRAX slide carries more than the scanned tissue. Besides the image pyramid, the scanner stores
small embedded images and a text index (``Slidedat.ini``). Two embedded images show the glass slide's
handwritten or printed label: the label image itself (``ScanDataLayer_SlideBarcode``) and the bottom
part of a photograph of the whole glass slide (``ScanDataLayer_WholeSlide``; OpenSlide does not expose
this one, so it is easy to miss). The index stores the scanner's slide name, the scan date and time, and
the scanner's slide ID, each of which can be looked up in the lab's own records. Any of these can lead
from a shared slide back to a donor.

What this script does
---------------------
It never changes the input. It writes a copy under a new name and, in the copy:

1. replaces the label image with a uniform gray image of the same size;
2. paints the label region of the whole-slide photograph uniform gray (the region is read from
   ``WHOLE_SLIDE_BARCODE_ROI`` in ``Slidedat.ini``; if a scanner does not record it, the whole
   photograph is blanked);
3. in ``Slidedat.ini`` sets ``SLIDE_NAME`` to the new name, sets ``SLIDE_CREATIONDATETIME`` to one fixed
   value, gives the slide a new random ``SLIDE_ID`` and removes ``CaseCenterUserName``;
4. writes the new ``SLIDE_ID`` into the headers of ``Index.dat`` and of every ``Data*.dat`` file, where
   the scanner repeats it.

The old bytes of both label images are overwritten with zeros, so no fragment of a label remains. The
tissue pyramid is not touched. The old-to-new key (old slide ID and old slide name) is appended to a CSV
file at a path you choose: keep that file private, never inside the folder you share.

Then it verifies the copy (unless ``--no-verify``): OpenSlide opens it; the pyramid is pixel-identical to
the original (the lowest level in full and random tiles at levels 0 to 2); both label regions are
uniform; the old slide ID, slide name and scan date occur nowhere in the copy; and no byte changed
outside the planned ranges. A JSON report without any identifying value is printed and saved next to
the key file.

Usage
-----
    python deidentify_mrxs.py SLIDE.mrxs OUTPUT_FOLDER --new-name NEW_NAME --key-file /private/key.csv

The output is ``OUTPUT_FOLDER/NEW_NAME.mrxs`` with its data folder ``OUTPUT_FOLDER/NEW_NAME/``. Choose
names that carry no information (for example a running number in random order). Requirements: Python
3.8 or later, numpy, Pillow, and openslide-python for the verification (all present in the
OsteoVision-Analysis container).

Look once, by eye, at the label, whole-slide and thumbnail images of a de-identified slide from each
scanner model you use: other models may place label text elsewhere. The report lists the share of dark
pixels in every embedded image to help with that check.

Tested on slides from 3DHISTECH Pannoramic 1000 scanners (Slidedat.ini CURRENT_SLIDE_VERSION 2.2); the
de-identified copies open in OpenSlide 4, ASAP 2.2 and 3DHISTECH CaseViewer.
"""
import argparse
import configparser
import csv
import io
import json
import os
import random
import re
import shutil
import struct
import sys

import numpy as np
from PIL import Image

FIXED_DATE = "01/01/2000 00:00:00"
LABEL = "ScanDataLayer_SlideBarcode"
WHOLE = "ScanDataLayer_WholeSlide"
OTHER_IMAGES = ("ScanDataLayer_SlideThumbnail", "ScanDataLayer_SlidePreview")


# ------------------------------------------------------------------ MIRAX index helpers
def read_ini(folder):
    raw = open(os.path.join(folder, "Slidedat.ini"), "rb").read()
    for enc in ("utf-8-sig", "utf-16"):
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise SystemExit("Slidedat.ini: unknown text encoding")
    cp = configparser.ConfigParser(strict=False, interpolation=None)
    cp.optionxform = str
    cp.read_string(text)
    return raw, enc, text, cp


def nonhier_records(folder, cp):
    """Locate every non-hierarchical record (embedded image or table) through Index.dat.

    Layout as in OpenSlide's MIRAX reader: Index.dat starts with a 5-byte version and the SLIDE_ID string,
    then int32 hier_root and int32 nonhier_root. nonhier_root holds one int32 pointer per record; each
    pointer leads to [int32 0, int32 page]; the page holds [int32 n_items, int32 next, then per item five
    int32: two unused, offset, size, data-file number].
    """
    h = cp["HIERARCHICAL"]
    sid = cp["GENERAL"]["SLIDE_ID"]
    names = [h[f"NONHIER_{i}_VAL_{v}"] for i in range(int(h["NONHIER_COUNT"]))
             for v in range(int(h[f"NONHIER_{i}_COUNT"]))]
    files = [cp["DATAFILE"][f"FILE_{k}"] for k in range(int(cp["DATAFILE"]["FILE_COUNT"]))]
    index = h["INDEXFILE"]
    idx = open(os.path.join(folder, index), "rb").read()
    _, nonhier_root = struct.unpack_from("<ii", idx, 5 + len(sid))
    rec = {}
    for r, name in enumerate(names):
        ptr = struct.unpack_from("<i", idx, nonhier_root + 4 * r)[0]
        zero, page = struct.unpack_from("<ii", idx, ptr)
        n_items, _ = struct.unpack_from("<ii", idx, page)
        if zero != 0 or n_items < 1:
            continue
        _, _, off, size, fileno = struct.unpack_from("<iiiii", idx, page + 8)
        if 0 <= fileno < len(files):
            rec[name] = dict(file=files[fileno], off=off, size=size, size_pos=page + 8 + 12)
    return rec, files, index


def read_record(folder, r):
    with open(os.path.join(folder, r["file"]), "rb") as f:
        f.seek(r["off"])
        return f.read(r["size"])


def encode_jpeg(img, limit):
    for q in (92, 88, 84, 80, 75, 70, 60, 50):
        b = io.BytesIO()
        img.save(b, "JPEG", quality=q)
        if len(b.getvalue()) <= limit:
            return b.getvalue()
    raise SystemExit("cannot fit the blanked image into its record")


def dark_share(img):
    g = np.asarray(img.convert("L"))
    return round(float((g < 80).mean()), 4)


# ------------------------------------------------------------------ main steps
def copy_slide(src_mrxs, src_dir, out_dir, new_name):
    dst_mrxs = os.path.join(out_dir, new_name + ".mrxs")
    dst_dir = os.path.join(out_dir, new_name)
    if os.path.exists(dst_mrxs) or os.path.exists(dst_dir):
        raise SystemExit(f"{dst_mrxs} or {dst_dir} exists; refusing to overwrite")
    os.makedirs(dst_dir)
    shutil.copyfile(src_mrxs, dst_mrxs)
    for fn in sorted(os.listdir(src_dir)):
        p = os.path.join(src_dir, fn)
        if os.path.isfile(p):
            shutil.copyfile(p, os.path.join(dst_dir, fn))  # copyfile: fresh file times, no metadata
    return dst_mrxs, dst_dir


def rewrite_ini(dst_dir, raw, enc, text, new_name, old_id, new_id, fixed_date):
    out, changed = [], {}
    pat = re.compile(r"^(\s*)([A-Za-z_]+)(\s*=\s*)(.*?)(\r?\n?)$")
    for line in text.splitlines(keepends=True):
        m = pat.match(line)
        key = m.group(2) if m else None
        if key == "CaseCenterUserName":
            changed[key] = "removed"
            continue
        if key in ("SLIDE_NAME", "SLIDE_CREATIONDATETIME", "SLIDE_ID"):
            value = {"SLIDE_NAME": new_name, "SLIDE_CREATIONDATETIME": fixed_date, "SLIDE_ID": new_id}[key]
            line = f"{m.group(1)}{key}{m.group(3)}{value}{m.group(5)}"
            changed[key] = "rewritten"
        out.append(line)
    data = "".join(out)
    if enc == "utf-8-sig":
        payload = (b"\xef\xbb\xbf" if raw.startswith(b"\xef\xbb\xbf") else b"") + data.encode("utf-8")
    else:
        payload = data.encode("utf-16")
    open(os.path.join(dst_dir, "Slidedat.ini"), "wb").write(payload)
    return changed


def rewrite_headers(dst_dir, names, old_id, new_id):
    counts = {}
    for fn in names:
        with open(os.path.join(dst_dir, fn), "r+b") as f:
            head = f.read(512)
            n = head.count(old_id.encode())
            if n == 1:
                f.seek(head.find(old_id.encode()))
                f.write(new_id.encode())
            counts[fn] = n
    return counts


def blank_labels(dst_dir, rec, index, cp, fill):
    done, ranges = {}, []
    ws = cp["NONHIERLAYER_1_LEVEL_10_SECTION"] if cp.has_section("NONHIERLAYER_1_LEVEL_10_SECTION") else {}
    roi_keys = [f"WHOLE_SLIDE_BARCODE_ROI_{k}" for k in ("LEFT", "TOP", "RIGHT", "BOTTOM")]
    roi = [int(ws[k]) for k in roi_keys] if all(k in ws for k in roi_keys) else None
    for name in (LABEL, WHOLE):
        if name not in rec:
            done[name] = "record absent"
            continue
        r = rec[name]
        im = Image.open(io.BytesIO(read_record(dst_dir, r))).convert("RGB")
        if name == LABEL or roi is None:
            new = Image.new("RGB", im.size, (fill, fill, fill))
            how = "whole image blanked"
        else:
            a = np.array(im)
            a[roi[1]:roi[3] + 1, roi[0]:roi[2] + 1] = fill
            new = Image.fromarray(a)
            how = "label region blanked"
        data = encode_jpeg(new, r["size"])
        with open(os.path.join(dst_dir, r["file"]), "r+b") as f:
            f.seek(r["off"])
            f.write(b"\x00" * r["size"])  # remove every byte of the old image
            f.seek(r["off"])
            f.write(data)
        with open(os.path.join(dst_dir, index), "r+b") as f:
            f.seek(r["size_pos"])
            f.write(struct.pack("<i", len(data)))
        done[name] = how
        ranges.append((r["file"], r["off"], r["off"] + r["size"]))
        ranges.append((index, r["size_pos"], r["size_pos"] + 4))
    return done, ranges, roi


def verify(src_mrxs, src_dir, dst_mrxs, dst_dir, old, new_id, new_name, allowed, roi, fill, n_tiles):
    import openslide

    chk = {}
    so, sn = openslide.OpenSlide(src_mrxs), openslide.OpenSlide(dst_mrxs)
    chk["opens_in_openslide"] = True
    chk["properties_show_new_id_and_name"] = (sn.properties.get("mirax.GENERAL.SLIDE_ID") == new_id
                                              and sn.properties.get("mirax.GENERAL.SLIDE_NAME") == new_name)
    chk["pyramid_shape_equal"] = so.level_dimensions == sn.level_dimensions
    lv = so.level_count - 1
    chk["lowest_level_identical"] = bool(np.array_equal(np.asarray(so.read_region((0, 0), lv, so.level_dimensions[lv])),
                                                        np.asarray(sn.read_region((0, 0), lv, sn.level_dimensions[lv]))))
    bx = int(so.properties.get("openslide.bounds-x", 0))
    by = int(so.properties.get("openslide.bounds-y", 0))
    bw = int(so.properties.get("openslide.bounds-width", so.dimensions[0]))
    bh = int(so.properties.get("openslide.bounds-height", so.dimensions[1]))
    rng, same, total = random.Random(0), 0, 0
    for level in (0, 1, 2):
        if level >= so.level_count:
            continue
        ds = so.level_downsamples[level]
        for _ in range(n_tiles):
            x = rng.randint(bx, max(bx, bx + bw - int(512 * ds)))
            y = rng.randint(by, max(by, by + bh - int(512 * ds)))
            total += 1
            same += np.array_equal(np.asarray(so.read_region((x, y), level, (512, 512))),
                                   np.asarray(sn.read_region((x, y), level, (512, 512))))
    chk["random_tiles_identical"] = f"{same}/{total}"
    # embedded images after the edit
    _, _, _, cpn = read_ini(dst_dir)
    recn, _, _ = nonhier_records(dst_dir, cpn)
    images = {}
    for name in (LABEL, WHOLE) + OTHER_IMAGES:
        if name in recn:
            im = Image.open(io.BytesIO(read_record(dst_dir, recn[name])))
            images[name] = {"size": list(im.size), "dark_pixel_share": dark_share(im)}
            if name == WHOLE and roi is not None:
                # JPEG re-encoding rings along the edges of the painted rectangle, so uniformity is judged
                # 8 px (one JPEG block) inside the edges; any ink (dark pixel) anywhere in the region fails
                g = np.asarray(im.convert("L"))[roi[1]:roi[3] + 1, roi[0]:roi[2] + 1]
                inner = g[8:-8, 8:-8]
                images[name]["label_region_dark_pixels"] = int((g < 80).sum())
                images[name]["label_region_uniform"] = bool(inner.size and np.ptp(inner) <= 8 and (g < 80).sum() == 0)
            if name == LABEL:
                images[name]["uniform"] = bool(np.ptp(np.asarray(im.convert("L"))) <= 8)
    chk["embedded_images"] = images
    # no old value anywhere in the copy
    found = {k: 0 for k in old}
    for p in [dst_mrxs] + [os.path.join(dst_dir, f) for f in os.listdir(dst_dir)]:
        data = open(p, "rb").read()
        for k, v in old.items():
            if v:
                found[k] += data.count(v.encode())
    chk["old_values_found_in_copy"] = found
    # byte-level comparison against the original
    bad, changed = 0, []
    for fn in sorted(os.listdir(src_dir)):
        if fn == "Slidedat.ini" or not os.path.isfile(os.path.join(src_dir, fn)):
            continue
        a = np.fromfile(os.path.join(src_dir, fn), dtype=np.uint8)
        b = np.fromfile(os.path.join(dst_dir, fn), dtype=np.uint8)
        if a.size != b.size:
            bad += 1
            continue
        d = np.nonzero(a != b)[0]
        if d.size:
            changed.append(fn)
            ok = np.zeros(d.size, dtype=bool)
            for f, lo, hi in allowed:
                if f == fn:
                    ok |= (d >= lo) & (d < hi)
            bad += int((~ok).sum())
    chk["files_changed_besides_ini"] = len(changed)
    chk["bytes_changed_outside_planned_ranges"] = bad
    chk["mrxs_file_identical"] = open(src_mrxs, "rb").read() == open(dst_mrxs, "rb").read()
    passed = (chk["properties_show_new_id_and_name"] and chk["pyramid_shape_equal"] and chk["lowest_level_identical"]
              and same == total and bad == 0 and not any(found.values())
              and images.get(LABEL, {}).get("uniform", True) and images.get(WHOLE, {}).get("label_region_uniform", True))
    return passed, chk


def main():
    ap = argparse.ArgumentParser(description="De-identify one MIRAX slide (see the module docstring).")
    ap.add_argument("mrxs", help="input .mrxs file (its data folder must sit beside it)")
    ap.add_argument("out_dir", help="folder for the de-identified copy")
    ap.add_argument("--new-name", required=True, help="name of the copy; carries no information about the donor")
    ap.add_argument("--key-file", required=True, help="private CSV the old-to-new key is appended to")
    ap.add_argument("--fixed-date", default=FIXED_DATE, help=f"value written to SLIDE_CREATIONDATETIME (default {FIXED_DATE})")
    ap.add_argument("--fill", type=int, default=235, help="gray level of the blanked regions (default 235)")
    ap.add_argument("--tiles", type=int, default=40, help="random tiles compared per pyramid level (default 40)")
    ap.add_argument("--no-verify", action="store_true", help="skip the verification (not recommended)")
    a = ap.parse_args()

    src_mrxs = os.path.abspath(a.mrxs)
    src_dir = os.path.splitext(src_mrxs)[0]
    out_dir = os.path.abspath(a.out_dir)
    key_file = os.path.abspath(a.key_file)
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", a.new_name):
        raise SystemExit("--new-name: use letters, digits, '_', '-' or '.' only")
    if not os.path.isdir(src_dir):
        raise SystemExit(f"data folder {src_dir} not found next to the .mrxs file")
    if os.path.commonpath([key_file, out_dir]) == out_dir:
        raise SystemExit("--key-file must not be inside the output folder (the key would be shared with the slides)")
    if os.path.commonpath([out_dir, src_dir]) == src_dir:
        raise SystemExit("the output folder must not be inside the input slide's folder")

    raw, enc, text, cp = read_ini(src_dir)
    g = cp["GENERAL"]
    old = {"slide_id": g.get("SLIDE_ID", ""), "slide_name": g.get("SLIDE_NAME", ""),
           "scan_date": (g.get("SLIDE_CREATIONDATETIME", "").split() or [""])[0]}
    old_id = old["slide_id"]
    if not old_id:
        raise SystemExit("Slidedat.ini has no SLIDE_ID; this tool expects the 3DHISTECH layout")
    alphabet = "0123456789ABCDEF" if re.fullmatch(r"[0-9A-F]+", old_id) else "0123456789abcdef"
    new_id = "".join(random.SystemRandom().choice(alphabet) for _ in old_id)
    rec, files, index = nonhier_records(src_dir, cp)

    dst_mrxs, dst_dir = copy_slide(src_mrxs, src_dir, out_dir, a.new_name)
    report = {"new_name": a.new_name, "ini": rewrite_ini(dst_dir, raw, enc, text, a.new_name, old_id, new_id, a.fixed_date)}
    counts = rewrite_headers(dst_dir, [index] + files, old_id, new_id)
    report["slide_id_in_headers"] = {"files": len(counts), "rewritten": sum(v == 1 for v in counts.values()),
                                     "without_id": sum(v == 0 for v in counts.values()),
                                     "ambiguous_not_rewritten": sum(v > 1 for v in counts.values())}
    header_ranges = []
    for fn in [index] + files:
        pos = open(os.path.join(src_dir, fn), "rb").read(512).find(old_id.encode())
        if pos >= 0:
            header_ranges.append((fn, pos, pos + len(old_id)))
    report["labels"], label_ranges, roi = blank_labels(dst_dir, rec, index, cp, a.fill)

    os.makedirs(os.path.dirname(key_file) or ".", exist_ok=True)
    new_key = not os.path.exists(key_file)
    with open(key_file, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new_key:
            w.writerow(["new_name", "new_slide_id", "old_slide_id", "old_slide_name", "input_file"])
        w.writerow([a.new_name, new_id, old_id, old["slide_name"], os.path.basename(src_mrxs)])

    if not a.no_verify:
        passed, report["checks"] = verify(src_mrxs, src_dir, dst_mrxs, dst_dir, old, new_id, a.new_name,
                                          header_ranges + label_ranges, roi, a.fill, a.tiles)
        report["verification"] = "PASSED" if passed else "FAILED"
    rep = os.path.join(os.path.dirname(key_file), f"{a.new_name}_deidentify_report.json")
    json.dump(report, open(rep, "w", encoding="utf-8"), indent=1)
    print(json.dumps(report, indent=1))
    if report.get("verification") == "FAILED":
        sys.exit(2)


if __name__ == "__main__":
    main()

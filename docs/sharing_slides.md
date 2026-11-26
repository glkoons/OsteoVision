# Sharing whole-slide images: de-identify first, convert if you need to

This guide is for anyone who wants to share 3DHISTECH MIRAX (`.mrxs`) slides, for example to add
slides to the OsteoVision dataset or to publish their own cohort. Two scripts help:

| Script | What it does | When you need it |
| --- | --- | --- |
| [`tools/deidentify_mrxs.py`](../tools/deidentify_mrxs.py) | Removes everything in a slide file that could lead back to a donor, and checks the result | Always, before a slide leaves your institution |
| [`tools/convert_mrxs_to_tiff.py`](../tools/convert_mrxs_to_tiff.py) | Writes a pyramidal TIFF copy that more image tools can open | Only if a tool you or your users rely on cannot read MIRAX |

## 1. What in a MIRAX slide can identify a donor

A MIRAX slide is a `.mrxs` file plus a folder of the same name. Besides the scanned tissue, the folder
holds:

- **Two photographs of the slide label.** One is the label image itself. The other is a photograph of the
  whole glass slide, whose bottom part shows the same label. Many viewers do not show this second image,
  so it is easy to miss. Handwritten labels often carry dates, initials and lab numbers.
- **The scan date and time**, to the second, in `Slidedat.ini`. A date close to surgery is a strong clue
  in combination with the hospital and the procedure, and the scan order also shows which slides came
  from the same donor.
- **The scanner's own slide name and slide ID**, which the lab's scanner software can look up.

The tissue image itself, the annotation files and the per-slide results carry none of this.

## 2. De-identify each slide

Run the script once per slide. It never changes your original; it writes a copy under a new name.

```bash
python tools/deidentify_mrxs.py /path/to/original/SLIDE.mrxs /path/to/shared_folder \
    --new-name NEW_0001 --key-file /path/to/private/key.csv
```

- **Choose names that carry no information**, for example `NEW_0001`, `NEW_0002` in a random order (not
  in the order of donors or of scanning).
- **Keep the key file private.** It links each new name to the old slide ID and slide name, so that you
  can still trace your own slides. The script refuses to write it inside the shared folder.
- **Read the report.** The script prints a report (also saved next to the key file) that ends with
  `"verification": "PASSED"` when every check holds:
  - the copy opens;
  - the tissue image is pixel-identical to the original;
  - both label images are blank;
  - the old slide ID, slide name and scan date occur nowhere in the copy;
  - no byte changed outside the places the script meant to change.
  If it says `FAILED`, do not share that slide; the report shows which check failed.
- **Look once by eye** at the label, whole-slide and thumbnail images of one de-identified slide from each
  scanner model you use (for example in ASAP or 3DHISTECH CaseViewer). Other scanner models may place
  label text elsewhere. The report lists the share of dark pixels in each of these images to help.

To run the script inside the OsteoVision-Analysis container (which has every library it needs), mount the
repository and your data:

```bash
docker run --rm -v "$PWD":/repo -v /path/to/data:/data docker.io/glkoons/osteovision-analysis:v1.5.1 \
    python /repo/tools/deidentify_mrxs.py /data/original/SLIDE.mrxs /data/shared \
    --new-name NEW_0001 --key-file /data/private/key.csv
```

Outside the container you need Python 3.8 or later with `numpy`, `Pillow` and `openslide-python`
(with `openslide-bin`).

What the script changes, exactly: the label image becomes uniform gray; the label region of the
whole-slide photograph becomes uniform gray (the whole photograph if the scanner does not record where
the label is); in `Slidedat.ini` the slide name becomes the new name, the scan date becomes one fixed
value (`01/01/2000 00:00:00`), the slide ID becomes a new random ID and the user-name field is removed;
the new slide ID is also written into the headers of the index and data files, where the scanner repeats
it. The old label bytes are overwritten with zeros, so no fragment of a label remains in the file.

## 3. Reading MIRAX without converting

MIRAX is a vendor format, but the main open-source tools read it: OpenSlide (and every Python or R
package built on it), ASAP, QuPath and Bio-Formats. Always keep the `.mrxs` file and its folder together
and the folder complete: a slide with a missing `Data*.dat` file opens but fails at full resolution.

## 4. Converting to TIFF (optional)

```bash
python tools/convert_mrxs_to_tiff.py /path/to/shared_folder/NEW_0001.mrxs /path/to/NEW_0001.tif
```

The TIFF keeps the full-resolution canvas and the pixel size of the MIRAX slide, so annotation and
detection coordinates made on the MIRAX slide still point to the same place in the TIFF. Convert the
de-identified copy, not the original.

Two things to know:

- **The conversion re-compresses the image.** The scanner stored the tissue as JPEG tiles. Converting
  means decoding them and compressing them again, so the TIFF is close to, but not exactly, the scanned
  pixels. The numbers in the OsteoVision paper were computed on the MIRAX files; rerunning the pipeline
  on converted TIFFs can give slightly different values.
  On a test slide the difference was small: a median of 0.35 grey levels (on the 0 to 255 scale) per
  tissue tile at full resolution.
- **It takes time and space.** On the test slide (272,128 x 294,144 pixels) the full-resolution
  conversion took 56 minutes on 6 processor cores and produced a 5.5 GB TIFF from a 0.59 GB MIRAX slide,
  about nine times larger, because the scanner compresses its tiles more strongly. Use `--quality` (default
  90) for smaller files at a larger difference, or `--level 1` (or higher) to convert a lower-resolution
  copy; coordinates then scale by that level's downsample factor, which the script prints.

The script writes the TIFF with ASAP's own writer. ASAP and OpenSlide read the result (tested; the two
return identical tiles). QuPath reads tiled TIFFs through its OpenSlide and Bio-Formats readers; we have
not tested it ourselves.

# Viewing Bone Segmentation Masks in ASAP

The tissue masks produced by Step 2 (`*_bone.tif`) are multi-class
pyramidal TIFFs written by ASAP's own writer, so they open natively in
[ASAP](https://computationalpathology.github.io/ASAP/). You do not
need to extract or convert anything to visualize the bone segmentation.

This guide shows how to overlay a tissue mask on the original
whole-slide image to inspect the bone label (label 2) in context.

## Option A: Open the tissue mask directly

1. Open ASAP.
2. **File > Open** the tissue mask (e.g. `BONE_0001_bone.tif`).
3. ASAP displays the mask as a false-color image using its default
   **Label** lookup table (LUT). Each integer label maps to a distinct
   color. Label 0 (background) is typically white or transparent;
   label 2 (bone core) gets a unique color automatically.
4. Zoom in to verify that the bone label aligns with the mineralized
   bone trabeculae visible in the corresponding WSI.

## Option B: Overlay the tissue mask on the WSI (recommended)

This is the most informative way to inspect the segmentation: the bone
mask appears as a colored overlay on top of the original H&E image.

1. Open ASAP.
2. **File > Open** the whole-slide image (e.g. `BONE_0001.mrxs`).
3. **File > Open** (or drag-and-drop) the tissue mask
   (`BONE_0001_bone.tif`). ASAP loads it as an overlay layer.
4. The overlay appears in the **Rendering** panel on the right. Adjust
   the **Opacity** slider (default ~50%) to blend the mask with the
   H&E image underneath.
5. The mask renders with ASAP's default **Label** LUT. Each label value
   gets a different color. To identify which color corresponds to bone
   (label 2), look at the LUT editor.

## Adjusting the LUT to show only bone

If you want to see **only the bone label** (label 2) and hide all other
tissue classes:

1. In the **Rendering** panel, click the LUT dropdown and select
   **Label** (if not already selected).
2. Open the **LUT editor** (pencil/edit icon next to the dropdown).
3. You will see rows for each label value (0, 1, 2, 3, ..., 6). Each
   row has a color swatch and opacity.
4. Set the opacity of **every row except label 2** to 0 (fully
   transparent). This hides background, marrow, ambiguous bone-like
   tissue, and all other classes.
5. Set label 2 to your preferred color (e.g., bright green or red at
   50-70% opacity) for clear contrast against the H&E stain.
6. Alternatively, **delete rows** for labels you do not need: click the
   **X** button next to label 0, 1, 3, 4, 5, 6. Only label 2 remains
   visible.

The result: only bone-core pixels are highlighted on top of the H&E
image.

## Label mapping reference

| Label | Tissue class | Use in pipeline |
|:---:|---|---|
| 0 | Background / outside ROI | Ignored |
| 1 | Other tissue (marrow) | Not used downstream |
| **2** | **Bone core** | **Used by all downstream steps (mask == 2)** |
| 3 | Other tissue class | Not used downstream |
| 4 | Other tissue class | Not used downstream |
| 5 | Other tissue class | Not used downstream |
| 6 | Ambiguous bone-like / trabecular edge | Excluded |

Only label 2 is used by the pipeline. Labels 1 and 3-6 are available
for inspection but do not contribute to the cell-type classification or
statistical analysis.

## Notes

- The tissue masks are **multi-resolution** (pyramidal). ASAP renders
  the appropriate resolution level as you zoom in and out.
- Do **not** attempt to re-export or convert these masks using
  `tifffile` or other Python TIFF writers. ASAP cannot read TIFFs
  written by `tifffile`, and round-tripping through polygon extraction
  + rasterization loses approximately 73% of bone pixels (see
  `pub/alternatives.md` section 3c). Use the original `*_bone.tif`
  files as-is.
- If you only need a numpy array of the bone mask for analysis (e.g.,
  to compute bone surface distances), use the pipeline's built-in
  utility: `step2_utils.get_bone_binary(tissue_mask_path, level=2)`.
  This opens the mask via ASAP and returns a boolean array without any
  lossy conversion.

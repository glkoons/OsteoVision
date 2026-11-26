# examples/slurm/: cluster job templates

Slurm job templates for running OsteoVision on a high-performance computing cluster with the Enroot runtime and the Pyxis plugin, the route that was validated. Without a cluster, use the notebooks under [`../../pipeline/`](../../pipeline/), which run the same containers on one machine.

| Template | Step | Container |
|---|---|---|
| [`step1_roi_mask.sh`](step1_roi_mask.sh) | Step 1: ROI masks for every slide (CPU) | `osteovision-analysis:v1.5.1` |
| [`step2_bone_segmentation.sh`](step2_bone_segmentation.sh) | Step 2: bone segmentation (GPU, Turing or older) | `osteovision-boneseg:v4.1.1` |
| [`step3_hovernet.sh`](step3_hovernet.sh) | Step 3: HoVer-Net nuclear detection (GPU), with the run settings used for the manuscript | `osteovision-celldetect:v1.2` |
| [`test_analysis_container.sh`](test_analysis_container.sh) | Checks that the analysis container starts and imports on your cluster | `osteovision-analysis:v1.5.1` |

Each template starts with an "ADAPT TO YOUR CLUSTER" header: replace the node lines, the container location, and the data paths, and adjust the memory and time requests for your nodes. The jobs that ran the later steps and the sensitivity analyses for the paper are in [`../../paper/cluster_jobs/`](../../paper/cluster_jobs/).

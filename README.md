# Code and results: Why did the monitor stay silent? Explaining and repairing missed falls in pose-based monitoring

Honnaraju B (Nitte Meenakshi Institute of Technology, Bengaluru) and Govindraj Chittapur (Basaveshwar Engineering College, Bagalkote)

Code and results for a manuscript in preparation. It asks why camera-based fall monitors stay silent when a person lies on the floor, and tests two repairs.

| YOLOv8n body points | Le2i falls caught (of 84) | Daily clips flagged, CAUCAFall and URFD (of 90) |
|---|---|---|
| Rule C (original) | 58 | 17 |
| Monitor 1 | 66 | 21 |
| Monitor 2 (look again and remember) | 76 | 28 |

This is research code tested on acted falls. It is not a medical or safety device.

No videos, pictures or body points are included. The videos must be taken from their owners: GMDCSA-24, CAUCAFall, URFD and Le2i (references in the paper).

## code/ (run in this order, all files in one folder)
| File | What it does |
|---|---|
| fall_study.py | Reads the datasets and holds rule C. The torso angle was corrected on 31 December 2026 |
| save_keypoints.py | Saves YOLOv8 body points of GMDCSA-24, CAUCAFall and URFD |
| explain_study.py | Random forest and comparison of SHAP, LIME and occlusion (Table 2, Fig. 2). Corrected angle and eye columns |
| crop_dev.py | The look-again step |
| le2i_extract.py, le2i_fix.py | Body points and look-again results for Le2i; the second opens videos that crash the reader |
| daily_extract.py | Look-again results for CAUCAFall and URFD |
| score_monitors.py | Counts for all monitors (Tables 3, 4, 6 and 7) |
| transformer_compare.py | Rebuilt pose transformer (Table 5); needs a GPU |

Install: `pip install -r requirements.txt` (Python 3).
With the original (uncorrected) angle the counts are lower: see Section 3.2 of the paper.

## results/
| File | What it holds |
|---|---|
| clip_results.csv | One row per clip and pose model: did each monitor raise an alert? |
| transformer_scores.csv | Highest fall score of the transformer in each clip, for each version |
| test_yolov8n_*.csv, test_yolov8x_*.csv | Explanation study: scores per method, clip and frame |
| sensitivity_monitor2.csv | Falls and flags of monitor 2 (rule C in brackets) when one limit is changed |
| bed_rule_test.csv | The bed rule that was tested and not used |

Parts of the code were written with the help of Claude (Anthropic).

To cite this work, see CITATION.cff.

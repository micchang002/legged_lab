# Data

Robot assets and reference motions used by the tasks. Paths are resolved through `legged_lab_tasks.data.DATA_DIR`.

| Folder | Content | Source | License |
| --- | --- | --- | --- |
| `robots/unitree_h2/` | Unitree H2 USD (`H2.usd` + `configuration/` layers) | Unitree | BSD-3-Clause, `licenses/unitree-LICENSE.txt` |
| `motions/go2_him/` | Go2 AMP clips (hop/trot), 61-column frames, FR, FL, RR, RL; generation details in `manifest.json` | Generated in MuJoCo for this project | Same as this project |
| `motions/a1_wmp/` | A1 AMP mocap clips (hop/trot) | [WMP](https://github.com/bytedance/WMP) `datasets/mocap_motions` (from [AMP_for_hardware](https://github.com/Alescontrela/AMP_for_hardware)) | Apache-2.0, `licenses/WMP-LICENSE.txt` |
| `motions/h2_retarget/` | H2 clips retargeted with [soma-retargeter](https://github.com/NVIDIA/soma-retargeter) (`.csv`), and tracking references (`.npz`) | Generated for this project | Same as this project |

The `.npz` tracking references are made from the `.csv` clips:

```bash
python scripts/tools/h2_csv_to_npz.py --headless \
    --input_file source/legged_lab_tasks/legged_lab_tasks/data/motions/h2_retarget/flash_step.csv \
    --output_file source/legged_lab_tasks/legged_lab_tasks/data/motions/h2_retarget/flash_step.npz
```

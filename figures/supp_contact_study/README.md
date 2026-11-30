# Supplementary Fig. S12: Gait on four foot-floor contacts

Source: the paper's working repository, where the author's manuscript takes this file from, byte-identical.

| Panel | Script (in `src/`) | Paper file (in `paper/`) |
|---|---|---|
| whole figure | `make_fig_contact.py` | `fig_contact.pdf` |

## Check

From `figures/`, in the environment the figure was made with:

```bash
uv run --no-project --python 3.12 --with matplotlib==3.11.2,numpy,pillow,scipy,pymupdf python -I check.py supp_contact_study
```

`check.py` verifies every input by sha256, runs the scripts in `src/` (they write next to this README) and compares each output with `paper/`: identical bytes, or for a PDF every pixel of the page at 200 dpi. The scripts typeset with LaTeX (usetex; libertine and newtxmath). Checked on 2026-11-29: every output equal to the paper's, with the external data below in place; without it, check.py skips the figure and names the source.

## Inputs (in `src/`)

| File | sha256 |
|---|---|
| `data/contact/C0_s3.csv` | `0f37ea7f601032af18e54fae9cee0315252e7d82c5903524bbd4d138b1698b47` |
| `data/contact/C0_s4.csv` | `8b72883089b0a839f599af800778fbdba9a0016dad29bedcbbe41095f0ca44e6` |
| `data/contact/C0_s5.csv` | `9f32708ed0f728110cdada38093f6d3fa6a77e261f59898a18f607e7c6deb2ff` |
| `data/contact/C0_s6.csv` | `1e1535db6b57d1faedf2029e5731287fb4d039a524ee1fff542240bc46ce6fcf` |
| `data/contact/C1_s3.csv` | `241c0ff9b056afd3adcc52199f8dafc605eb49f53499a7aa9bb66cd3ed9c8672` |
| `data/contact/C1_s4.csv` | `5b1feee5ebeabb8da06c14f19e35ce4e95a4752305453771a0e933e7d4ae4b14` |
| `data/contact/C1_s5.csv` | `1c6f97de0ce5277bc3d241d78058fc966e720d8fd391e7d3baa6ec094a230299` |
| `data/contact/C1_s6.csv` | `6f2f6b2ed8855169a64fd3088cbfc25fc1c17e6815303043eb2961cbcadf2534` |
| `data/contact/C2_s4.csv` | `8790b3d9b95ee1037009fa126f411bb902b70161b7696386161b24145d2e0f99` |
| `data/contact/C2_s5.csv` | `4cb11d08adfec22793386c54f47172dc247ce27d31cbcfeda9ac909209086e8f` |
| `data/contact/C2_s6.csv` | `109bed97033092edbf7ed89c89cca2d255091e5b8fcf3f0b84184435c7788785` |
| `data/contact/contact_metrics.csv` | `0dccf7c43a4872ade35699922f2b206b3f11d7a8f195451e42c5abf8f7a5204b` |
| `data/contact/curves_meta.csv` | `bd2cd3259ed67a1d0001b018d41f10a4c0b1011826948c4dd2539d0972c4f373` |

## External data (not included)

This repository includes no third-party data, except the items listed in NOTICE. The figure draws the data below, which has to be obtained from its source and placed at the path given (checked by sha256) to redraw it:

- `src/data/predwalk_ton/human_ton2026.npz` (sha256 `a47a1892d0ce380d388e3b0e20f9086fbcc87d622b94103f4f4817aea872c04a`): the human reference curves of Ton and Song's walking figure (their Fig. 2): kinematics from Rose and Gamble (2006), joint moments and ground forces from Camargo et al. (2021), muscle activity from Perry and Burnfield (2010), on a 0 to 100 % gait cycle. Source: Ton and Song (2026), bioRxiv 2026.06.09.731213. To get it: the human data files of Ton and Song's Fig. 2, from its authors, resampled to the gait cycle.

## What each script says about its data

The scripts' own docstrings, as they were when the figure was made:

### `make_fig_contact.py`

```text
Fig. contact: the walking policy retrained on four foot-floor contact models, four seeds each.

Floors (only the 10 foot-floor contact pairs change; everything else, the reward and the commanded 1.3 m/s are the
paper's walking policy's):
  C0  the paper floor (soft first touch, calibrated to heel indentation; Supplementary Note 4)
  C2  MuJoCo's default contact on those pairs (solref [0.02, 1], solimp [0.9, 0.95, 0.001, 0.5, 2]), as in MuscleMimic
  C1  MuJoCo's default solimp with the paper floor's solref
  C3  the paper floor with the first-touch impedance solimp[0] raised from 0.01 to 0.5
Data (data/contact/, copied by the import script from the study's records; names neutral):
  contact_metrics.csv  one row per policy: verdict (walk, short-stride walk, shuffle, slide, failed), and over eight
                       starts: speed, cadence, stride, double support, cost of transport in Falisse et al.'s convention over
                       whole strides (cot_F_strides), friction work (W_t, J/kg/m), median slip per stance, first peak and
                       loading rate of the vertical ground force, heel indentation, knee angles, push-off.
  <floor>_s<seed>.csv  gait curves over the right gait cycle (101 points, mean over steady strides, sampled actions), same
                       reader and format as data/tendon_1121/walk_elastic.csv; C0_s4 is that file (the paper's walking
                       policy). curves_meta.csv gives each file's strides, speed, cadence and toe-off.
Human data: data/predwalk_ton/human_ton2026.npz (the references of Ton and Song's comparison, as in Fig. 5).
RMSE as in Fig. 5: per variable, the root mean square difference to the human mean over the cycle; summed per column.

Run: uv run --no-project --with matplotlib,numpy python -I make_fig_contact.py [--png PATH]
Output: paper/figures/fig_contact.pdf, and fig_contact_numbers.txt beside this script
```

# Fig. 9b: elastic against rigid tendons, sprint with Bolt's reward reconstructed (2026-11-24)

Rendered by the training repository's scene tool with the paper look. Both policies: the sprint reward of Bolt
reconstructed (R17), 2,000 epochs, one seed, mean actions, start 0; the elastic-tendon body (7.22 m/s over strides)
and its rigid-tendon twin (5.61 m/s). One side camera 8.6 degrees above the horizontal, the same for both lanes
(256 px per metre), running left to right; elastic lane on top, rigid below; no text.

- `fig9b_FINAL_d_ortho_gap2p0_pitch35_rigidtint_blue.png` and `.csv` (the shipped render): the final orthographic composition,
  the rigid lane tinted blue. Used by make_fig_sprint_strobe.py.
- SHA256SUMS also lists the render session's other outputs (earlier strobe variants and the run-1 jump renders), which are not
  shipped; make_fig_sprint_strobe.py checks only the files it reads.
- CSV columns: lane, t, frame, true x/y, extra offset, placed x, canvas x/y (px), alpha, COM x/z, at_canvas_edge.

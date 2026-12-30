125 clips scored by every model

| Model | Condition | Recovered within 1 frame | 95% CI | Mean error (frames) | Unshifted: median, share within 1 of it |
|---|---|---|---|---|---|
| constant | clean | 0.0% | 0.0% to 0.0% | 7.50 | +0, 100% |
| constant | compress | 0.0% | 0.0% to 0.0% | 7.50 | +0, 100% |
| constant | noise | 0.0% | 0.0% to 0.0% | 7.50 | +0, 100% |
| constant | lowres | 0.0% | 0.0% to 0.0% | 7.50 | +0, 100% |
| syncnet | clean | 78.3% | 71.9% to 84.4% | 3.40 | +2, 46% |
| syncnet | compress | 72.6% | 66.3% to 79.0% | 4.26 | +2, 43% |
| syncnet | noise | 70.7% | 65.0% to 76.4% | 5.62 | +2, 33% |
| syncnet | lowres | 79.5% | 73.4% to 85.4% | 3.19 | +2, 47% |
| mtd | clean | 78.3% | 72.2% to 84.4% | 3.49 | +2, 48% |
| mtd | compress | 69.3% | 62.8% to 75.7% | 4.98 | +2, 44% |
| mtd | noise | 74.6% | 68.9% to 80.2% | 3.86 | +2, 42% |
| mtd | lowres | 77.6% | 71.4% to 83.7% | 3.65 | +2, 46% |
| fcn_shipped | clean | 1.1% | 0.5% to 1.8% | 7.80 | +3, 94% |
| fcn_shipped | compress | 1.3% | 0.7% to 2.0% | 7.62 | +3, 94% |
| fcn_shipped | noise | 2.1% | 1.3% to 3.0% | 8.00 | +3, 88% |
| fcn_shipped | lowres | 0.7% | 0.3% to 1.2% | 7.69 | +3, 98% |
| fcn_fixed | clean | 4.8% | 3.3% to 6.5% | 11.00 | -15, 72% |
| fcn_fixed | compress | 4.8% | 3.0% to 6.7% | 11.40 | -15, 69% |
| fcn_fixed | noise | 6.2% | 4.5% to 8.1% | 12.99 | -14, 61% |
| fcn_fixed | lowres | 5.0% | 3.4% to 6.8% | 10.74 | -15, 74% |

Drop from clean, in points, paired by clip (95% CI):
  syncnet      compress    5.7 (2.0 to 9.5)
  syncnet      noise       7.6 (1.5 to 13.5)
  syncnet      lowres     -1.2 (-3.0 to 0.4)
  mtd          compress    9.0 (4.7 to 13.6)
  mtd          noise       3.7 (-0.8 to 8.2)
  mtd          lowres      0.7 (-1.1 to 2.6)
  fcn_shipped  compress   -0.2 (-0.7 to 0.4)
  fcn_shipped  noise      -1.0 (-2.1 to 0.0)
  fcn_shipped  lowres      0.4 (-0.0 to 0.9)
  fcn_fixed    compress    0.0 (-1.8 to 1.7)
  fcn_fixed    noise      -1.4 (-3.9 to 1.0)
  fcn_fixed    lowres     -0.2 (-1.3 to 0.8)

Share recovered on clean clips, by shift:
  syncnet      -12:75% -9:77% -6:79% -3:82% +3:85% +6:80% +9:78% +12:70%
  mtd          -12:78% -9:80% -6:79% -3:82% +3:82% +6:80% +9:78% +12:66%
  fcn_shipped  -12:0% -9:0% -6:0% -3:3% +3:2% +6:2% +9:1% +12:1%
  fcn_fixed    -12:4% -9:2% -6:4% -3:11% +3:8% +6:4% +9:2% +12:3%

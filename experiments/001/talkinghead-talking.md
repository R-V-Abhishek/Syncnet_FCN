104 clips scored by every model

| Model | Condition | Recovered within 1 frame | 95% CI | Mean error (frames) | Unshifted: median, share within 1 of it |
|---|---|---|---|---|---|
| constant | clean | 0.0% | 0.0% to 0.0% | 7.50 | +0, 100% |
| constant | compress | 0.0% | 0.0% to 0.0% | 7.50 | +0, 100% |
| constant | noise | 0.0% | 0.0% to 0.0% | 7.50 | +0, 100% |
| constant | lowres | 0.0% | 0.0% to 0.0% | 7.50 | +0, 100% |
| syncnet | clean | 85.5% | 79.4% to 90.6% | 2.58 | +2, 52% |
| syncnet | compress | 79.1% | 72.4% to 84.7% | 3.49 | +2, 49% |
| syncnet | noise | 76.2% | 70.3% to 81.7% | 4.67 | +2, 37% |
| syncnet | lowres | 86.4% | 80.6% to 91.5% | 2.29 | +2, 52% |
| mtd | clean | 84.7% | 78.8% to 90.0% | 2.77 | +2, 53% |
| mtd | compress | 76.0% | 68.7% to 82.2% | 4.13 | +2, 49% |
| mtd | noise | 79.7% | 73.6% to 85.1% | 3.26 | +2, 46% |
| mtd | lowres | 83.5% | 77.0% to 89.2% | 2.83 | +2, 51% |
| fcn_shipped | clean | 1.2% | 0.5% to 1.9% | 7.86 | +3, 92% |
| fcn_shipped | compress | 1.4% | 0.7% to 2.2% | 7.66 | +3, 92% |
| fcn_shipped | noise | 2.0% | 1.2% to 3.0% | 7.94 | +3, 89% |
| fcn_shipped | lowres | 0.7% | 0.2% to 1.3% | 7.73 | +3, 97% |
| fcn_fixed | clean | 4.6% | 3.0% to 6.2% | 11.04 | -15, 73% |
| fcn_fixed | compress | 5.0% | 3.2% to 7.1% | 11.33 | -15, 69% |
| fcn_fixed | noise | 6.7% | 4.8% to 8.8% | 12.89 | -14, 61% |
| fcn_fixed | lowres | 4.9% | 3.1% to 6.7% | 10.65 | -15, 76% |

Drop from clean, in points, paired by clip (95% CI):
  syncnet      compress    6.4 (2.6 to 10.5)
  syncnet      noise       9.3 (3.2 to 14.9)
  syncnet      lowres     -1.0 (-2.5 to 0.4)
  mtd          compress    8.8 (4.4 to 13.7)
  mtd          noise       5.0 (0.5 to 9.5)
  mtd          lowres      1.2 (-0.4 to 3.1)
  fcn_shipped  compress   -0.2 (-1.0 to 0.4)
  fcn_shipped  noise      -0.8 (-1.9 to 0.1)
  fcn_shipped  lowres      0.5 (0.0 to 1.1)
  fcn_fixed    compress   -0.5 (-2.5 to 1.4)
  fcn_fixed    noise      -2.2 (-4.9 to 0.5)
  fcn_fixed    lowres     -0.4 (-1.3 to 0.6)

Share recovered on clean clips, by shift:
  syncnet      -12:85% -9:86% -6:87% -3:87% +3:91% +6:88% +9:86% +12:76%
  mtd          -12:86% -9:87% -6:86% -3:88% +3:88% +6:88% +9:85% +12:73%
  fcn_shipped  -12:0% -9:0% -6:0% -3:3% +3:3% +6:2% +9:1% +12:1%
  fcn_fixed    -12:4% -9:2% -6:4% -3:10% +3:9% +6:3% +9:2% +12:4%

30 clips scored by every model

| Model | Condition | Recovered within 1 frame | 95% CI | Mean error (frames) | Unshifted: median, share within 1 of it |
|---|---|---|---|---|---|
| constant | clean | 0.0% | 0.0% to 0.0% | 7.50 | +0, 100% |
| constant | compress | 0.0% | 0.0% to 0.0% | 7.50 | +0, 100% |
| constant | noise | 0.0% | 0.0% to 0.0% | 7.50 | +0, 100% |
| constant | lowres | 0.0% | 0.0% to 0.0% | 7.50 | +0, 100% |
| fcn_fixed | clean | 3.3% | 0.8% to 6.7% | 12.53 | -15, 77% |
| fcn_fixed | compress | 3.3% | 0.8% to 6.2% | 11.51 | -15, 83% |
| fcn_fixed | noise | 4.2% | 1.2% to 7.5% | 13.50 | -15, 63% |
| fcn_fixed | lowres | 4.2% | 1.2% to 7.5% | 12.63 | -15, 77% |
| fcn_shipped | clean | 0.4% | 0.0% to 1.2% | 8.10 | +3, 93% |
| fcn_shipped | compress | 0.4% | 0.0% to 1.2% | 7.88 | +3, 97% |
| fcn_shipped | noise | 0.8% | 0.0% to 2.1% | 7.72 | +3, 93% |
| fcn_shipped | lowres | 0.4% | 0.0% to 1.2% | 7.88 | +3, 97% |
| mtd | clean | 100.0% | 100.0% to 100.0% | 0.03 | +1, 100% |
| mtd | compress | 100.0% | 100.0% to 100.0% | 0.00 | +1, 100% |
| mtd | noise | 84.2% | 73.8% to 93.3% | 2.17 | +1, 73% |
| mtd | lowres | 100.0% | 100.0% to 100.0% | 0.03 | +1, 100% |
| syncnet | clean | 100.0% | 100.0% to 100.0% | 0.00 | +1, 100% |
| syncnet | compress | 99.6% | 98.8% to 100.0% | 0.11 | +1, 100% |
| syncnet | noise | 86.2% | 79.2% to 92.9% | 2.29 | +1, 70% |
| syncnet | lowres | 100.0% | 100.0% to 100.0% | 0.00 | +1, 100% |

Drop from clean, in points, paired by clip (95% CI):
  fcn_fixed    compress    0.0 (-2.1 to 2.1)
  fcn_fixed    noise      -0.8 (-5.0 to 3.8)
  fcn_fixed    lowres     -0.8 (-2.1 to 0.0)
  fcn_shipped  compress    0.0 (-1.2 to 1.2)
  fcn_shipped  noise      -0.4 (-2.1 to 0.8)
  fcn_shipped  lowres      0.0 (-1.2 to 1.2)
  mtd          compress    0.0 (0.0 to 0.0)
  mtd          noise      15.8 (6.7 to 26.2)
  mtd          lowres      0.0 (0.0 to 0.0)
  syncnet      compress    0.4 (0.0 to 1.2)
  syncnet      noise      13.8 (7.1 to 20.8)
  syncnet      lowres      0.0 (0.0 to 0.0)

Share recovered on clean clips, by shift:
  fcn_fixed    -12:0% -9:3% -6:3% -3:7% +3:7% +6:3% +9:0% +12:3%
  fcn_shipped  -12:0% -9:0% -6:0% -3:0% +3:0% +6:3% +9:0% +12:0%
  mtd          -12:100% -9:100% -6:100% -3:100% +3:100% +6:100% +9:100% +12:100%
  syncnet      -12:100% -9:100% -6:100% -3:100% +3:100% +6:100% +9:100% +12:100%

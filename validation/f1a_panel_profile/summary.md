Fixed operating point (median seconds):

| Model | BEMT | Setup | Acoustic run | Setup + run | Sources/blade |
|---|---:|---:|---:|---:|---:|
| compact | 0.5318 | 0.0027 | 0.2993 | 0.3020 | 46 |
| panel_32 | 0.5051 | 0.1546 | 22.8236 | 22.9782 | 2983 |
| compact_matched_chunk | 0.5410 | 0.0018 | 0.2311 | 0.2329 | 46 |
| panel_8 | 0.5585 | 0.1828 | 4.9304 | 5.1132 | 775 |
| panel_16 | 0.5247 | 0.1456 | 10.9353 | 11.0810 | 1511 |

Full single-candidate evaluation (median seconds):

| Stage | compact | panel_32 |
|---|---:|---:|
| Geometry | 0.0002 | 0.0002 |
| BEMT search | 10.3825 | 10.5340 |
| BEMT final | 1.1553 | 1.2746 |
| F1A setup | 0.0053 | 0.4535 |
| F1A run | 0.8767 | 68.1730 |
| BPM setup | 0.0036 | 0.0041 |
| BPM run | 9.8345 | 9.2642 |
| Stress | 0.8669 | 0.8725 |
| Other | 0.0436 | 0.2130 |
| **Wall total** | **23.1686** | **90.7892** |

Full wall-time trial ranges:
- compact: 22.349–23.988 s (2 trials).
- panel_32: 87.285–94.293 s (2 trials).

Full sample slowdown: 3.92×.

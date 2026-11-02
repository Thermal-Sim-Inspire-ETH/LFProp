Fixed operating point (median seconds):

| Model | BEMT | Setup | Acoustic run | Setup + run | Sources/blade |
|---|---:|---:|---:|---:|---:|
| compact | 0.5110 | 0.0802 | 0.0434 | 0.1236 | 46 |
| compact_matched_chunk | 0.5321 | 0.0824 | 1.7425 | 1.8249 | 46 |
| panel_8 | 0.5125 | 0.2719 | 1.7635 | 2.0353 | 775 |
| panel_16 | 0.5876 | 0.2453 | 1.8845 | 2.1298 | 1511 |
| panel_32 | 0.5880 | 0.2741 | 2.2163 | 2.4905 | 2983 |

Full single-candidate evaluation (median seconds):

| Stage | compact | panel_32 |
|---|---:|---:|
| Geometry | 0.0001 | 0.0002 |
| BEMT search | 11.7354 | 11.4792 |
| BEMT final | 1.3023 | 1.3331 |
| F1A setup | 0.1875 | 0.7778 |
| F1A run | 0.1132 | 6.5293 |
| BPM setup | 0.1144 | 0.1410 |
| BPM run | 0.3086 | 0.3186 |
| Stress | 0.9832 | 0.8770 |
| Other | 0.0749 | 0.0806 |
| **Wall total** | **14.8196** | **21.5368** |

Full wall-time trial ranges:
- compact: 14.547–15.092 s (2 trials).
- panel_32: 21.521–21.553 s (2 trials).

Full sample slowdown: 1.45×.

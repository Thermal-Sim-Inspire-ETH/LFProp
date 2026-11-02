Fixed operating point (median seconds):

| Model | BEMT | Setup | Acoustic run | Setup + run | Sources/blade |
|---|---:|---:|---:|---:|---:|
| compact | 0.5056 | 0.0899 | 0.0408 | 0.1307 | 46 |
| compact_matched_chunk | 0.5028 | 0.0626 | 0.2672 | 0.3298 | 46 |
| panel_8 | 0.6090 | 0.2430 | 0.3733 | 0.6163 | 775 |
| panel_16 | 0.5363 | 0.2564 | 0.6172 | 0.8737 | 1511 |
| panel_32 | 0.5130 | 0.2707 | 1.1182 | 1.3889 | 2983 |

Full single-candidate evaluation (median seconds):

| Stage | compact | panel_32 |
|---|---:|---:|
| Geometry | 0.0001 | 0.0001 |
| BEMT search | 11.1711 | 11.4424 |
| BEMT final | 1.1917 | 1.3178 |
| F1A setup | 0.2373 | 0.8528 |
| F1A run | 0.1283 | 3.4694 |
| BPM setup | 0.1444 | 0.1340 |
| BPM run | 0.3080 | 0.3112 |
| Stress | 0.8994 | 1.0066 |
| Other | 0.0775 | 0.0573 |
| **Wall total** | **14.1578** | **18.5915** |

Full wall-time trial ranges:
- compact: 13.758–14.557 s (2 trials).
- panel_32: 18.313–18.870 s (2 trials).

Full sample slowdown: 1.31×.

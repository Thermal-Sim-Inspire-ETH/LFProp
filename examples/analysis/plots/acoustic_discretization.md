# Diskretisierungsunabhängigkeit der Akustik

APC 10×7E, 7000 RPM, Schwebeflug (J = 0), Beobachterradius 1,88 m. Eine Umdrehung; CPU, doppelte Genauigkeit gemäß den Standardmodellen. Die Nachlaufhalbkugel ist x < 0. Gauss–Legendre-Quadratur in −1 < x/r < 0 integriert den vollen Azimut analytisch. Die bestehende Normierung mit der vollen Kugelfläche bleibt erhalten.

Die Zeitstudie verwendet 80 Beobachter; die Beobachterstudie verwendet 1440 Zeitschritte pro Umdrehung. Referenz beider Studien: 1440 Zeitschritte und 80 Beobachter. Die vorzeichenbehaftete Abweichung ist 10 log₁₀(I/I_ref). Die feinste Auflösung ist eine numerische Referenz, keine exakte Lösung.

| Zeitschritte/Umdrehung | Beobachter | Δ F1A [dB] | Δ BPM [dB] | Δ Gesamt [dB] |
| ---: | ---: | ---: | ---: | ---: |
| 36 | 80 | 0.111640 | 0.001735 | 0.034920 |
| 72 | 20 | 0.075290 | 0.000372 | 0.022929 |
| 72 | 80 | 0.075294 | 0.000373 | 0.022931 |
| 120 | 80 | 0.048088 | 0.000136 | 0.014542 |
| 240 | 80 | 0.022364 | 0.000033 | 0.006728 |
| 360 | 80 | 0.013211 | 0.000014 | 0.003968 |
| 720 | 80 | 0.004284 | 0.000003 | 0.001285 |
| 1440 | 4 | -0.000570 | -0.000000 | -0.000170 |
| 1440 | 8 | -0.000003 | -0.000008 | -0.000006 |
| 1440 | 12 | -0.000000 | 0.000001 | 0.000001 |
| 1440 | 20 | -0.000001 | -0.000001 | -0.000001 |
| 1440 | 32 | -0.000001 | -0.000000 | -0.000000 |
| 1440 | 48 | 0.000000 | 0.000000 | 0.000000 |
| 1440 | 80 | 0.000000 | 0.000000 | 0.000000 |

![Zeitschrittunabhängigkeit bei 80 Beobachtern](acoustic_timestep_independence.png)

![Beobachterunabhängigkeit bei 1440 Zeitschritten pro Umdrehung](acoustic_observer_independence.png)

Die Ergebnisse prüfen die Diskretisierung auf einem festen Meridian (Azimut π). Sie prüfen weder die verbliebene Azimutabhängigkeit des F1A-Modells noch andere Drehzahlen, Blattformen oder Anströmzustände. Die 20 Beobachter der Optimierung bleiben daher als Reserve erhalten.

Reproduktion: `.venv/bin/python examples/analysis/plot_acoustic_discretization.py` im Repository. Die JSON-Datei speichert Zwischenergebnisse; zum vollständigen Neuberechnen diese Datei vor dem Lauf entfernen. PNG und PDF werden aus den gespeicherten Daten erzeugt.

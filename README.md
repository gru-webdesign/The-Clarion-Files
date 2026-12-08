# The Clarion Files – art pipeline

- `art/chars/` – likovi u 4 pogleda (spreda, profil, leđa, 3/4), isečeni iz turnaround listova
- `art/ref/` – reference za IP-Adapter
- `art/pose/` – OpenPose skeleti poza
- `art/jobs/current.json` – trenutni posao; push na `main` pokreće workflow
- `tools/gen.py` – SDXL base 1.0 + T2I-Adapter OpenPose + IP-Adapter Plus, na CPU (GitHub Actions, 20 paralelnih poslova)
- rezultati idu u granu `out`, folder `results/<batch>/`

Modeli: SDXL base 1.0 (CreativeML Open RAIL++-M), TencentARC T2I-Adapter (Apache 2.0), h94 IP-Adapter (Apache 2.0).

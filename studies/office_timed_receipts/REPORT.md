# When waiting actually changes a mobile robot's available evidence

We scheduled one inspection of a fixed map coordinate at a station chosen before reading the current laser, and repeated the query on the same recorded OpenLORIS Segway path four or twelve seconds later. The earlier protocol fixed 420 office work orders, of which 174 had both candidate stations. Every one of these 174 enters every delay treatment. The original acquisition was not conditional on having a sign. At each acquired time, three native Hokuyo sweeps were projected using the contemporaneous measured poses. The charge represents deferring a requested scan while the vehicle continues its recorded movement. The data contain no counterfactual route or intervention on the physical vehicle's radio.

| After original station | Fully recorded pairs | Distinct physical windows / visits | Signed before / after within those pairs | Lost / gained / opposite sign / same sign / open both |
| --- | ---: | ---: | ---: | ---: |
| 4 s | 137 | 19 / 4 | 89 / 53 | 60 / 24 / 5 / 24 / 24 |
| 12 s | 73 | 14 / 3 | 54 / 8 | 49 / 3 / 2 / 3 / 16 |

The 12-s contrast corresponds to a mean timestamp difference of 11.995 s and mean displacement of 2.71 m on the matched jobs. The other 101 jobs hit the end of the available recording. They cannot establish a physical disappearance of evidence. The 4-s matched displacement was 0.89 m; 37 scheduled reads fell past the recording. Multiple target questions reuse the same sweeps. Counts describe those queries and recordings rather than 174 independent motions.

On the full 174-work-order denominator an immediately buffered and correctly dated earlier laser packet contains 114 determinate signs (45 corroborated, 8 opposed, 61 unconfirmed by the existing regional D435i rule). With the 12-s delay only eight late signs are recorded (3 corroborated, 1 opposed, 4 unconfirmed). A copied early sign can still answer what the laser saw earlier; it cannot serve as a 12-second-later acquisition. The independently acquired regional D435i evidence is separated in time and may disagree with the laser. The correct primary comparison for a change in sensing opportunity is the completely observed 73-row panel above.

A separately implemented per-beam range test decoded 166 distinct scan payloads to recompute all three margin rules on 384 valid triplets, yielding 1,152 matched decisions. The protocol provides all missing and censored categories. Reproduction starts from the v7 registered-ray native cache (sampling.json, truth.zip, indices, chunks), fetches the additive original-author bag chunks and keeps detailed source data local.

    python3 run.py plan /path/to/registered-ray-cache /path/to/extra-chunks
    python3 run.py acquire /path/to/registered-ray-cache /path/to/extra-chunks
    python3 run.py score /path/to/registered-ray-cache /path/to/extra-chunks
    python3 audit.py /path/to/registered-ray-cache /path/to/extra-chunks

[OpenLORIS-Scene recordings and acquisition conditions](https://lifelong-robotic-vision.github.io/dataset/scene.html)

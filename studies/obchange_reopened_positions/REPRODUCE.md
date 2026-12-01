# Reproducing the HSR follow-up experiment

Download the publisher's ObChange.zip (1,054,606,853 bytes). The extractor refuses any file with a different published MD5. The protocol and native-ray extension were fixed separately before opening the new labels. Directory listings from a sparse archive are insufficient to run the study. The retained numerical files may be rebuilt locally from the original. NumPy, SciPy and Python 3 are required.

```sh
curl -fL --continue-at - -o ObChange.zip 'https://researchdata.tuwien.ac.at/api/records/y3ggy-hxp10/files/ObChange.zip/content'
python3 extract.py ObChange.zip
python3 replay.py
python3 search.py
python3 audit.py
```

The optional raw RGB-D remeasurement uses two full unmodified ROS1 recording members of Kitchen.zip, about 4.6 GB uncompressed. fetch_kitchen.py verifies the original ZIP central-directory size and CRC, then reads each member by exact HTTP byte ranges. Install rosbags==0.11.11 for native decoding. Point measurements are compared with real depth returns independently of the second visit's named annotations.

```sh
python3 fetch_kitchen.py /tmp/obchange-kitchen
python3 native_rays.py ObChange.zip /tmp/obchange-kitchen/scene2.bag /tmp/obchange-kitchen/scene3.bag
```

The source is Edith Langer's [ObChange dataset](https://researchdata.tuwien.ac.at/records/y3ggy-hxp10). The original paper describes the HSR recordings, inter-visit object rearrangements, and reconstruction of each surface. [Where Does It Belong?](https://doi.org/10.3389/frobt.2022.828732) The more recent work on persistence learning uses the same rooms to test calibrated priors. Its prediction-only task and our follow-up decision have different targets. [HiPer paper](https://arxiv.org/abs/2611.07662) and [official code](https://github.com/pairs-lab/HiPer).

Run the retained-coordinate and raw-source controls from this directory after replay and the depth measurements. The source verifier uses the same pinned rosbags version. The native_sources.json exhibit records the CRC from the publisher's Kitchen.zip central directory and the decoded SHA-256 of the two original members. Inputs are approximately 1.05 GB for ObChange.zip and 4.61 GB for the two decoded bags. The kitchen downloader requires more bandwidth for compressed members, and its temporary disk use depends on buffering.

```sh
sha256sum -c source_implementation.sha256
python3 cache.py
python3 source_audit.py ObChange.zip /tmp/obchange-kitchen
python3 public_numbers.py --check
```

PUBLIC_FILES.txt is a relative-path list of code, frozen protocols, checksums and small aggregate exhibits. Household point clouds, fine person-entered coordinates, frame-level votes, byte-range caches and original recordings are obtained only from the authors' archive or regenerated locally. SOURCE_NOTES.md documents two publisher-format reader corrections.

The optional chips-can example draws three registered HSR point cloud projections from the original ObChange.zip and verifies the first ROS message timestamp of each BigRoom revisit. The clock check downloads three 128 KiB byte ranges. It reconstructs the clouds and produces a labeled PDF and PNG locally.

```sh
python3 make_hsr_bigroom.py /path/to/ObChange.zip --check-clocks --outdir /path/to/example-figure
```

The underlay derives from Edith Langer's *ObChange Dataset*, TU Wien 2022, CC BY 4.0. The annotations, projection, centroids and displacement intervals are computed for the illustrated work orders. [Dataset and original data](https://doi.org/10.48436/y3ggy-hxp10) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

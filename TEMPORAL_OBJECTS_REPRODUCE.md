# Verify temporal object statements on Robot@Home

From the root of this project run:

```sh
python3 reproduce_temporal_objects.py
```

The default uses only Python's standard library and anonymous aggregate frequencies. No images, model weights or internet connection are needed. The first-party checker reconstructs the outputs for all three dated contracts, verifies that every exact output agrees for every possible value of the unread records, and recomputes signed query charges with two fee schedules. The auxiliary category table gives aggregate source sign transitions at 50%, 75% and 90% annotation coverage, and unique-table or full-mask access counts under persistent caching. Each histogram row represents an aggregate count, without a household identifier, room name, image, mask or spatial coordinate.

The primary session-2 to session-3 panel has 44 registered views, eight categories and 1,056 dated work orders. Of these, 663 are determinate against the source annotation service, with 393 unresolved. The archive-RGB policy requires 1,546 signed record requests at equal fees; the strong class-frequency ordering uses 1,566. When every work order is submitted as one batch, every exact order touches the same 704 distinct target records and 88 masks. The overlapping session-1 to session-3 panel has 1,008 work orders, of which 415 are determinate. In that panel, archive RGB requires 1,709 requests versus 1,698 using class frequencies. No dataset channels can establish existence outside the camera field. [Full research report](studies/temporal_object_records/REPORT.md).

## Regenerate the statistics from original, locally held observations

Obtain the authors' file `Robot@Home-dataset_labelled-rgbd-data_plain-text_all.tgz` (5,782,381,851 bytes) from the original release. Its SHA-256 is `a1dac6726d4eaf7f315791e7d760cb0156f40601b165b2d4a65223494741dc54` and MD5 is `e562d4e494a5ac1c83ef0edd6a768f90`. Decompress it with `gzip -dc` to a local random-access tar (about 16 GB). The script checks the complete uncompressed tar SHA-256 before analysis. The release materials deliberately include neither that archive nor the trained model. [Authors' original public release](https://zenodo.org/records/3901564).

```sh
python3 reproduce_temporal_objects.py --source-tar /path/to/source.tar --work ./private-temporal-reconstruction --python /path/to/pytorch-environment/bin/python
```

The source option rebuilds both geometry panels from raw grayscale/depth files and separate correspondence validation, retrains the RGB classifier from the other four dwellings, replays each paid target lookup, and independently decodes the native masks. The native environment used Python 3.10, PyTorch 2.6.0, torchvision 0.21.0, the original ImageNet-1K ResNet-18 weights `resnet18-f37072fd.pth`, NumPy, SciPy, scikit-learn, OpenCV and Pillow. The model path may download the standard weights directly through torchvision. A CUDA card is helpful. Different numerical environments can change a marginal fitted decision, in which case the precise numerical mismatch is reported. Keep the native working directory private because it contains local indices into the original observations. Each full rebuild must match five reference digests and writes `reproduction.json` under that directory.

## Source and distribution

Robot@Home was collected by Ruiz-Sarmiento, Galindo and González-Jiménez at the University of Málaga. The original Zenodo v1 deposit lists CC BY 4.0; the data archive's license text specifies GPLv3 and asks commercial users to contact the authors. Obtain native files and permissions from the authors. This supplement shares self-written procedures, aggregate numerical tables and file digests. The default distribution excludes native imagery, per-pixel or per-frame annotations, frames, geometry, physical trajectories, participant identifiers, fitted weights and third-party neural weights. The machine names embedded in source-directory selection code identify the authors' published data splits. [Original research paper](https://journals.sagepub.com/doi/10.1177/0278364917695640) · [Dataset authors' collection and label-generation documentation](https://mapir.isa.uma.es/robothome-dataset/) · [Original terms](https://zenodo.org/records/3901564) · [Torchvision ResNet-18](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html).

# Third-party notices

## TensorFlow Lite

- Component: `org.tensorflow:tensorflow-lite:2.14.0` from Maven Central.
- License: Apache License 2.0.
- Source: https://github.com/tensorflow/tensorflow

## SSD MobileNet COCO model

- Files: `detect.tflite`, `labelmap.txt` (quantized SSD MobileNet v1, COCO).
- Official download: https://storage.googleapis.com/download.tensorflow.org/models/tflite/coco_ssd_mobilenet_v1_1.0_quant_2018_06_29.zip
- ZIP SHA-256: `a809cd290b4d6a2e8a9d5dad076e0bd695b8091974e0eed1052b480b2f21b6dc`
- `detect.tflite` SHA-256: `e4b118e5e4531945de2e659742c7c590f7536f8d0ed26d135abcfe83b4779d13`
- `labelmap.txt` SHA-256: `c7e79c855f73cbba9f33d649d60e1676eb0a974021a41696d1ac0d4b7f7e0211`
- License: Apache License 2.0, as published for TensorFlow detection models.
- The model binary is not committed to the proposed source repository. The Gradle
  build downloads the official ZIP and verifies all hashes before packaging.

## Application icon

The launcher icon was generated for this project and is distributed under the same
license as Filo Vision unless the author chooses otherwise.

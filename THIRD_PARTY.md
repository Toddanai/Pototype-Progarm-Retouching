# Third-party components and model sources

PortraitLab is a local personal-use prototype. It is not affiliated with Evoto. The application combines its own processing/UI with installed third-party packages and pretrained skin-retouching, skin-mask, and face-detection models.

## Neural skin-retouching model

- Original ModelScope model: [iic/cv_unet_skin_retouching_torch](https://www.modelscope.cn/models/iic/cv_unet_skin_retouching_torch/).
- ModelScope-free ONNX adaptation and technical reference: [aoguai/skin-retouching-onnxruntime](https://github.com/aoguai/skin-retouching-onnxruntime).
- Pre-exported model download source: [aoguai/LiYing — LiYingModel release](https://github.com/aoguai/LiYing/releases/tag/LiYingModel).

| Local model | Size in bytes | SHA-256 |
|---|---:|---|
| `models/retouch_generator.onnx` — ABPN generator | 53,567,838 | `b09583dc09d9e72d97869ffbe0bdb7d251912271ac4f00e94d2d911410819c1c` |
| `models/skin_retouch_mask.onnx` — skin mask | 102,544,002 | `d5b2a94201849f24ab4c38f2c56d52b1df6a2e6dd178f0f94e25f21997e5a16a` |

Research credit:

Biwen Lei, Xiefan Guo, Hongyu Yang, Miaomiao Cui, Xuansong Xie, and Di Huang. *ABPN: Adaptive Blend Pyramid Network for Real-Time Local Retouching of Ultra High-Resolution Photo*. CVPR 2022, pp. 2108–2117.

The adaptation author's [upstream report](https://github.com/aoguai/skin-retouching-onnxruntime/blob/master/docs/UPSTREAMS.md) states that the original skin-retouching model card lists Apache License 2.0. The dynamic original card was not independently available to read while preparing this notice, and the licensing of the exact exported artifact has not been independently confirmed. The adaptation repository also says that upstream weights, model cards, and third-party implementations retain their own terms. Verify the original model's terms and preserve the required notices before publishing a product or redistributing a model package. Do not infer model licensing from a repository's code license.

The generator and skin-mask model are used. The app's small-spot cleanup is a classical image-processing operation, and does not use the upstream local blemish/inpainting networks.

## YuNet face detector

- Official source: [OpenCV Zoo YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet).
- Model download: [face_detection_yunet_2023mar.onnx](https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx).
- Local file: `models/face_detector.onnx`, 232,589 bytes.
- SHA-256: `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4`.
- [Official model-folder license](https://github.com/opencv/opencv_zoo/blob/main/models/face_detection_yunet/LICENSE): MIT; copyright (c) 2020 Shiqi Yu. Retain the upstream notice with redistributed copies.

## Hair segmentation for automatic flyaway selection

- Publisher and inference contract: [yakhyo/face-parsing](https://github.com/yakhyo/face-parsing), BiSeNet with ResNet18 backbone, trained on CelebAMask-HQ.
- Publisher's weights: [resnet18.onnx](https://github.com/yakhyo/face-parsing/releases/download/weights/resnet18.onnx), saved as `models/hair_face_parser.onnx`.
- SHA-256: `0d9bd318e46987c3bdbfacae9e2c0f461cae1c6ac6ea6d43bbe541a91727e33f`.
- Size: 53,205,364 bytes.
- RGB 512 × 512, ImageNet normalization, 19 output classes; hair uses softmax class 17.
- Publisher repository license: MIT, copyright (c) 2024 Yakhyokhuja Valikhujaev. The complete notice is retained as `models/LICENSE_face_parsing.txt`. Training data has its own terms; this personal app does not bundle the training dataset or train new weights.

The neural parser locates the main hair body. In version 0.6 it is combined with MODNet photographic matting and the app's exterior-strand selection. The parser itself is not a flyaway-removal model. Photographs stay local.

## Fine hair boundary: MODNet photographic

- Original research and pretrained photographic model: [ZHKKKe/MODNet](https://github.com/ZHKKKe/MODNet), *Is a Green Screen Really Necessary for Real-Time Portrait Matting?*, AAAI 2022.
- ONNX export publisher: [yakhyo/modnet](https://github.com/yakhyo/modnet); [published download and hash registry](https://github.com/yakhyo/uniface/blob/main/uniface/constants.py).
- Local file `models/hair_matte_modnet.onnx`, 25,969,398 bytes.
- SHA-256 `5069a5e306b9f5e9f4f2b0360264c9f8ea13b257c7c39943c7cf6a2ec3a102ae`.
- RGB float32 NCHW, normalized to -1..1, spatial dimensions divisible by 32; output portrait alpha 0..1. Expanded head crops improve the resolution of small hair boundaries.
- The original project states that its code and models use Apache 2.0. The export repository also supplies Apache 2.0. The license text is retained in `models/LICENSE_hair_neural_Apache2.txt`; no model weights were modified.

Alpha describes foreground opacity and does not decide which hair is unwanted. The app combines it with semantic hair, body/face protection, connected strand evidence and accessory color protection. Version 0.8 applies full opacity to the detected support at strength 100 instead of internally retaining part of a detected strand; lower user strengths still blend intentionally. It does not remove hair on the face automatically.

## Background reconstruction: LaMa

- Original research: [advimman/lama](https://github.com/advimman/lama), *Resolution-robust Large Mask Inpainting with Fourier Convolutions*, WACV 2022.
- Distributed artifact: [official OpenCV Zoo LaMa folder](https://github.com/opencv/opencv_zoo/tree/main/models/inpainting_lama), whose README identifies the [Carve ONNX export](https://huggingface.co/Carve/LaMa-ONNX) as its model source and states Apache 2.0 for the folder.
- Local file `models/hair_inpaint_lama.onnx`, 92,591,623 bytes.
- SHA-256 `7df918ac3921d3daf0aae1d219776cf0dc4e4935f035af81841b40adcf74fdf2`.
- This particular export follows the official OpenCV Zoo demo's BGR input /255 and BGR output 0..255, using 512 x 512 `image` and binary `mask` inputs. PortraitLab runs the artifact through ONNX Runtime CPU and does not require OpenCV 5.
- Apache 2.0 license text is included in `models/LICENSE_hair_neural_Apache2.txt`; the model artifact is unmodified.

Overlapping context windows reconstruct the background. Foreground can be hidden from the inference context to reduce the tendency to extend hair into the repair. Only actual selected pixels are composited into the output. When a fitted smooth background color field passes residual checks, it is used for that window instead of LaMa to avoid generative color halos on studio backdrops. Neither model is a dedicated trained flyaway-removal model, and this app has not trained new weights from the user's photographs.

Version 0.7 removes the hair brush entirely. Old painted settings and coordinates are ignored. Automatic selection keeps the original MODNet subject exclusion and unions the detailed silhouette; the final compositor restores all protected and unselected pixels from the pre-hair image.

Version 0.8 adds native-resolution local background continuation and an original local exemplar search before the LaMa fallback. Opposing observed samples preserve coherent scene contours; gradient-tensor coherence identifies ambiguous crossing texture. Texture candidates are tested on at least 40 observed neighboring samples and rejected above 3 RGB levels RMS. Foreground context, all selected pixels, and uncertain strands cannot be donors. This implementation is not the published PatchMatch algorithm and does not redistribute its source. Related research reviewed: [original PatchMatch paper and author project](https://pixl.cs.princeton.edu/gfx/pubs/Barnes_2009_PAR/index.php). The new methods use the same final subject write barrier and do not weaken its exclusion.

## Detailed portrait and hair edges (version 0.7)

- Research: [ZhengPeng7/BiRefNet](https://github.com/ZhengPeng7/BiRefNet), [portrait weights](https://huggingface.co/ZhengPeng7/BiRefNet-portrait); MIT, copyright (c) 2024 ZhengPeng. Full notice in `models/LICENSE_birefnet_MIT.txt`.
- ONNX conversion: [ONNX Community BiRefNet Portrait](https://huggingface.co/onnx-community/BiRefNet-portrait-ONNX), revision `96826902cfff63c7a13303f16fcd7327440551c0`, `onnx/model_fp16.onnx`; unmodified, saved as `hair_matte_birefnet_portrait.onnx`, 489,666,272 bytes.
- SHA-256 `4c05930c0b6f1418d02eb1de81c46fe37638ba54f5a93adeb5c674521db10110`.
- This exact export has float32 RGB input `[1,3,1024,1024]` using ImageNet normalization and float32 **logits** `[1,1,1024,1024]`; sigmoid is applied by the app. The FP16 label refers to internal precision. Input/output shape, actual output range, and inference have been checked locally.
- Fine-edge research: [HUST Vision Lab ViTMatte](https://github.com/hustvl/ViTMatte), [small Composition-1k weights](https://huggingface.co/hustvl/vitmatte-small-composition-1k); published weights Apache 2.0, source repository MIT. Apache text retained in `models/LICENSE_hair_neural_Apache2.txt`.
- ONNX conversion: [Xenova ViTMatte small](https://huggingface.co/Xenova/vitmatte-small-composition-1k), `onnx/model.onnx` at revision `5e04250`, saved as `hair_matte_vitmatte.onnx`, 103,885,865 bytes.
- SHA-256 `bf28d2e0be2c073286e88d60ad649d7123da2749a2d99133fd1098d5887e0225`.
- ViTMatte input is float32 NCHW RGB normalized by mean/std .5/.5 followed by a 0/.5/1 trimap channel. The trimap is automatically generated from portrait alpha; no user painting. Spatial inputs are padded to multiples of 32. Native-resolution overlapping 512px tiles bound memory usage, restricted to uncertain hair boundaries. Output alpha is not sigmoid-transformed again.

These are matting models, not dedicated trained flyaway-removal models. The app adds thin alpha-filament and photographic strand tests before authorizing LaMa. No whole hair mask is erased, and no generative model may change protected subject pixels. All photograph inference is local. We have not trained a new model from the reference dataset.

An earlier trial of the author's BiRefNet HR-matting ONNX (2048x2048, SHA-256 `45b7d92ce0e2e75e1c8a564a9e84c87ac9da7f4315d2deeef3674864e809aef3`) exceeded available allocation on this machine, including a reduced-memory CPU session. It is not used or redistributed in the app archive; its research download is retained separately on the local machine.

## Local reference profile

The reference-style JSON contains numeric tone-calibration settings derived locally from the user's 53 Before/After pairs. It is not newly trained neural-network weights. Reference photographs are not included in the app package and are not uploaded for processing.

## Python packages

Versions tested for this app are listed in `requirements.txt`. Their license notices are included in the respective installed package distributions; this list does not replace them.

| Component | Project / license reference |
|---|---|
| PySide6 Essentials / Qt for Python | [Qt for Python licensing](https://doc.qt.io/qtforpython-6/licenses.html) |
| NumPy | [NumPy license](https://numpy.org/doc/stable/license.html) |
| Pillow | [Pillow license](https://pillow.readthedocs.io/en/stable/about.html#license) |
| OpenCV / opencv-python-headless, including bundled Haar cascade data | [OpenCV licensing](https://opencv.org/license/), [Python package project](https://github.com/opencv/opencv-python) |
| ONNX Runtime | [ONNX Runtime license](https://github.com/microsoft/onnxruntime/blob/main/LICENSE) |

Installation also pulls package dependencies such as shiboken6, protobuf, flatbuffers, and packaging. Their upstream notices remain applicable. Python itself is supplied by the user's existing Python installation or the available local runtime; it is not bundled in this source folder.

# Dataset preparation

## Source

Download [MosMed-L: Lung CT Image Dataset](https://www.kaggle.com/datasets/quinn777/mosmedlm), derived from MosMedData. The dataset contains 5,550 grayscale PNG images (five slices per CT study) from 1,110 studies. The source images use lung-window settings of width 1,500 HU and level −600 HU. See the original [MosMedData paper](https://doi.org/10.48550/arXiv.2005.06465).

Images are not included in this repository. Obtain them from the original provider and follow its usage terms.

## Preprocessing and partitioning

Resize the source 512 × 512 grayscale images to 352 × 352 using bilinear interpolation. Store the reference images as 8-bit grayscale images. Normalize intensities to [0, 1] when loading them for the network. Do not apply HU windowing again to the already windowed PNG images.

Partition at the patient level into 70% training, 10% validation and 20% testing, with no patient overlap. The reduced dataset retains two randomly selected slices per patient from the preprocessed full dataset using seed 123. Both versions use the same patient partitions.

| Split | Patients | Full (5 slices/patient) | Reduced (2 slices/patient) |
|---|---:|---:|---:|
| Training | 777 | 3885 | 1554 |
| Validation | 111 | 555 | 222 |
| Testing | 222 | 1110 | 444 |
| Total | 1110 | 5550 | 2220 |

The full dataset is used for the SR comparative experiments. The reduced dataset is used for denoising, motion deblurring and all architectural ablation experiments.

Exact reproduction requires the original patient assignments, slice selections and stored LR inputs. A seed and split ratios alone do not uniquely specify these assignments. If original split manifests are unavailable, a newly generated split is a replication under the same protocol rather than the identical experimental dataset.

## Directory layout

Create the following directories locally relative to the repository root:

```text
Dataset/
├── README.md
├── train/                  # Reduced: 1554 reference images
├── val/                    # Reduced: 222 reference images
├── test/                   # Reduced: 444 reference images
└── Full/
    ├── train/              # Full: 3885 reference images
    ├── val/                # Full: 555 reference images
    └── test/
        ├── images/         # Full: 1110 reference images
        └── LR_test_88/      # Full: 1110 paired LR images
```

Keep test images directly inside their specified image directories (not nested subdirectories). Use unique filenames. Each reduced test image must retain the filename and pixel values of its corresponding full reference image. Each stored SR LR image must have the same filename as its HR counterpart.

## Degradation protocols

| Task | Training | Testing |
|---|---|---|
| SR ×4 | On-the-fly bicubic downsampling; paired 88 × 88 LR and 352 × 352 HR inputs/targets | Stored 88 × 88 LR images paired with 352 × 352 HR images |
| Denoising | Zero-mean Gaussian noise, sigma uniformly sampled from [0, 25] on the 8-bit scale | Sigma = 25; noise seed = 123 + sorted image index |
| Motion deblurring | Random linear motion length 3–15 and angle in [0, 180) degrees | Length = 15; angle in [0, 180) degrees; seed = 12345 + sorted image index |

For denoising and deblurring, training uses random 88 × 88 patches and validation uses center crops. Validation uses sigma 25 or motion length 15, respectively. Test evaluation uses full 352 × 352 reference images. The motion kernel is normalized and applied with OpenCV `BORDER_REFLECT_101`. The Gaussian noise is generated in normalized intensity space and clipped to [0, 1]. The test index starts at zero, using the sorted image paths. Keep the filenames and ordering unchanged to preserve the per-image degradations.

For SR, generate and store bicubic ×4 LR test images from the full HR test set. Use the original stored LR images when available; exact pixel agreement depends on the original resizing implementation and rounding convention. The evaluation cell verifies LR dimensions and pixel equality between reduced HR images and their full-set counterparts.

## Evaluation settings

The default notebook paths target the reduced dataset. For the full SR comparison, use `Dataset/Full/train`, `Dataset/Full/val` and `Dataset/Full/test/images`, with the corresponding count checks changed to 3885, 555 and 1110. The SR LR path remains `Dataset/Full/test/LR_test_88`.

PSNR and SSIM are computed on 8-bit grayscale images without border cropping or luminance conversion. LPIPS (AlexNet) and DISTS use three-channel representations of the normalized grayscale images with metric-specific normalization. Metrics are summarized across test images using the mean and sample standard deviation (ddof = 1).

Do not commit the image directories or generated restoration images to GitHub.

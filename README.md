# CD-ViTemp

CD-ViTemp is a cross-domain few-shot video object detector which is base-trained only on still images (COCO) and is then adapted to novel object classes in unseen video domains using a few labeled instances. No base training is performed on the target video datasets. CD-ViTemp builds on CD-ViTO [[1]](#references) and differs from it in two respects: it addresses image-to-video domain adaptation, and it introduces two components designed for the video domain:

- **Degradation-aware fine-tuning (DAFT).** Degraded and transformed copies of the support shots take part in few-shot fine-tuning, so the model learns to give unreliable instance features a lower weight when the class prototypes are formed.
- **Online prototype adaptation (OPA).** During inference, features of high-confidence detections are kept in a class-wise memory and blended into the fine-tuned prototype, which lets the prototype follow appearance changes across frames without supervision.

Detection performance is reported with mAP, which averages the precision over the IoU thresholds from 0.50 to 0.95, and with AP<sub>50</sub> and AP<sub>75</sub>, the average precision at IoU thresholds of 0.50 and 0.75.

## N-way K-shot Performance

CD-ViTemp is evaluated on FSVOD-500 and FSYTV-40 under the N-way K-shot protocol. The table below gives the AP<sub>50</sub> and AP<sub>75</sub> scores for the 1-shot and 5-shot settings. The "Temp." column shows whether a method uses information across frames. FSVOD [[4]](#references), FTFSVid [[5]](#references) and OA-Video OWL-ViT [[6]](#references) are base-trained on the training split of the target video dataset, and their scores are taken from [4], [5] and [6]. CD-ViTO and CD-ViTemp are base-trained only on COCO, and CD-ViTO is re-evaluated in the same experimental setup. "–" indicates an unavailable result.

<table>
<tr><th rowspan="3">Method</th><th rowspan="3">Temp.</th><th colspan="4">FSVOD-500</th><th colspan="4">FSYTV-40</th></tr>
<tr><th colspan="2">K=1</th><th colspan="2">K=5</th><th colspan="2">K=1</th><th colspan="2">K=5</th></tr>
<tr><th>AP<sub>50</sub></th><th>AP<sub>75</sub></th><th>AP<sub>50</sub></th><th>AP<sub>75</sub></th><th>AP<sub>50</sub></th><th>AP<sub>75</sub></th><th>AP<sub>50</sub></th><th>AP<sub>75</sub></th></tr>
<tr><td>FSVOD <a href="#references">[4]</a></td><td align="center">✓</td><td align="center">29.4</td><td align="center">21.4</td><td align="center">36.8</td><td align="center">26.2</td><td align="center">18.6</td><td align="center">12.1</td><td align="center">21.9</td><td align="center">16.1</td></tr>
<tr><td>FTFSVid <a href="#references">[5]</a></td><td align="center">✓</td><td align="center">–</td><td align="center">–</td><td align="center">41.9</td><td align="center">–</td><td align="center">–</td><td align="center">–</td><td align="center">42.9</td><td align="center">–</td></tr>
<tr><td>OA-Video OWL-ViT <a href="#references">[6]</a></td><td align="center">✓</td><td align="center"><b>39.1</b></td><td align="center"><b>28.9</b></td><td align="center">42.9</td><td align="center">32.1</td><td align="center">26.2</td><td align="center">19.7</td><td align="center">29.8</td><td align="center">23.5</td></tr>
<tr><td>CD-ViTO <a href="#references">[1]</a></td><td align="center">✗</td><td align="center">30.06</td><td align="center">20.77</td><td align="center">52.84</td><td align="center">38.86</td><td align="center">32.85</td><td align="center">21.63</td><td align="center">62.93</td><td align="center">43.85</td></tr>
<tr><td>CD-ViTemp</td><td align="center">✓</td><td align="center">32.45</td><td align="center">22.63</td><td align="center"><b>54.36</b></td><td align="center"><b>40.52</b></td><td align="center"><b>33.16</b></td><td align="center"><b>22.06</b></td><td align="center"><b>65.30</b></td><td align="center"><b>46.72</b></td></tr>
</table>



https://github.com/user-attachments/assets/4f512775-365a-45fe-91f8-d00e4af6df36


**Video 1:** CD-ViTemp detections on the *lesser panda* sequence of FSVOD-500. CD-ViTemp (yellow), ground truth (green), CD-ViTO (blue).

## 1-way 1-shot Performance on Long-term Video Sequences

On VOT-LT2020, the target object of each video is treated as a novel class under a 1-way 1-shot protocol. CD-ViTemp is fine-tuned using only the first frame annotation and evaluated on all subsequent frames.





https://github.com/user-attachments/assets/3eeca7f6-3bc5-4ccc-8970-bfe97abc930c



**Video 2:** CD-ViTemp detections on the *car16* sequence of VOT-LT2020, on which it reaches 15.51 mAP and 44.92 AP<sub>50</sub>. The video is played at two thirds of the original speed, and the U-turn of the car (frames 230 to 430) at one third. CD-ViTemp (yellow), ground truth (green), CD-ViTO (blue).



https://github.com/user-attachments/assets/4d78a1f2-2f37-47c9-8dae-a02d3f5796d0


**Video 3:** CD-ViTemp detections on the *sitcom* sequence of VOT-LT2020, on which it reaches 23.12 mAP and 53.26 AP<sub>50</sub>. The video is played at two thirds of the original speed. CD-ViTemp (yellow), ground truth (green), CD-ViTO (blue), DAFT only (magenta), OPA only (cyan).

https://github.com/user-attachments/assets/677a1625-f8cb-4d33-82cb-2a72234c2ee6


**Video 4:** CD-ViTemp detections on the *dog* sequence of VOT-LT2020, on which it reaches 20.67 mAP and 55.82 AP<sub>50</sub>. The video is played at two thirds of the original speed. CD-ViTemp (yellow), ground truth (green), CD-ViTO (blue), CD-BHRL-OTU (red).

### Robustness to object exits

The table below reports the 1-way 1-shot performance on a subset of VOT-LT2020 videos having target object exits and entrances. An exit is the target leaving the view and an entrance is its reappearance. #Frm is the length of the sequence, #NoObj is the number of frames in which the target object is absent and #Exits is the number of target object exits and entrances. Scores are computed by excluding the non-object frames, and Mean is the frame-weighted average. All methods are evaluated in the same experimental setup.

<table>
<tr><th rowspan="2">Sequence</th><th rowspan="2">#Frm</th><th rowspan="2">#NoObj</th><th rowspan="2">#Exits</th><th colspan="2">CD-BHRL-OTU <a href="#references">[3]</a></th><th colspan="2">CD-ViTO <a href="#references">[1]</a></th><th colspan="2">CD-ViTemp</th></tr>
<tr><th>mAP</th><th>AP<sub>50</sub></th><th>mAP</th><th>AP<sub>50</sub></th><th>mAP</th><th>AP<sub>50</sub></th></tr>
<tr><td>liverRun</td><td align="center">29700</td><td align="center">3423</td><td align="center">27</td><td align="center">30.83</td><td align="center">80.57</td><td align="center">59.86</td><td align="center">90.94</td><td align="center"><b>61.60</b></td><td align="center"><b>96.73</b></td></tr>
<tr><td>horseride</td><td align="center">14485</td><td align="center">236</td><td align="center">2</td><td align="center">8.49</td><td align="center">22.08</td><td align="center">15.78</td><td align="center">40.69</td><td align="center"><b>16.81</b></td><td align="center"><b>43.52</b></td></tr>
<tr><td>following</td><td align="center">12509</td><td align="center">3478</td><td align="center">164</td><td align="center">43.93</td><td align="center"><b>89.11</b></td><td align="center"><b>45.08</b></td><td align="center">83.37</td><td align="center">39.33</td><td align="center">79.62</td></tr>
<tr><td>carchase</td><td align="center">9928</td><td align="center">1268</td><td align="center">27</td><td align="center">12.94</td><td align="center">41.20</td><td align="center">18.51</td><td align="center">55.61</td><td align="center"><b>18.67</b></td><td align="center"><b>55.83</b></td></tr>
<tr><td>longboard</td><td align="center">7059</td><td align="center">1570</td><td align="center">18</td><td align="center"><b>43.00</b></td><td align="center"><b>77.51</b></td><td align="center">28.91</td><td align="center">71.53</td><td align="center">28.70</td><td align="center">70.88</td></tr>
<tr><td>boat</td><td align="center">7524</td><td align="center">2121</td><td align="center">10</td><td align="center">43.18</td><td align="center">60.70</td><td align="center"><b>47.66</b></td><td align="center"><b>79.25</b></td><td align="center">46.93</td><td align="center">78.09</td></tr>
<tr><td>group3</td><td align="center">5527</td><td align="center">205</td><td align="center">5</td><td align="center"><b>38.42</b></td><td align="center"><b>82.01</b></td><td align="center">7.71</td><td align="center">27.36</td><td align="center">10.24</td><td align="center">33.72</td></tr>
<tr><td>volkswagen</td><td align="center">8576</td><td align="center">3435</td><td align="center">9</td><td align="center">1.68</td><td align="center">10.43</td><td align="center">2.16</td><td align="center">12.74</td><td align="center"><b>5.85</b></td><td align="center"><b>32.79</b></td></tr>
<tr><td>person19</td><td align="center">4357</td><td align="center">351</td><td align="center">6</td><td align="center"><b>57.74</b></td><td align="center"><b>72.13</b></td><td align="center">41.36</td><td align="center">68.03</td><td align="center">42.69</td><td align="center">70.95</td></tr>
<tr><td>Mean</td><td align="center"></td><td align="center"></td><td align="center"></td><td align="center">28.16</td><td align="center">61.33</td><td align="center">35.89</td><td align="center">65.91</td><td align="center"><b>36.39</b></td><td align="center"><b>69.49</b></td></tr>
</table>



https://github.com/user-attachments/assets/9f69e7fc-9256-4e95-84ed-26dfa3cd8100


**Video 5:** CD-ViTemp and CD-ViTO on frames 2600 to 3000 of the *volkswagen* sequence of VOT-LT2020. The target leaves the view at frame 2715 and returns at frame 2850. Frames in which the target is absent are not evaluated, so no boxes are drawn on them. Over the whole sequence, CD-ViTemp reaches 32.79 AP<sub>50</sub> and CD-ViTO 12.74. The video is played at one third of the original speed. CD-ViTemp (yellow), ground truth (green), CD-ViTO (blue).



https://github.com/user-attachments/assets/ab331873-d3bb-4ac9-b275-48d9e01c170f


**Video 6:** CD-ViTemp and CD-BHRL-OTU on the *boat* sequence of VOT-LT2020. The target leaves the view at frame 3064 and returns at frame 3673 from a different viewpoint. The frames in between are skipped in the video. Over the whole sequence, CD-ViTemp reaches 78.09 AP<sub>50</sub> and CD-BHRL-OTU 60.70. The video is played at one third of the original speed. CD-ViTemp (yellow), ground truth (green), CD-BHRL-OTU (red).

## Code

### Setup

```
git clone https://github.com/msprITU/CD-ViTemp.git
cd CD-ViTemp
bash setup_env.sh
conda activate cdvitemp
```

`setup_env.sh` creates the conda environment and compiles the Detectron2 extensions of this repository:

| Component | Version |
|---|---|
| Python | 3.10 |
| GCC / G++ | 11.4.0 |
| CUDA toolkit | 11.7.1 |
| PyTorch / torchvision | 2.0.1 (cu117) / 0.15.2 |
| xFormers | 0.0.21, built from source |
| OpenCV | opencv-python-headless 4.7.0.72 |

The CUDA extensions are compiled for a Tesla V100 (GPU architecture 7.0) by default. For another GPU, set `TORCH_CUDA_ARCH_LIST` when running the script, for example `TORCH_CUDA_ARCH_LIST=8.6 bash setup_env.sh` for an RTX A6000.

### 1-way 1-shot experiments

#### Data

The 1-way 1-shot experiments use the 50 sequences of [VOT-LT2020](https://www.votchallenge.net/vot2020/dataset.html). The following command downloads and prepares the sequences:

```
python tools/prepare_votlt2020.py
```

The script downloads the annotation files of all sequences (COCO format, JSON) from [Google Drive](https://drive.google.com/drive/folders/1xHhZIGbFfx8LDHHus2ZiL7J8FGFl3169) and the frames from the VOT server (about 18 GB in total). The download links of the frames are in `datasets/votlt2020/videos.txt`. The first frame of a sequence is the 1-shot support image and the remaining frames form the test set:

```
datasets/<sequence>/
    train/                  first frame
    test/                   remaining frames
    annotations/
        1_shot.json         annotation of the first frame
        train.json          same content as 1_shot.json
        test.json           annotations of the remaining frames
```

#### Run

```
bash main_results.sh --dataset VOT
```

With `--dataset VOT`, `main_results.sh` fine-tunes and evaluates CD-ViTemp on the 50 sequences. It starts from the COCO base-trained model of DE-ViT [[2]](#references). The script first downloads the two files of this model (1.3 GB) from [Google Drive](https://drive.google.com/drive/folders/1m-o6w0yysk1KGLezh4AKrvrkonEAEk1U) into `weights/`.

Logs and results are written to `output/`.

The class prototypes used by the configs are provided in `prototypes_init/`, so no extra step is needed. To generate the prototypes of a new dataset from its support images, run `bash build_prototypes.sh`.

### N-way K-shot experiments

The N-way K-shot experiments use the test splits of FSVOD-500 and FSYTV-40 [[4]](#references), which contain 100 and 10 novel classes. The videos of each class are divided into two parts. K support annotations per class are sampled from one part and the model is tested on the other part. The parts are then exchanged, so every video is tested once, and the detections of the two parts are evaluated together.

#### Data

The following commands prepare the two datasets:

```
python tools/prepare_nway.py --dataset FSVOD500
python tools/prepare_nway.py --dataset FSYTV40 --image-root FSYTV-40
```

The script downloads the annotation files of this split (1-shot and 5-shot) from Google Drive ([FSVOD-500](https://drive.google.com/drive/folders/1S-YntNWIdkUil7zM0s1NDK4jwsnxl4pe), [FSYTV-40](https://drive.google.com/drive/folders/1CWiMdE0juFlAbk9qoTrgi1PYkRXNJm_P)) and collects the images they list. For FSVOD-500, the frames are downloaded as well (about 11 GB) from the [Google Drive folder of the dataset](https://drive.google.com/drive/folders/1DDQ81A8yVj7D8vLUS01657ATr2sK1zgC). The frames of FSYTV-40 come from YouTube-VIS and have to be downloaded first; their folder is given with `--image-root`.

#### Run

The following commands fine-tune and evaluate CD-ViTemp:

```
bash main_results.sh --dataset FSVOD500 --shot 5
bash main_results.sh --dataset FSYTV40 --shot 5
```

For each part, `main_results.sh` builds the class prototypes from the support images, fine-tunes the model and tests it video by video. The `--video-aware` option of `tools/train_net.py` resets the online prototype adaptation at every video boundary. The script finally reports the scores over the two parts.

## References

This code builds on [CD-ViTO](https://github.com/lovelyqian/CDFSOD-benchmark) [1] and [DE-ViT](https://github.com/mlzxy/devit) [2].

[1] Fu, Y., Wang, Y., Pan, Y., Huai, L., Qiu, X., Shangguan, Z., Liu, T., Fu, Y., Van Gool, L., Jiang, X.: Cross-domain few-shot object detection via enhanced open-set object detector. In: Proc. ECCV, LNCS, vol. 15116, pp. 247–264 (2024). https://doi.org/10.1007/978-3-031-73636-0_15

[2] Zhang, X., Liu, Y., Wang, Y., Boularias, A.: Detect everything with few examples. In: Proc. CoRL, PMLR, vol. 270, pp. 3986–4004 (2025).

[3] Hanoglu, Y.K., Gunsel, B., Gurkan, F.: Cross-domain one-shot video object detection. In: Proc. EUSIPCO, pp. 641–645 (2025). https://doi.org/10.23919/EUSIPCO63237.2025.11226448 ([code](https://github.com/msprITU/CD-BHRL-OTU))

[4] Fan, Q., Tang, C.-K., Tai, Y.-W.: Few-shot video object detection. In: Proc. ECCV, LNCS, vol. 13680, pp. 76–98 (2022). https://doi.org/10.1007/978-3-031-20044-1_5

[5] Cores, D., Seidenari, L., Del Bimbo, A., Brea, V.M., Mucientes, M.: A fine-tuning approach based on spatio-temporal features for few-shot video object detection. Engineering Applications of Artificial Intelligence 146, 110198 (2025). https://doi.org/10.1016/j.engappai.2025.110198

[6] Kumar, Y., Mishra, A.: Temporal object-aware vision transformer for few-shot video object detection. In: Proc. AAAI, vol. 40, pp. 5764–5772 (2026). https://doi.org/10.1609/aaai.v40i7.37497

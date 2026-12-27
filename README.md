# SEG_Semantic_RealTime_FastSCNN

**Phase 2 item `Fast-SCNN` - S-verification (works + converges on simple data) on FashionLetters36**

Part of the Physical AI Spider Grid (PAI-SG) Phase 2 series of the Statera Working Group. This repository is at the **S level**: one setting, no tuning, seed 777 (other seeds where listed). It shows that the method runs and converges on the controlled data named above; it is not a benchmark, and differences smaller than the seed spread below are not evidence. The detailed verification (D) is added later.

## Status

| item | function (Taxonomy v0.8) | learning paradigm | evidence_level | S verdict (seed 777) | value |
|---|---|---|---|---|---|
| Fast-SCNN | M01 perception.segmentation | supervised | from_scratch | pass | 0.706 mean over 12 seeds (range 0.687 - 0.725) |

## Method

Fast-SCNN (learning-to-downsample, global feature extractor with PPM, feature fusion, classifier; auxiliary head) trained from scratch on FL36_SemSeg (37 classes, 608 px), 30 epochs, batch 8, Adam 1e-3.

Paper: Poudel, Liwicki & Cipolla, Fast-SCNN, BMVC 2019 (arXiv:1902.04502)

## Results (FL36 test, 1,024 images)

| run | seed | S verdict | metric | value | loss first 10 % -> last 10 % | GPU-h | details |
|---|---|---|---|---|---|---|---|
| seg_fastscnn | 777 | pass | mIoU37_FL36Seg | 0.712 | 0.331 -> 0.082 | 0.58 | miou36_objects=0.704, peak_vram_gb=3.720, params=1159834 |
| seg_fastscnn_s778 | 778 | pass | mIoU37_FL36Seg | 0.706 | 0.319 -> 0.081 | 0.58 | miou36_objects=0.698, peak_vram_gb=3.720, params=1159834 |
| seg_fastscnn_s779 | 779 | pass | mIoU37_FL36Seg | 0.699 | 0.339 -> 0.082 | 0.58 | miou36_objects=0.690, peak_vram_gb=3.720, params=1159834 |
| seg_fastscnn_s780 | 780 | pass | mIoU37_FL36Seg | 0.697 | 0.332 -> 0.082 | 0.57 | miou36_objects=0.689, peak_vram_gb=3.720, params=1159834 |
| seg_fastscnn_s781 | 781 | pass | mIoU37_FL36Seg | 0.687 | 0.316 -> 0.083 | 0.57 | miou36_objects=0.679, peak_vram_gb=3.720, params=1159834 |
| seg_fastscnn_s782 | 782 | pass | mIoU37_FL36Seg | 0.708 | 0.325 -> 0.083 | 0.57 | miou36_objects=0.700, peak_vram_gb=3.720, params=1159834 |
| seg_fastscnn_s783 | 783 | pass | mIoU37_FL36Seg | 0.712 | 0.324 -> 0.082 | 0.57 | miou36_objects=0.704, peak_vram_gb=3.720, params=1159834 |
| seg_fastscnn_s784 | 784 | pass | mIoU37_FL36Seg | 0.725 | 0.318 -> 0.082 | 0.57 | miou36_objects=0.718, peak_vram_gb=3.720, params=1159834 |
| seg_fastscnn_s785 | 785 | pass | mIoU37_FL36Seg | 0.698 | 0.327 -> 0.082 | 0.57 | miou36_objects=0.690, peak_vram_gb=3.720, params=1159834 |
| seg_fastscnn_s786 | 786 | pass | mIoU37_FL36Seg | 0.716 | 0.322 -> 0.082 | 0.57 | miou36_objects=0.708, peak_vram_gb=3.720, params=1159834 |
| seg_fastscnn_s787 | 787 | pass | mIoU37_FL36Seg | 0.715 | 0.329 -> 0.082 | 0.57 | miou36_objects=0.708, peak_vram_gb=3.720, params=1159834 |
| seg_fastscnn_s788 | 788 | pass | mIoU37_FL36Seg | 0.698 | 0.331 -> 0.081 | 0.57 | miou36_objects=0.690, peak_vram_gb=3.720, params=1159834 |

S verdict rule: completed; training loss of the last 10 % of the steps <= 0.8 x the first 10 % (1.05 for a fine-tune that starts from a converged model, 0.95-1.0 for adaptation); value >= the job's minimum (stored in `results/<run>/result.json`). `loss.jsonl` holds every step.

## Weights (Release v1.0)

| file | run | SHA-256 |
|---|---|---|
| seg_fastscnn_model.pth | seg_fastscnn | `a2297a4839262eccb5f7076719ac265a6f20dc57b7581460219c4bd0a5d3df1a` |

## Reproduce

```bash
git clone https://github.com/Statera-Workshop/OD_Image_1-Stage_CenterNet od_repo && git -C od_repo checkout f323948   # FL36 generator + detector code
export P2_ROOT=$PWD/p2 P2_OD_REPO=$PWD/od_repo   # FL36: generate with od_repo/data_processing_fl36.py into $P2_ROOT/datasets
cd code && python data_prep.py fl36c && python data_prep.py semseg   # derived FL36-C / FL36_SemSeg
python seg_train.py --model fastscnn --name seg_fastscnn --epochs 30
```

Environment of the results: RTX 4070 Laptop 8 GB, Ubuntu, PyTorch 2.5.1 + CUDA 12.4, torchvision 0.20.1. Detector, data, loss, post-processing and mAP50 come unchanged from Statera-Workshop/OD_Image_1-Stage_CenterNet (commit f323948); `code/` adds only the method and the per-step loss log.

## Limitations

- S level: one seed per row, no hyper-parameter search, short schedules (CenterNet 30 epochs; official 140).
- The data are small and controlled; nothing here is a robot, Jetson or driving-stack result.
- Laptop GPU numbers (time, memory) are for reference only.

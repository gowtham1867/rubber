# Phase 4: DINOv2 Visual Feature Extraction & Defect-Pattern Similarity Report

## 1. Understanding DINOv2 vs. YOLO

**DINOv2** (`facebook/dinov2-base`, Meta AI) is a **self-supervised Vision Transformer (ViT-B/14)** pretrained on LVD-142M images without bounding-box or class labels. It converts an image into:
- A global **CLS token** (`768`-d vector summarizing the image/crop).
- A spatial grid of **patch tokens** (`37 × 37 = 1,369` tokens at `518 × 518` input with `14 × 14` patches).

| Property | YOLO11 (Phases 2–3) | DINOv2 (Phase 4) |
|---|---|---|
| Role | Supervised object detector | Frozen self-supervised visual representation model |
| Training here | Fine-tuned on IRuDD bounding boxes | **Frozen pretrained weights** (never trained from scratch) |
| Output | Bounding boxes + confidence scores | L2-normalized `768`-d embeddings & cosine similarities |
| Evaluation | Precision, Recall, F1, mAP@50, mAP@50-95 | Cosine similarity, cross-group NN retrieval, PCA/UMAP, clustering |
| Detection mAP? | Yes (`0.4629` mAP@50 on test) | **Not applicable** (no detection head trained) |

## 2. Feature Extraction Setup

Executed strictly **after** completing YOLO training and evaluation:
- **Checkpoint**: `facebook/dinov2-base` (ViT-B/14, `hidden_dim = 768`, `patch_size = 14`, L2-normalized, CUDA FP16 inference, `21.01 s` total).
- **Data source**: Diverse stratified sample from the **untouched test split** covering **all 11 unseen acquisition groups**:
  - **603 whole images** (`518 × 518` → `37 × 37` patch grid)
  - **1,134 annotated defect regions**: `998` small (`88.0%`), `121` medium (`10.7%`), `15` large (`1.3%`)
- **Three representations compared**:
  1. `whole_image_cls`: CLS token of full `518 × 518` frame.
  2. `defect_crop_cls`: CLS token of padded square crop around each defect bbox resized to `224 × 224`.
  3. `defect_patch_pooled`: Mean-pooled patch tokens from the `37 × 37` full-frame grid overlapping each defect bbox.

Saved embeddings: [results/dinov2/embeddings/](file:///D:/Industry/industrialll/results/dinov2/embeddings) (`whole_image_cls.npy`, `defect_crop_cls.npy`, `defect_patch_pooled.npy`, metadata CSVs).

## 3. Similarity & Nearest-Neighbor Retrieval Results

| Representation | N | Global Mean ± Std | Same-Grp Mean | Cross-Grp Mean | Gap (Same−Cross) | Top-1 Same-Grp Rate | Top-1 Cross-Grp Sim |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`whole_image_cls`** | 603 | **0.9073 ± 0.0527** | 0.9591 | 0.9018 | 0.0574 | **99.67%** | 0.9615 |
| **`defect_patch_pooled`** | 1,134 | 0.5647 ± 0.1436 | 0.6360 | 0.5556 | **0.0805** | 92.15% | 0.8744 |
| **`defect_crop_cls`** | 1,134 | **0.5641 ± 0.1280** | 0.6019 | 0.5592 | **0.0427** | **78.92%** | 0.8377 |

### Cross-Group Top-5 Size-Category Consistency (Masking Same Acquisition Group)
- **`defect_crop_cls`**: **`89.72%`** (vs. `78.61%` random baseline — **+11.11 pts**)
- **`defect_patch_pooled`**: `87.30%` (+8.69 pts vs. random)

### Key Insights
1. **Whole-image CLS completely collapses** (`mean = 0.9073 ± 0.0527`, `top-1 same-group = 99.67%`) because the static white camera fixture (~60% of each frame) overwhelms global ViT attention.
2. **Cropped-defect CLS is clearly superior** to whole-image and patch-pooled embeddings for cross-session defect similarity: widest relative visual separation, lowest acquisition-group bias (`gap = 0.0427`), and highest cross-group size-category consistency (`89.72%`).
3. **Why patch-pooled embeddings have higher group bias (`92.15%` top-1 same-group)**: Small IRuDD defects (`~17 × 17 px`) span only `1–2` coarse `14 × 14` ViT patches in a `518 × 518` full-frame grid, so patch tokens absorb neighboring rubber-strip groove texture specific to each acquisition group.

Visual retrieval grids:
- [crop_cls_cross_group_top5.png](file:///D:/Industry/industrialll/results/dinov2/retrieval_examples/crop_cls_cross_group_top5.png) — successfully retrieves visually matching bright ridge specks (`Query #850`, `sim=0.84–0.88`), elongated vertical cracks (`Query #1096`, `sim=0.59–0.64`), and broad rough anomalies (`Query #417`, `sim=0.74–0.79`) across distinct acquisition groups!
- [crop_cls_unmasked_top5.png](file:///D:/Industry/industrialll/results/dinov2/retrieval_examples/crop_cls_unmasked_top5.png) — demonstrates how unmasked retrieval locks onto adjacent frames.
- [patch_pooled_cross_group_top5.png](file:///D:/Industry/industrialll/results/dinov2/retrieval_examples/patch_pooled_cross_group_top5.png)
- [crop_cls_most_dissimilar.png](file:///D:/Industry/industrialll/results/dinov2/retrieval_examples/crop_cls_most_dissimilar.png)
- [potential_background_dominated_failures.png](file:///D:/Industry/industrialll/results/dinov2/retrieval_examples/potential_background_dominated_failures.png) — honestly highlights failure cases where flat gray/dark backgrounds dominate similarity (e.g., `Query #217`, `5×1 px`, matches `24×13–27×15 px` crops at `sim=0.82–0.89`).

## 4. PCA, UMAP & Unsupervised Clustering (`defect_crop_cls`)

- **PCA variance explained (`PC1 + PC2` / top-10)**:
  - `whole_image_cls`: `41.95%` / `78.26%` (highly redundant global jig representation)
  - `defect_patch_pooled`: `31.05%` / `70.61%`
  - `defect_crop_cls`: **`21.77%` / `51.20%`** (richest intrinsic visual diversity)
- **Cosine silhouette diagnostics** (ground-truth-free structure check):
  - By defect size category (`small`/`medium`/`large`): `0.0992`
  - By brightness tercile: `0.0254`
  - By acquisition group (multi-sample): **`-0.1091`** (clusters are NOT merely acquisition-session IDs!)
- **Unsupervised K-Means (`k = 2..10`)**: Best `k = 4` (`cosine silhouette = 0.1650`, modest score indicating a continuous visual spectrum rather than discrete isolated classes).

> **Important Research Caveat**: IRuDD has only **one verified defect class** and no subcategory ground truth. The 4 clusters below describe **observed visual/contextual properties**, NOT verified defect types.

| Cluster | Defects | Unique Groups | Mean Area (px²) | Median Area (px²) | Mean Brightness | Mean Contrast | % Small | Visual Observation from Montage |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| 0 | 312 | 9 / 11 | 368.2 | 304.6 | **175.1** | 11.4 | 97.4% | Faint bright spots on bright smooth rubber |
| 1 | 347 | 9 / 11 | 502.6 | 264.0 | **129.1** | 11.1 | 89.0% | Small dark/mixed pits on smooth mid-gray rubber |
| 2 | 230 | 9 / 11 | **1,760.4** | 361.8 | 139.8 | **34.6** | **65.2%** | High-contrast ridge/edge anomalies & larger defects |
| 3 | 245 | 9 / 11 | 365.1 | 285.3 | 133.3 | 23.7 | 95.9% | Medium-contrast spots/streaks near grooves |

Plots & montage:
- [pca_embeddings_comparison.png](file:///D:/Industry/industrialll/results/dinov2/plots/pca_embeddings_comparison.png)
- [umap_defect_crops_analysis.png](file:///D:/Industry/industrialll/results/dinov2/plots/umap_defect_crops_analysis.png) — medium & large defects form a noticeably separated island (`x ≈ 5–7, y ≈ 8.5–11.5`) despite **zero** supervision!
- [kmeans_silhouette_curve.png](file:///D:/Industry/industrialll/results/dinov2/plots/kmeans_silhouette_curve.png)
- [similarity_distributions.png](file:///D:/Industry/industrialll/results/dinov2/plots/similarity_distributions.png)
- [similarity_matrices.png](file:///D:/Industry/industrialll/results/dinov2/plots/similarity_matrices.png)
- [unsupervised_cluster_montage.png](file:///D:/Industry/industrialll/results/dinov2/retrieval_examples/unsupervised_cluster_montage.png)

## 5. Limitations

1. **No fine-grained subcategory ground truth**: Cannot compute class-level retrieval mAP/Recall@K for defect types.
2. **Context sensitivity**: Local rubber-ridge edges and brightness gradients noticeably influence DINOv2 embeddings even on padded defect crops.
3. **Tiny-defect resolution floor**: For `<10 px` defects inside `48×48` minimum crops, rubber surface background occupies >90% of pixels.
4. **Consecutive frames in other groups**: Even when masking the query's own `group_id`, top-5 neighbors often pull 3–5 adjacent frames of the *same* defect from *another* group.

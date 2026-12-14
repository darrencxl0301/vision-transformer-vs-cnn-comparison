# Hybrid ResNet50+ViT vs ResNet18: A Small Comparative Study

A hands-on comparison of a hybrid ResNet50 + ViT-B/16 (fine-tuned from ImageNet-21k) and a ResNet18 trained from scratch on a 12-class mixed dataset (CIFAR-10 plus ants/bees), with step-by-step visualizations of how a Vision Transformer turns an image into patches, a [CLS] token and attention maps.

![Comparison](assets/model_comparison_preview.png)

## Overview

Two approaches to image classification are implemented and compared:

- **Hybrid Model**: ResNet50 backbone + Vision Transformer (ViT-B/16) 
- **Pure CNN**: ResNet18 with weighted loss for handling class imbalance

Both were trained on the same 12 classes (CIFAR-10 + ants/bees).

## Qualitative results on sample images

The table shows each model's softmax confidence on **one sample image per class** (`cifar_samples/`, plus one validation image each of ants and bees), as produced by `twelve_category_model_comparison.ipynb`. It illustrates how confident each model is on these samples; **it is not a test-set accuracy**.

| Sample image | Hybrid (ResNet50+ViT) | ResNet18 | Higher confidence |
|---|---|---|---|
| Bees | 24.6% | 93.7% | ResNet18 |
| Ants | 57.8% | 81.1% | ResNet18 |
| Dog | 98.9% | 97.8% | Hybrid |
| Automobile | 98.7% | 96.9% | Hybrid |
| Bird | 85.8% | 99.6% | ResNet18 |
| Cat | 98.8% | 99.6% | ResNet18 |
| Deer | 97.7% | 100% | ResNet18 |
| Frog | 99.8% | 100% | ResNet18 |
| Horse | 99.8% | 100% | ResNet18 |
| Ship | 98.1% | 100% | ResNet18 |
| Truck | 99.4% | 100% | ResNet18 |
| Airplane | 98.6% | 98.9% | ResNet18 |

![Softmax confidence on one sample image per class, hybrid vs ResNet18](assets/fig_sample_confidence.png)

### What the samples suggest
- ResNet18 was more confident on most samples, most clearly on the ant and bee images.
- For the bee image the hybrid model spread probability over several classes (24.6% bees, 19.4% cat).
- Hypothesis, not tested by ablation: the class-weighted loss and fixed 224 px input suit the small ant/bee data better than the hybrid fine-tuned with plain cross-entropy.

### Caveats
- One image per class: no test-set accuracy, F1 or confusion matrix is reported for the 12-class comparison.
- The two models are not trained under identical conditions: 384 px vs 224 px input, plain vs class-weighted cross-entropy, 1,000 fine-tuning steps from ImageNet-21k weights vs 30 epochs from scratch.
- The only held-out metric in this repository is for a separate binary ViT-B/16 (ants vs bees, 224 px): test accuracy 98.69% (`binary_classification_analysis.ipynb`).

## How These Models Actually Work

The two architectures process an image very differently. (The step-by-step visualizations below use the binary ViT-B/16 at 224×224, i.e. 196 patches; the hybrid model in the comparison takes 384×384 inputs.)

### Vision Transformer (ViT) - The "Text Approach" to Images

Think of ViT like treating an image as a sentence:

```
📸 Original Image (384×384) 
    ↓
🧩 Split into Patches (24×24 patches of 16×16 pixels each)
    ↓  
🏷️ Add [CLS] Token (like [CLS] in BERT - the "classification token")
    ↓
📍 Add Position Embeddings (so it knows where each patch came from)
    ↓
🧠 12 Transformer Layers (self-attention magic happens here)
    ↓
🎯 Take [CLS] token → Linear layer → Prediction
```

**Key Point**: Just like BERT has a [CLS] token at the beginning for classification, ViT adds a special [CLS] token. But unlike text (which has [SEP] or [EOS] tokens), images have fixed patch sizes, so no "end token" needed!

### CNN (ResNet18) - The "Shrinking Pyramid" Approach

CNNs work completely differently:

```
📸 Original Image (224×224×3)
    ↓
🔍 Conv Layers (detect edges, shapes, textures)
    ↓ 
📉 Pooling (shrink: 224→112→56→28→14→7)
    ↓
🧠 More Conv Layers (detect complex patterns)
    ↓
📦 Global Average Pooling (7×7×512 → 512)
    ↓
🎯 Fully Connected Layer → Prediction
```

**Key Point**: CNN gradually shrinks the spatial dimensions while increasing the depth/channels, like building an inverted pyramid. By the end, you have a small feature map that gets flattened into a vector.

### The Big Difference

- **ViT**: Splits image into patches, treats each patch like a "word", uses attention to see relationships between all patches at once
- **CNN**: Processes the image hierarchically, building up from simple features (edges) to complex ones (objects), focusing on local neighborhoods first

One plausible reading of the hybrid model's lower confidence on the ant/bee images is that global attention over all patches is harder to fit on a small dataset than a hierarchical CNN; this is a hypothesis and was not isolated experimentally.

## Visual Breakdown: How ViT Actually "Sees" Images

To really understand what's happening inside the Vision Transformer, I created some visualizations:

### 1. The Complete ViT Pipeline
![ViT Pipeline](assets/vit_pipeline_with_patches.png)

This shows the entire journey from image to prediction:
- **Step 1-2**: How the image gets chopped into patches (like cutting a pizza into squares! 🍕)
- **Step 3**: Each patch becomes a 768-dimensional vector (the "embedding")
- **Step 4**: The special [CLS] token gets added (marked in red)
- **Attention Maps**: You can see how the [CLS] token learns to focus on different parts across layers
- **Final Result**: The model's confident "Bees!" prediction

### 2. Attention Evolution Across All Layers
![Attention Evolution](assets/attention_evolution.png)

This is really cool - it shows how the [CLS] token's attention changes as it goes deeper:
- **Early layers**: Scattered, unfocused attention (like a confused first glance)
- **Middle layers**: Starting to focus on meaningful areas
- **Final layers**: Sharp focus on the most important features (the bee's body!)

### 3. Detailed Attention Analysis
![Attention on Patches](assets/attention_on_patches.png)

Here you can see side-by-side comparisons of the original image and where the model is "looking" at each layer. The red hot spots show where the [CLS] token is paying attention!

### The Big Picture

```
================================================================================
VISION TRANSFORMER PIPELINE SUMMARY
================================================================================

┌─────────────────────────────────────────────────────────────────┐
│ INPUT: Image (224×224×3)                                        │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│ STEP 1: Patch Splitting                                         │
│   • Split image into 14×14 = 196 patches                        │
│   • Each patch: 16×16×3                                         │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│ STEP 2: Patch Embedding (Conv2d)                                │
│   • Conv2d(kernel=16×16, stride=16, out_channels=768)           │
│   • Each patch → 768-dim vector                                 │
│   • Output: [1, 196, 768]                                       │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│ STEP 3: Add CLS Token                                           │
│   • Prepend learnable [CLS] token                               │
│   • Output: [1, 197, 768]  (1 CLS + 196 patches)                │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│ STEP 4: Add Position Embeddings                                 │
│   • Add learnable position embedding to each token              │
│   • Provides spatial information for patches                    │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│ STEP 5: Transformer Encoder (×12 layers)                        │
│   Each layer:                                                   │
│   1. Layer Norm                                                 │
│   2. Multi-Head Self-Attention (12 heads)                       │
│      - Patches attend to each other                             │
│      - CLS gathers global info                                  │
│   3. Residual connection                                        │
│   4. Layer Norm                                                 │
│   5. Feed-Forward Network (MLP)                                 │
│   6. Residual connection                                        │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│ STEP 6: Classification Head                                     │
│   • Extract CLS token                                           │
│   • Linear: 768 → 2 classes                                     │
│   • Softmax for probabilities                                   │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│ OUTPUT: Prediction                                              │
│   Class: Bees                                                   │
│   Confidence: 99.2%                                             │
└─────────────────────────────────────────────────────────────────┘

================================================================================

KEY INSIGHTS:
  • Image patches behave like 'words' in a sentence
  • Conv2d patch embedding = tokenizer for images  
  • CLS token collects global information via attention
  • Attention visualizations show *where the model looks*
  • Deeper layers → more focused & semantically meaningful attention
================================================================================
```

The coolest part? You can literally see the model learning to focus on the right things as it goes deeper! 🤯

## Try it out

### Installation
```bash
git clone https://github.com/darrencxl0301/vision-transformer-vs-cnn-comparison
cd vision-transformer-vs-cnn-comparison
pip install -r requirements.txt
```

### Get the Pretrained Weights
```bash
# Download ViT pretrained weights (needed for hybrid model)
mkdir -p checkpoint
wget https://storage.googleapis.com/vit_models/imagenet21k/R50+ViT-B_16.npz -O checkpoint/R50+ViT-B_16.npz
```

### Training the Models

#### Train the Hybrid Model (ResNet50+ViT)
```bash
python3 train_vit_hybrid.py \
    --name combined-12classes-hybrid \
    --dataset combined \
    --model_type R50-ViT-B_16 \
    --pretrained_dir checkpoint/R50+ViT-B_16.npz \
    --img_size 384 \
    --train_batch_size 16 \
    --eval_batch_size 8 \
    --learning_rate 0.01 \
    --num_steps 1000 \
    --warmup_steps 100 \
    --eval_every 100
```

#### Train the ResNet18
```bash
python3 train_resnet.py \
    --name combined-12classes-resnet18 \
    --dataset combined \
    --img_size 224 \
    --train_batch_size 512 \
    --eval_batch_size 512 \
    --learning_rate 0.0001 \
    --num_epochs 30
```

### Run the analysis notebooks

```bash
jupyter notebook twelve_category_model_comparison.ipynb   # 12-class comparison on sample images
jupyter notebook binary_classification_analysis.ipynb     # ViT-B/16 ants vs bees: accuracy and attention maps
```

The notebooks load trained checkpoints from `output/` and `output_cnn/`, which the training scripts produce (they are not committed).

## Project Structure

```
vision-transformer-vs-cnn-comparison/
├── train_vit_hybrid.py                      # hybrid R50+ViT-B/16 fine-tuning
├── train_resnet.py                          # ResNet18 training with class-weighted loss
├── twelve_category_model_comparison.ipynb   # 12-class sample comparison
├── binary_classification_analysis.ipynb     # ViT-B/16 ants vs bees + attention visualizations
├── models/                                  # ViT, ResNet and CNN definitions
├── utils/                                   # data loading, LR schedulers, distributed helpers
├── cifar_samples/                           # one CIFAR-10 sample image per class
├── hymenoptera_data/                        # ants and bees dataset
├── assets/                                  # figures used in this README
├── requirements.txt
└── LICENSE
```

## Architecture Details

The two models differ in architecture **and** in training setup (see the caveats above), summarised here:

```mermaid
flowchart LR
    subgraph H["Hybrid ResNet50 + ViT-B/16 (~98M params)"]
        direction LR
        H1["Image<br/>384x384"] --> H2["ResNet50<br/>feature extraction"]
        H2 --> H3["ViT-B/16<br/>12 layers, 12 heads, 768 hidden"]
        H3 --> H4["Classification head<br/>12 classes"]
    end
    subgraph R["ResNet18 (~11M params)"]
        direction LR
        R1["Image<br/>224x224"] --> R2["Standard ResNet18"]
        R2 --> R3["Output<br/>12 classes"]
    end
    HT["Fine-tuned from ImageNet-21k weights<br/>1,000 steps, plain cross-entropy"] -.-> H
    RT["Trained from scratch<br/>30 epochs, class-weighted cross-entropy"] -.-> R
```


### Hybrid Model: ResNet50 + ViT-B/16
- **Backbone**: ResNet50 for feature extraction
- **Transformer**: ViT-B/16 (12 layers, 12 heads, 768 hidden size)
- **Input Size**: 384×384
- **Parameters**: ~98M
- **Training**: Fine-tuned from ImageNet21k weights

### Pure CNN: ResNet18
- **Architecture**: Standard ResNet18
- **Input Size**: 224×224  
- **Parameters**: ~11M
- **Training**: From scratch with weighted CrossEntropyLoss
- **Class Weights**: Computed from training distribution with square root scaling

## Dataset Information

| Dataset Component | Classes | Training Images | Validation Images |
|------------------|---------|-----------------|-------------------|
| **CIFAR-10** | 10 (airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck) | 50,000 | 10,000 |
| **Hymenoptera** | 2 (ants, bees) | ~250 per class | ~150 per class |
| **Combined** | **12 Total** | **~50,500** | **~10,300** |

### Class Imbalance Handling
- **Hybrid Model**: Standard CrossEntropyLoss
- **Pure CNN**: Weighted CrossEntropyLoss with computed class weights
- **Weight Calculation**: `total_samples / (num_classes × class_count)` with square root scaling

## Worked example: one bee image

Probabilities the two models assign to each of the 12 classes for the same bee validation image (printed by `twelve_category_model_comparison.ipynb`):

| Class | Hybrid | ResNet18 |
|---|---|---|
| airplane | 1.77% | 0.00% |
| automobile | 1.66% | 0.04% |
| bird | 5.40% | 0.06% |
| cat | 19.42% | 0.07% |
| deer | 4.40% | 0.19% |
| dog | 7.28% | 0.14% |
| frog | 9.13% | 0.06% |
| horse | 5.31% | 0.05% |
| ship | 3.40% | 0.01% |
| truck | 2.38% | 0.01% |
| ants | 15.24% | 5.69% |
| **bees** | **24.60%** | **93.67%** |

![12-class probabilities for one bee image](assets/fig_bee_distribution.png)

Regenerate both charts with `python3 make_figures.py` (values are copied from the tables above).

### Possible explanations (hypotheses, not tested by ablation)
1. **Hybrid model:** probability is spread over several classes; a ~98M-parameter model may be over-parameterized for roughly 250 training images per ant/bee class.
2. **ResNet18:** predictions are more concentrated; the class-weighted loss may help the small ant/bee classes.
3. **Takeaway:** attributing the difference to the architecture would need a controlled comparison (same resolution, loss and schedule, with full test-set metrics).

## Technical Requirements

- **Python**: 3.7+
- **PyTorch**: 1.8+
- **CUDA**: Optional but recommended
- **RAM**: 8GB+ recommended
- **GPU**: 6GB+ VRAM for training

## Dependencies

See `requirements.txt` for complete list. Key dependencies:
- `torch>=1.8.0`
- `torchvision>=0.9.0`
- `numpy>=1.19.0`
- `matplotlib>=3.3.0`
- `tqdm>=4.60.0`
- `pillow>=8.0.0`

## Feel Free to Use This!

If you find this helpful for your own projects, go ahead and fork it! I'd love to see what you build or any improvements you make.

## Credits & Thanks

- **Vision Transformer paper**: "An Image is Worth 16x16 Words" - Pretty mind-blowing stuff!
- **ResNet**: The classic that still works amazingly well
- **Google's pretrained models**: Saved me a ton of training time
- **CIFAR-10 & Hymenoptera datasets**: Perfect for learning

## Contact

**Author**: Darren Chai Xin Lun  
**Email**: ddcxl0301@gmail.com  
**GitHub**: [@darrencxl0301](https://github.com/darrencxl0301)

Just open an issue if something doesn't work or you want to chat about the results! Always happy to discuss ML stuff.

---

⭐ **Found this interesting? Give it a star!** ⭐

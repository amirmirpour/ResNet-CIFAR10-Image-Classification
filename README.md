# Residual connections and pretraining on CIFAR-10

I ran two comparisons in [ResNets.ipynb](ResNets.ipynb). First, I looked at what happened when I made a plain convolutional network deeper and then added residual connections. I also trained two ResNet-18 models to see how much an ImageNet starting point helped over 15 epochs.

## Depth and residual connections

I implemented plain and residual blocks in PyTorch and trained each network below for 30 epochs with Adam at a learning rate of 0.0001.

| Model | Final training accuracy | Final test accuracy |
|---|---:|---:|
| Plain CNN, 20 layers | 80.74% | 77.32% |
| Plain CNN, 32 layers | 77.62% | 75.60% |
| ResNet-32 | 85.32% | 82.41% |

The deeper plain network finished with lower accuracy even on the training data. That made me interested in the comparison at the same depth. At 32 layers, the residual network finished **6.81 percentage points higher in test accuracy** than the plain CNN. Its training accuracy was also 7.70 points higher.

## Starting with ImageNet weights

I used Torchvision’s ResNet-18 and replaced the final layer with a ten-class classifier. I trained all layers in both runs using Adam at a learning rate of 0.001 for 15 epochs.

| Initial weights | Final training accuracy | Final test accuracy |
|---|---:|---:|
| Random | 81.82% | 79.91% |
| ImageNet-1K V1 | 87.62% | 83.72% |

The pretrained model led by **3.81 percentage points** after 15 epochs. A longer run would help answer whether the randomly initialized model closes that gap with more training.

## Reading the results

The notebook labels evaluation accuracy as “validation” but uses the official CIFAR-10 test split after each epoch. The tables report the final epoch of one run per configuration. The two experiments used different learning rates and training durations, so I compare models within each table.

## Running the notebook

Install the dependencies in your Python environment:

```bash
python -m pip install torch torchvision torchsummary matplotlib tqdm jupyterlab
```

Open [ResNets.ipynb](ResNets.ipynb) in JupyterLab or VS Code. Torchvision downloads CIFAR-10 to `./data` on the first run.

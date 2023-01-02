# For all to read

## Overview

* Only use skeleton data as input
* Models to experiment with: [DG-STGCN](https://paperswithcode.com/paper/dg-stgcn-dynamic-spatial-temporal-modeling), [STTFormer](https://github.com/heleiqiu/STTFormer), [HD-GCN](https://paperswithcode.com/paper/hierarchically-decomposed-graph-convolutional), and probably also [PoseC3D](https://paperswithcode.com/paper/revisiting-skeleton-based-action-recognition), ~~RWKV-RNN~~, ~~Matrix Profile~~ 
* Models to read about, though not experiment with: [ST-GCN++](https://paperswithcode.com/paper/pyskl-towards-good-practices-for-skeleton), [Part-aware Prototypical GN](https://paperswithcode.com/paper/part-aware-prototypical-graph-network-for-one), [Local-Component-aware GCN](https://arxiv.org/abs/2209.10073), [MotionBERT](https://paperswithcode.com/paper/motionbert-unified-pretraining-for-human)
* Same hyperparameters as the ones from the papers will be chosen. Note that especially the learning rate needs to be adjust if a different batch size is used than originally. Only train for 50 epochs for starters. If I have a validation set, take the model checkpoint with the highest accuracy. In all other cases, take the model with 50 epochs. If I have time, I can train them for longer epochs later on. Use 10% of training data for validation if I use a validation set.
* What metrics to track: Multi-class confusion matrix (and thus accuracy), inter- and intra-class distance on test classes, inference speed. Optionally, visualize the embeddings (e.g. t-sne)
* Come up with a final model based on gained insights. Run ablation study on it on pre-processing techniques (Velocity, angles, Symmetry of body?), key architectural parts (e.g. Graph Network, Transformer, etc.), embedding size, metric loss function. Only try out pre-processing techniques proposed by me on the final model, on the other models, just use the ones the authors already used. Only ablate the final model.

## Training detail

* Set and keep track of seeds to allow for reproducibility.

### Optimization

* Use batch sizes that are multiples of 8 [[1]](#1) and are as close to max as possible [[2]](#2).
* Set the sizes of all different architecture designs as the multiples of 8 (for FP16 of mixed precision) [[1]](#1).
* Use mixed precision for forward pass (but not backward pass) [[1]](#1).
* For CNNs:  torch.backends.cudnn.benchmark = True, Use channels_last memory format for 4D NCHW Tensors, Turn off bias for convolutional layers that are right before batch normalization [[1]](#1).

## References
<a id="1">[1]</a> 
https://towardsdatascience.com/optimize-pytorch-performance-for-speed-and-memory-efficiency-2022-84f453916ea6

<a id="2">[2]</a> 
https://www.reddit.com/r/MachineLearning/comments/kvs1ex/d_here_are_17_ways_of_making_pytorch_training/

<a id="3">[3]</a> 
https://pytorch.org/tutorials/recipes/recipes/tuning_guide.html

# Hermann's personal notes (please ignore)

## Datasets

###

Compatibility with Pytorch Metric Learning's TrainWithClassifier: 

* Labels as int work (see https://github.com/KevinMusgrave/pytorch-metric-learning/blob/master/examples/notebooks/TrainWithClassifier.ipynb), not sure about one-hot encoding.

### graph_metric_learning-master

Is of form: ((3, 300, 25, 2), int) = (x, y). The y label resides in the range {0, ..., 119}.

### STTFormer 

Is of form: ((3, window_size, 25, 2), int) = (x, y). The y label resides in the range {0, ..., 119}.

## Other

* Models will be check-pointed every n (5? 10?) epochs.

Metric losses auch ausprobieren;

Andere statt Kinect

Seeds

.) Leave out time needed to converge to a certain % of accuracy after all.

For classes, use mean or median as the representative (I think rather mean though).

• data pre-processing (also during feeding)
                    ◦ Feeder is just a subclass of Pytorch Dataset. Nothing too special about it. So I can just use the custom datasets of the other’s code (just maybe I should check for compatibility of their labels etc.?)
                • Termination condition
                • Optimizer
                • Maybe loss function?
                • How the last layer gets replaced?

Look into my expose to see what things I want to change

General Pytorch speed-ups: That one reddit thread, mixed precision training (or maybe something even more drastic if it exists)

clear.ml? PyCM?

double-descent?

• The analysis of SOTA standard action recognition models (using skeleton data as input), Matrix Profile and RWKV-RNN in the context of one-shot action recognition based on skeleton data, especially analysing / hypothesizing what aspects might (not) be helpful for one-shot action recognition with skeleton data as input, and creation, training and evaluation of a new model based on the hypotheses birthed through the analysis.
                    ◦ As a question: How do SOTA standard action recognition models based on skeleton data, Matrix Profile and RWKV-RNN in the context of one-shot action recognition based on skeleton data fare and what aspects of the might (not) be helpful for one-shot action recognition based on skeleton data? 
                • Unterziele
                    ◦ Literature-Research: Herausfinden, was für Modelle ich überhaupt trainieren mag. Fokus auf Diversität

                    ◦ Trainieren der Modelle

                    ◦ Vergleich der Modelle (Wie genau vergleichen?)

                    ◦ Aufgrund der Vergleich der Modelle und Literatur ein neues Modell entwerfen

                    ◦ Trainieren

                    ◦ Vergleichen mit anderen Modellen
                • Intendierte Ergebnisse:

.) Einblick, was für Aspekte von Modellen zu Erfolg bei One-Shot-Actiom-Recognition führen könnten.
.) Wenn möglich, ein neues, kompetitives Modell in one-shot action recognition einführen

(Shi et al. 2019b) and (Shi et al. 2020) introduce bone
and motion streams of skeletal data for ensemble methods.
Recent studies (Cheng et al. 2020b,a; Chen et al. 2021a)
have applied a four-stream ensemble method using streams
for joints, bones, joint motion, and bone motion. However,
because motion data performance is not as good as coor-
dinate data, we adopt an ensemble method with the joint
and bone streams without any motion data, using three
different graphs with different CoM nodes. 

Also, semantically locally connected edges as pre-processing step. And just edges themselves ofc.
[Hierarchically decomposed]

Crop heatmap to size of smallest bbox

[Revisiting]

Frontal view normalization and average frame sampling

[Adaptive Local-Component-Aware]

Temporal augmentation: Only take subset of frames

Spatial augmentation: Rotate skeletons, Randomly scale joint coordinates, perturbe joint coordinates

Conclusion: perturbing joint coordinates didn't help, but rotation and randomly scaling did.

[PYSKL]
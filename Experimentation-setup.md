# For all to read

* Only use skeleton data as input
* Models to investigate: ~~Matrix Profile~~ 
* Come up with a final model based on gained insights. Run ablation study on it on pre-processing techniques, key architectural parts (e.g. Graph Network, Transformer, etc.).

# Hermann's personal notes (please ignore)

Questions I have

* 

Info on how to train models:

Velocity aufschreiben (Differenz zwischen vorher und nachher)

Metric losses auch ausprobieren;

Andere statt Kinect

Seeds

pre-processing (e.g. angles): Also with old models, or only with "new" model?

.) Leave out time needed to converge to a certain % of accuracy after all.

For classes, use mean or median as the representative (I think rather mean though).

Pre-processing: Also use symmetry of body (e.g. right-arm, left-leg is symmetric to left-arm, right-leg)

• data pre-processing (also during feeding)
                    ◦ Feeder is just a subclass of Pytorch Dataset. Nothing too special about it. So I can just use the custom datasets of the other’s code (just maybe I should check for compatibility of their labels etc.?)
                • Termination condition
                • Optimizer
                • Maybe loss function?
                • Learning rate scheduler (especially if I use a different batch size than in other papers)
                • How the last layer gets replaced?

Checkpointing model

Look into my expose to see what things I want to change

General Pytorch speed-ups: That one reddit thread, mixed precision training (or maybe something even more drastic if it exists)

Maybe apply pre-processing beforehand once on the whole data e.g. angles?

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
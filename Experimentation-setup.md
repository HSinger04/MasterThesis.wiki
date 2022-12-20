# For all to read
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
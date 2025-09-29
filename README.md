# Crowd Counting

This is re-implementation of paper : [MULTI-SCALE CONVOLUTIONAL NEURAL NETWORKS FOR CROWD COUNTING
](https://arxiv.org/pdf/1702.02359)

- In my implementation I have concatenated parts A and B unlike in paper where network was separately evaluated and trained on. 

- Below are some inference examples:

![Example 1](images\IMG_2.png)

![Example 2](images\IMG_3.png)

![Example 3](images\IMG_20.png)

- Model was trained for 5 epochs and other hyperparameters were directly taken from paper.

- Below is nice visualization for graphs using wandb for experiment tracking and visualization - 

![Graphs](images\exp.png)

![epoch progess](images\epoch_prog.png)
# Crowd Counting

This is re-implementation of paper : [MULTI-SCALE CONVOLUTIONAL NEURAL NETWORKS FOR CROWD COUNTING
](https://arxiv.org/pdf/1702.02359)

- In my implementation I have concatenated parts A and B unlike in paper where network was separately evaluated and trained on.

- I have also containerized frontend made using streamlit and backend made using fastapi through docker containers.

- Process goes as : user interacts with frontend and this redirects all requests to ngnix which uses round robin and selects one of two docker containers exposing fastapi endpoint. This ngnix acts as load balancer and prevents overloading to one container, hence keeping them up.

- Below are some inference examples:

![Example 1](images/IMG_2.png)

![Example 2](images/IMG_3.png)

![Example 3](images/IMG_20.png)

- Model was trained for 5 epochs and other hyperparameters were directly taken from paper.

- Below is nice visualization for graphs using wandb for experiment tracking and visualization - 

![Graphs](images/exp.png)

![epoch progess](images/epoch_prog.png)
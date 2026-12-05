# AlphaToe

A custom AlphaZero implementation: an AI agent that can play board games via neural network
powered Monte-Carlo Tree Search and an asynchronous pipeline to train those agents via self-play.

During development, the code is end-to-end tested on tic-tac-toe and the first challenging
application was the game known as ultimate tic-tac-toe, hence the name AlphaToe.

Supported games are othello, ultimate tic-tac-toe, tic-tac-toe, connect2.

## Play the agents

So far one agent for ultimate tic-tac-toe and another one for othello have been trained. Here is  
a **[link](https://storage.googleapis.com/alphatoe-gradient-483819/index.html)** to the web app that runs AlphaToe in your browser. You can play against AlphaToe or watch it
play itself, open the live Monte-Carlo search tree behind each move, and step through an
animated diagram of the training pipeline.

<p align="center">
  <img src="docs/img/ultimate.png" width="200" alt="Ultimate Tic-Tac-Toe in AlphaToe">
  &nbsp;&nbsp;&nbsp;
  <img src="docs/img/othello6.png" width="200" alt="Othello 6×6 in AlphaToe">
</p>

## Evaluation

Below is the performance of AlphaToe against pure MCTS with random rollouts. AlphaToe outperforms an MCTS agent
with 16, respectively 32, times the search budget in ultimate tic-tac-toe, respectively othello.

![The two agents against pure MCTS of increasing budget](docs/img/vs_mcts.png)

## Training

As in AlphaZero, policy and value networks are two heads over a shared trunk.

### Ultimate Tic-Tac-Toe

For most board games convolutional networks are the natural choice because the rules are local.
Ultimate tic-tac-toe is different: the rules are global and CNN'S local structure can be misleading.
Therefore, the network is an MLP with three fully connected layers of width 512 with ReLU. In total
there are 775k parameters.

  
Training loop is synchronous: 200 iterations of 800 self-play games at 400 simulations per move.

![Training progress of the Ultimate Tic-Tac-Toe agent](docs/img/training_ultimate.png)

### Othello 6x6

Othello is local, so the agent uses a ResNet-style architecture of four residual blocks, each
with two 3×3 convolutions of 64 channels. Normalization is RMS norm. In total there are 304k
parameters. It was trained with the asynchronous pipeline.

## Training Architecture

![The training pipeline](docs/img/architecture.svg)

Training is a set of independent loops: **actors** play many games at once and ship leaf
positions in batches, **inference servers** evaluate them on a CPU or a GPU, a **replay
buffer** holds the window of finished games and hands out minibatches at a fixed replay
ratio, **learners** train and publish versioned weights, which the servers pick up at a batch
boundary, and an **arena** scores every published version.

The pipeline can be run with either of two backends:

- **multiprocessing** runs every role as a process on one machine and is tuned for efficiency:
a socket connection for each actor-server pair with a preallocated slot layout as wire format,
no pickling on the hot path;
- **Ray** runs the roles as Ray actors across several machines: each role is pinned to a node by
resource, the same socket transport runs over the network, the run directory can live on a bucket.

Launchers exist for a laptop, [Modal](infra/modal_app.py), [RunPod](infra/runpod_pod.py)
and [SkyPilot on GCP](infra/sky/); runs can stream to Weights & Biases.

## Tech stack

| Layer | Stack |
|---|---|
| Framework | PyTorch |
| Pipeline runtimes | Multiprocessing; Ray for multi-node placement |
| Cluster launcher | SkyPilot on GCP |
| Cloud | Modal, RunPod, GCP |
| Experiment tracking | Weights & Biases |
| Web app | TypeScript and Vite |

## Run it

Setup, playing, training, cloud launches and the APIs: [HOWTORUN.md](HOWTORUN.md).

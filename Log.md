# 28 Dec 2020

Gave up on the pi for now and took a different tack - could I prune and run a model that was already working?

I tried a couple of things but it's basically inconclusive. Weights thresholding seemed to improve inference speed while only reducing average accuracy from 54% to 48% - however for specific classifications the drop in accuracy was quite high. I've no idea if this really matters.

A few notes: 
 * I was pruning a classification model which in retrospect perhaps isn't the right sort of thing
 * I still don't know if the constraint is at the CPU level or elsewhere
 * bit tricky this innit

Not sure what the best tack is next.
1. spend more time investigating the circumstances of low accuracy in this model
2. read more about pruning
3. try and get pytorch version of dc_tts running https://github.com/tugstugi/pytorch-dc-tts
4. remind myself of how the current version works in case they've done any updates to it https://voicestudy.api.bbc.co.uk/learn

[later]

Read through https://voicestudy.api.bbc.co.uk/learn and compared their work and https://github.com/tugstugi/pytorch-dc-tts - seem similar though I would have to train the general model if using the pytorch version, as the symbols the bbc version uses are different to the usual ones from the LJ speech dataset used https://github.com/bbc/bbcrd-synth-study/blob/master/dataset/README.md .

Read https://jacobgil.github.io/deeplearning/pruning-deep-learning which is interesting - example of pytorch code that prunes lowest-performing CNN layers. According to him it's best done during training, not afterwards.

Occurred to me while walking that I need to check if pruning even makes sense for dc_tts type models. Also I simply don't have a measure of accuracy in this case. Do BBC?

Read the dc_tts paper https://arxiv.org/pdf/1710.08969.pdf - it is CNN-based, so perhaps CNN-based pruning will work? and evaluation is by "mean opinion scores (MOS) of both methods by crowdsourcing on Amazon Mechanical Turk using crowdMOS toolkit".

Read https://github.com/lgalke/torch-pruning
seems to implement (some of?) https://neuralmagic.com/blog/pruning-gmp/ - or just https://www.ra.cs.uni-tuebingen.de/SNNS/UserManual/node249.html
Looks easyish to do. need to retrain too.

https://github.com/VainF/Torch-Pruning
this is based on a paper https://arxiv.org/pdf/1608.08710.pdf
removes filters not just weights
includes validation steps
more complex
some retraining needed

Here's some theory (from '95): https://www.ra.cs.uni-tuebingen.de/SNNS/UserManual/node246.html

Here's a recent (Mar 2020) pruning lit review: https://arxiv.org/pdf/2003.03033.pdf

There's a good classification of the high level algorithm types used, e.g. structured (grouped)/ unstructured (each thing separately).

"To quantify efficiency, most papers report at least one of two metrics. The first is the number of multiply-adds (often referred to as FLOPs) required to perform inference with the pruned network.  The second is the fraction of parameters pruned. To measure quality, nearly all papers report changes in Top-1 or Top-5 image classification accuracy"

Some good graphs too - Global weight methods ("Global Magnitude Pruning - prunes the weights with
the lowest absolute value anywhere in the network.") looks the best (maybe, but it depends on the architecture :-)

Repo looks good too: https://github.com/JJGO/shrinkbench (though I don't know how I'd add another model)

Accuracy for our purposes will be by ear.

Not sure what to do next. Maybe
1. try pi4 with older os and see if I can get it working
2. try https://github.com/JJGO/shrinkbench just on laptop. maybe with the birds model, as it's simple-ish 

# 25 Nov 2020

start again! this time with better power supply

https://makingathingaday.tumblr.com/image/189974810326 looks like conda and python 3.6

Install miniconda https://stackoverflow.com/questions/39371772/how-to-install-anaconda-on-raspberry-pi-3-model-b
```
    4  wget http://repo.continuum.io/miniconda/Miniconda3-latest-Linux-armv7l.sh
    5  sudo md5sum Miniconda3-latest-Linux-armv7l.sh
    6  sudo /bin/bash Miniconda3-latest-Linux-armv7l.sh
    8  sudo nano /home/pi/.bashrc
    9  source /home/pi/.bashrc
   10  conda
   11  conda config --add channels rpi
   12  conda install python=3.6

   39  conda create -n py36 python=3.6 pip
   40  source activate py36
```
argh

try this instead: https://qengineering.eu/install-tensorflow-1.15.2-on-raspberry-pi-4.html

# 24 Nov 2020

Burned a 32G SD card with Buster, added ssh and wpa_supplicant, renamed it `dc-tts`.

Install miniconda https://stackoverflow.com/questions/39371772/how-to-install-anaconda-on-raspberry-pi-3-model-b

```    4  wget http://repo.continuum.io/miniconda/Miniconda3-latest-Linux-armv7l.sh
    5  sudo md5sum Miniconda3-latest-Linux-armv7l.sh
    6  sudo /bin/bash Miniconda3-latest-Linux-armv7l.sh
    7  sudo nano /home/pi/.bashrc
    8  exit
    9  conda
```
but
` No packages found in current linux-armv7l channels matching: tensorflow ==1.13.1`

```
which python
/home/pi/miniconda3/bin/python
pi@dc-tts:~ $ python --version
Python 3.4.3 :: Continuum Analytics, Inc.
pip3 --version
pip 18.1 from /usr/lib/python3/dist-packages/pip (python 3.7)
pip3  install tensorflow==1.13.1
```
...hmm

```
which python
/usr/bin/python
pi@dc-tts:~ $ python --version
Python 2.7.16
pi@dc-tts:~ $ python3 --version
Python 3.7.3
llvmlite fails on 3.7
so use conda to install python 3.6

   11  conda config --add channels rpi
   12  conda install python=3.6

   39  conda create -n py36 python=3.6 pip
   40  source activate py36
   44  sudo apt-get install libatlas-base-dev

   57  sudo ln -s /usr/include/locale.h /usr/include/xlocale.h
   58  pip install numpy==1.12
   60  sudo apt install python3-h5py
   62  sudo apt install libhdf5-dev
   63  pip install tensorflow==1.13.1

pip install tqdm unidecode inflect matplotlib nltk sounddevice soundfile 
```
check compatibility https://raspberrypi.stackexchange.com/questions/111697/unable-to-pip-install-librosa-in-raspberry-pi-3-model-b-raspbian-stretch
```
   75  sudo apt install llvm
   76  which llvm-config
LLVM_CONFIG=/usr/bin/llvm-config pip install llvmlite==0.32
 history
   85  pip install numpy==1.16.1
   88  sudo apt-get install gfortran

   94  LLVM_CONFIG=/usr/bin/llvm-config pip install librosa==0.4
```
ugh weird error ```tensorflow.python.framework.errors_impl.InvalidArgumentError: Invalid name: 
An op that loads optimization parameters into HBM for embedding. Must be
preceded by a ConfigureTPUEmbeddingHost op that sets up the correct
embedding table configuration. For example, this op is used to install
parameters that are loaded from a checkpoint before a training loop is
executed.```

try with python2
```
  156  sudo pip install virtualenv
  157  virtualenv env2
  159  source env2/bin/activate
  160  python --version
  161  pip install tensorflow==1.13.1

  164  pip install matplotlib nltk sounddevice soundfile

  169  LLVM_CONFIG=/usr/bin/llvm-config pip install librosa==0.4
```
nope

# 22 Nov 2020

[dc_tts](https://github.com/Kyubyong/dc_tts) is tf 1.3 / python2 code to generate audio samples based on a specific voice. I've had mine made via work (who are posting about the project soon). I want to make it small enough to work on a pi 4 and work in real time. I doubt it's possible but... 

I'd initially planned to make a tf keras model from scratch, then [prune it](https://www.tensorflow.org/model_optimization/guide/pruning/pruning_with_keras) to tf and tflite, which could then run on a Pi. The current model / code does work on a Pi 4, but it takes [several minutes to run](https://makingathingaday.tumblr.com/post/189974810326/makevember-29-using-a-better-power-supply-fixed) for a short utterance.

However: [tflite ops are restricted](https://www.tensorflow.org/lite/guide/ops_compatibility) - including [quite a few](https://www.tensorflow.org/mlir/tfl_ops) I want to use.

Pytorch [also allows pruning](https://pytorch.org/tutorials/intermediate/pruning_tutorial.html), so thatg might be worth investigating.

## Research

### Are there existing other implementations of the algo?

Here's [the paper](https://arxiv.org/abs/1710.08969), ([pdf](https://arxiv.org/pdf/1710.08969.pdf)) and the [code](https://github.com/Kyubyong/dc_tts). 

There is a [pytorch implementation](https://github.com/tugstugi/pytorch-dc-tts), [colab model](https://colab.research.google.com/github/tugstugi/pytorch-dc-tts/blob/master/notebooks/EnglishTTS.ipynb#scrollTo=Dc5b0-HV3eh7).

Would need to retrain my model, guess I'll have to anyway?

[This keras implementation](https://github.com/TensorSpeech/TensorFlowTTS) looks promising but it's not dc_tts. 
 
## What techniques are used for making models smaller?

[Quantisation](https://pytorch.org/docs/stable/quantization.html) is necessary for moving floats to ints ← lots here to read.
[Pruning](https://pytorch.org/tutorials/intermediate/pruning_tutorial.html) makes sparser models.

[QNNPACK](https://github.com/pytorch/pytorch/tree/169541871a7a6663cc86c3ab68501a62a5d8c67c/aten/src/ATen/native/quantized/cpu/qnnpack)

[QHHPack on pi4](https://github.com/pytorch/QNNPACK/issues/71)

## What is the bottleneck?

Test it [like this](http://web.archive.org/web/20101028025942/https://anchor.com.au/hosting/development/HuntingThePerformanceWumpus) on a pi?

### Plan
0. find somewhere for notes
1. get it working on laptop / find the instructions
2. get it working on the pi as-is
3. find the problem on the pi

Next steps
 - read through the instructions
 - rebuilding in pytorch
 - use fake-quantize aware and pruning 
 - using https://github.com/pytorch/QNNPACK

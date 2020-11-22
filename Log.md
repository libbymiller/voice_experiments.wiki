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

### what is the bottleneck?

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

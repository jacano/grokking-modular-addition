# Grokking modular addition in a tiny transformer

[![Validate](https://github.com/jacano/grokking-modular-addition/actions/workflows/ci.yml/badge.svg)](https://github.com/jacano/grokking-modular-addition/actions/workflows/ci.yml)

This repository is the companion code for the article
**[Grokking: from memorizing to understanding](https://jacano.github.io/blog/grokking-from-memory-to-rule/)**.

It trains a small transformer on addition modulo 53 and shows the moment when the
model stops memorizing and starts generalizing. The experiment is five C# files: the
task and the training loop in `Program.cs`, the model in `Network.cs`, the final
measurements in `Measure.cs`, the look at the stored numbers in `Inside.cs`, and the
figures in `Plot.cs`. TorchSharp carries the
automatic differentiation, so the model is one class and the training loop is a
handful of lines.

| Property | Value |
| --- | ---: |
| runtime | .NET 11 |
| dependencies | TorchSharp + libtorch |
| the data | 53 × 53 = 2,809 sums, built by `Pairs()`; no data file |
| the model | **one block, 28 dimensions, one head: 6,888 parameters** |
| a full run | **about 15 seconds** |
| result | **100% of the 2,247 unseen sums**, 1,795 of them new in both orders |

## The library

**[TorchSharp](https://github.com/dotnet/TorchSharp)** 0.107, the .NET binding of
PyTorch, with the native build of libtorch 2.10 as the NuGet package
`libtorch-cpu`. There is no C++ compiler in the loop: the native library arrives as a
package.

It is the only serious candidate in .NET for this. `Microsoft.ML.TorchSharp` is a
wrapper for specific NLP scenarios and does not expose a general layer API;
`TensorFlow.NET` is a Keras-like binding with a heavier and less predictable native
dependency; and ML.NET has no autograd for a network you define yourself.

## The model, in full

This is the whole architecture. There is no other file that describes it. The
starting point was [microgpt](https://gist.github.com/karpathy/8627fe009c40f57531cb18360106ce95),
Andrej Karpathy's minimal GPT; the block here has been cut down since, to two
tokens, one head and no position table.

```csharp
public override Tensor forward(Tensor index)
{
    Tensor x = _embed.forward(index); // [B, 2, C]

    // --- attention, one head: each token reads the other and itself -------
    Tensor h = RmsNorm(x);
    // The score of two tokens is the dot product of their two questions.
    Tensor q = _wq.forward(h);
    Tensor attentionWeights = (q.matmul(q.transpose(1, 2)) / Math.Sqrt(_width)).softmax(-1);
    // Each token takes a weighted mix of the two vectors, and one projection
    // turns the mix back into the width this block works in.
    x = x + _wo.forward(attentionWeights.matmul(_wv.forward(h)));

    // --- MLP: one hidden layer of the same width, the non-linearity, and back
    x = x + _fc2.forward(relu(_fc1.forward(RmsNorm(x))));

    // --- readout: the two vectors are added, because the answer is symmetric ---
    return _readout.forward(x.sum(new long[] { 1 })); // [B, 53]
}
```

The model reads **two tokens**, one per operand. There is no start mark, no `+` sign,
no `=` sign and no position table:

- No `+` or `=`, because they never change. They would be two rows in the embedding
  table that say the same thing at every step.
- No position table: nothing tells the model which number came first. Addition does not
  care about the order, and the readout adds the two vectors, so the model cannot learn
  an answer that depends on which number arrived first.

Two details of the code are not pieces of their own: each step adds its result back
to the vector it started from, and each step first rescales the vector so that its
entries stay in a workable range. Both are housekeeping, and neither has parameters.

That leaves four pieces: the embedding table, one attention step, one MLP and the
readout. The 6,888 parameters are:

| Piece | Parameters |
| --- | ---: |
| the table of number vectors, 53 × 28 | 1,484 |
| the three attention projections, 3 × 28 × 28 | 2,352 |
| the two MLP layers, 2 × 28 × 28 | 1,568 |
| the readout, 28 × 53 | 1,484 |
| **total** | **6,888** |

The three lines that replace the whole backward pass and the optimizer:

```csharp
Tensor loss = lossFn.forward(logits, trainY.index_select(0, index));
loss.backward();
optimiser.step();
```

## The result

The model cannot tell `a + b` from `b + a`: it has no position table, and the readout
adds the two vectors. So an unseen sum whose reverse is in the training set is not new
to it. Of the 2,247 unseen sums, 452 are **reversed** and 1,795 are **new** in both
orders. The program measures the two groups apart, and only the new sums show the rule.

![Accuracy on training, reversed and new sums against the training step. Training and reversed sums reach 95% by step 1,000 while the new sums are at 0.2%. The new sums climb to 34% at step 5,000 and 85% at step 6,000, fall back to 71% at step 8,250, and reach 100% at step 12,000.](figures/grokking-cliff.svg)

| step | training | reversed | new | all unseen | size of the weights |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1.2% | 1.5% | 2.3% | 2.1% | 6.6 |
| 750 | 91.6% | 90.7% | 0.1% | 18.3% | 18.0 |
| 1,000 | 95.7% | 95.1% | 0.2% | 19.3% | 18.0 |
| 3,000 | 97.7% | 97.3% | 1.9% | 21.1% | 16.9 |
| 4,000 | 99.1% | 98.9% | 5.9% | 24.6% | 15.9 |
| 5,000 | 99.6% | 99.6% | 33.8% | 47.0% | 14.4 |
| 6,000 | 100% | 100% | 85.2% | 88.2% | 12.9 |
| 8,250 | 93.8% | 93.8% | 70.7% | 75.3% | 13.5 |
| 12,000 | 100% | 100% | **100%** | **100%** | 11.3 |

The 20% of the unseen sums that the model gets right during the plateau are the
reversed ones. It answers almost none of the new sums until step 4,000, and all of them
at the end.

![Cross-entropy loss on the answer, on a log scale. The training loss falls to 0.4 by step 750 while the loss on the new sums climbs to 14.5 at the same step, then falls to 0.08 as the rule arrives.](figures/grokking-loss.svg)

![Two curves against the training step, each on its own axis. On the left axis the size of the weights rises from 6.6 to 18.0 in the first 750 steps, then falls to 11.3. On the right axis the accuracy on the new sums rises from 2% to 100%.](figures/grokking-norm.svg)

The figure carries two axes, one per curve. The blue line is the size of the weights
on the left axis. The red line is the accuracy on the new sums on the
right axis. The size grows while the model stores a table of answers, and it falls
as the decay pulls the weights down and the rule takes over.

The same result, sum by sum. Each small square is one of the 2,809 sums:

![Three squares of 53 by 53 sums. At step 1,000 almost every new sum is wrong. At step 5,000 a third of them are right, spread over the whole square. At step 12,000 all of them are right.](figures/grokking-sums.svg)

## The rule it finds

The embedding table holds 28 values for each number. Read down the table, each column is
a signal over the numbers 0 to 52, and such a signal is a sum of 26 waves plus a constant.
A wave that goes round `k` times in 53 numbers puts the numbers on a circle. `Inside.cs`
measures how much of the table each wave holds.

- At step 1,000 the table uses all the waves. The largest three hold 21% of it.
- At step 12,000 three waves hold 99.5% of it: `k` = 9, 14 and 8.

![The 53 numbers seen from the side of the wave with 9 turns. At step 1,000 they are scattered. At step 12,000 they form a circle, and each number is next to the one that is 6 larger.](figures/grokking-circle.svg)

On the circle of 9 turns, the next number is always 6 larger, because 9 × 6 = 54, which
is 1 modulo 53. The figure shows the table from the side of that same wave at both steps,
and each panel has its own scale.

To check that the network uses the circles, the program changes the table of the trained
network and asks the new sums again:

| seed | share of the three largest | only those three | without them | only the four largest |
| ---: | ---: | ---: | ---: | ---: |
| 42 | 99.5% | 100.0% | 1.7% | 100.0% |
| 7 | 99.5% | 100.0% | 3.8% | 100.0% |
| 1 | 98.9% | 100.0% | 2.7% | 100.0% |
| 2 | 84.0% | 56.2% | 1.2% | 100.0% |
| 3 | 89.5% | 97.7% | 1.7% | 98.9% |

Seed 2 uses four circles. One circle alone is not enough: for seed 42 it gives 4.3%.
Without weight decay the circles never form: the three largest hold 19.2% of the table at
step 1,000 and 19.6% at the end.

This shows where the numbers are and that the answers need the circles. It does not follow
the calculation through the attention step and the MLP.
[Nanda et al.](https://arxiv.org/abs/2301.05217) do that for a similar network.

## The control

Set the decay to zero and the run never gets there: `--wd 0` is the same program with
that one setting changed.

| run | reversed | new | all unseen | size of the weights |
| --- | ---: | ---: | ---: | ---: |
| with decay 0.005 | 100% | **100%** | **100%** | 11.3 |
| no decay | 100% | 0.0% | 20.1% | 37.7 |

Without the decay the model memorizes its training sums, and it never answers more than
0.2% of the new sums after step 1,000. The 20.1% of all the unseen sums are the reversed
ones. The size of the weights climbs to 38 because nothing in the run charges for it, and
the loss on the new sums reaches 74.

```bash
dotnet run -c Release -- --wd 0
```

## Reproduce it

You need the .NET SDK 11 or newer. The first build downloads libtorch, which is a
few hundred megabytes.

```bash
git clone https://github.com/jacano/grokking-modular-addition
cd grokking-modular-addition
make run
```

`make` on its own compiles and runs the style check; it does not train. `make` does not
ship with Windows, and every target has a `dotnet` form for that case: `dotnet run -c
Release` where the target says `make run`.

The run takes about 15 seconds and writes these files:

| Where | What |
| --- | --- |
| `runs/grokking.csv` | the logged numbers of every step |
| `runs/grokking-sums.csv` | every sum, its group, and whether the answer is right at steps 1,000, 5,000 and 12,000 |
| `runs/grokking-numbers.csv` | the place of each number on the largest circle, at steps 1,000 and 12,000 |
| `figures/` | the figures in this article |

Each row of `runs/grokking.csv` has nine columns:

| Column | Meaning |
| --- | --- |
| `step` | training step |
| `train_loss` | cross-entropy on the answer over the 562 training sums |
| `train_acc` | exact match on those sums |
| `test_loss` | cross-entropy on the answer over all 2,247 unseen sums |
| `test_acc` | exact match on the unseen sums |
| `param_norm` | L2 norm of all 6,888 weights: the square root of the sum of their squares |
| `reversed_acc` | exact match on the unseen sums whose reverse is a training sum |
| `new_loss` | cross-entropy on the sums that are new in both orders |
| `new_acc` | exact match on those new sums |

The repository has a `Makefile` with one target per action. `make help` lists them,
and the ones worth knowing here are:

| command | what it does |
| --- | --- |
| `make control` | the same run with the decay at zero, which never learns the rule |
| `make seeds` | the five seed runs behind the README, in `runs/seeds/` |
| `make checks` | the comparisons with one setting changed, in `runs/checks/` |
| `make figures` | redraw the five figures that come from a CSV |
| `make run ARGS="--seed 3"` | another seed, for the run that ends at 97.2% |

`dotnet run -c Release -- --help` lists every flag.

The run uses `lr = 0.01`, `wd = 0.005`, 12,000 steps of 128 sums each, and the last 2,000 steps take
the learning rate to zero, so it settles instead of ending on an oscillation. Five
seeds measured on this code end between 97.2% and 100% of the unseen sums. `make seeds`
runs all five and writes their CSVs to `runs/seeds/`:

| seed | new sums at 12,000 | all unseen at 12,000 | first checkpoint with half of the new sums |
| ---: | ---: | ---: | ---: |
| 42 | 100.0% | 100.0% | 5,500 |
| 7 | 100.0% | 100.0% | 3,500 |
| 1 | 99.9% | 99.9% | 6,750 |
| 2 | 99.2% | 99.4% | 2,250 |
| 3 | 96.5% | 97.2% | 9,750 |

The program always uses 12 threads, because the number of threads changes the order of
the additions, and so the last digits. In a run this long, that is enough to change the
result: with 4 threads, seed 3 ends near 54% of the unseen sums. With the number fixed,
a machine that asks for 1 or 4 threads repeats the numbers of this table. Another kind of
processor can still change the last digits.

## One change at a time

Each row is the run of the article with one setting changed. `make checks` repeats them,
and the data is in `runs/checks/`.

| change | new sums at 12,000 | all unseen at 12,000 |
| --- | ---: | ---: |
| none | 100.0% | 100.0% |
| no weight decay | 0.0% | 20.1% |
| batch of 32 | 43.1% | 54.6% |
| batch of 64 | 69.9% | 75.9% |
| batch of 256 | 88.6% | 90.9% |
| batch of 512 | 100.0% | 100.0% |
| default initialisation | 75.9% | 80.7% |
| AdamW | 0.4% | 20.5% |
| read the first position only | 89.4% | 91.2% |
| read the last position only | 12.1% | 17.2% |

These are single runs, so read them as large or small effects, not as exact numbers. The
batch of 256 shows why: with 4, 8 or 24 threads it ends between 95% and 99.8% of the
unseen sums.

## The end of a run

The run answers four sums it never saw, and draws the chances for one of them:

```
inference 12+35 = 47  [ok, new]  top: 47 (97%), 6 (1%), 40 (0%)
inference 7+44 = 51  [ok, new]  top: 51 (93%), 5 (1%), 39 (1%)
inference 50+50 = 47  [ok, new]  top: 47 (97%), 13 (1%), 6 (1%)
inference 0+13 = 13  [ok, new]  top: 13 (95%), 20 (2%), 32 (1%)
```

A model does not answer a question, it spreads a chance over the options. The last
figure (`figures/grokking-probabilities.svg`) is that spread for `12 + 35`, and the
right answer, 47, takes **97.3%** of the chance. Before the jump the model gives
new sums almost none: their loss is 14.5 at step 750, which is about one chance in two
million on average.

## What the framework does not do

The framework removes the arithmetic, not the decisions. You still choose the
architecture, the split, the number of steps, the learning rate and the weight
decay, and the run still has to be tuned. Four of the things this repository had to
get right:

- **The initialisation.** A framework starts an embedding at `N(0, 1)` and a linear
  layer in a uniform range. The article uses one narrow normal for every table, so
  this file sets it in a few lines. Measured by the size of the weights, the run
  then starts at 6.6. Without that initialisation the same run starts at 38 and ends
  at 80.7% of the unseen sums.
- **The decay is not the same decay.** `AdamW` subtracts the decay from the weight
  outside the update, and `Adam` adds it to the gradient, which is the form this run
  needs. With `AdamW` and `wd = 0.005` this run never jumps: it ends at 20.5% of the
  unseen sums with the parameter norm at 32, because the decay stays outside the gradient.
  With `Adam` and the decay inside the gradient, **`wd = 0.005` works**, and the
  norm settles at 11.3. Two names for the same word, two different runs.
- **The schedule.** The run wobbles while it climbs: at step 8,250 the unseen accuracy
  falls back to 75%. The last 2,000 steps take the learning rate to zero, so it ends
  on the solution instead of on a dip.
- **The readout.** Reading the answer from one of the two positions looks natural and is
  worse: the run ends at 91.2% of the unseen sums from the first position and at 17.2%
  from the last. Adding the two vectors before the readout, one extra `sum`, ends at 100%.
  It also makes the order disappear, which is right for an addition.

The framework also brings its own random numbers, so the seed decides the initial
weights and the split of the sums. Change the seed and you get a different run of the
same experiment: the jump moves and the curve changes shape, though the five seeds
measured here all end in the high nineties. The run in this repository is seed 42.

## License

MIT. See [LICENSE](LICENSE).

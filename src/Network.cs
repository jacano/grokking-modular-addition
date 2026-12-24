// The network: one block, then the readout. TorchSharp supplies every layer;
// this class supplies only the wiring.

using TorchSharp;
using TorchSharp.Modules;
using static TorchSharp.torch;
using static TorchSharp.torch.nn.functional;

namespace Grokking;

internal sealed class Network : torch.nn.Module<Tensor, Tensor>
{
    private readonly Embedding _embed;
    private readonly Linear _wq;
    private readonly Linear _wv;
    private readonly Linear _wo;
    private readonly Linear _fc1;
    private readonly Linear _fc2;
    private readonly Linear _readout;
    private readonly int _width;
    private readonly int _readoutAt;

    public Network(int vocab, int width, int readoutAt = -1) : base(nameof(Network))
    {
        _width = width;
        _readoutAt = readoutAt;
        _embed = torch.nn.Embedding(vocab, width);
        _wq = torch.nn.Linear(width, width, hasBias: false);
        _wv = torch.nn.Linear(width, width, hasBias: false);
        _wo = torch.nn.Linear(width, width, hasBias: false);
        _fc1 = torch.nn.Linear(width, width, hasBias: false);
        _fc2 = torch.nn.Linear(width, width, hasBias: false);
        _readout = torch.nn.Linear(width, vocab, hasBias: false);
        RegisterComponents();
    }

    /// <summary>The table of number vectors: one row of 28 values for each number.</summary>
    public Tensor Table => _embed.weight!;

    public override Tensor forward(Tensor index)
    {
        Tensor x = _embed.forward(index); // [B, 2, C]

        // --- attention, one head: each token reads the other and itself -------
        Tensor h = RmsNorm(x);
        // The match between two tokens is the dot product of their questions.
        Tensor q = _wq.forward(h);
        Tensor attentionWeights = (q.matmul(q.transpose(1, 2)) / Math.Sqrt(_width)).softmax(-1);
        // Each token takes a weighted mix of the two vectors, and one projection
        // turns the mix back into the width this block works in.
        x = x + _wo.forward(attentionWeights.matmul(_wv.forward(h)));

        // --- MLP: one hidden layer of the same width, the non-linearity, and back
        x = x + _fc2.forward(relu(_fc1.forward(RmsNorm(x))));

        // --- readout: the two vectors are added, because the answer is symmetric
        // Reading one position only is a comparison of the README.
        if (_readoutAt >= 0) return _readout.forward(x.select(1, _readoutAt));
        return _readout.forward(x.sum(new long[] { 1 })); // [B, answers]
    }

    /// <summary>Keep every vector in a stable range. No parameters.</summary>
    private static Tensor RmsNorm(Tensor x) =>
        x / sqrt(x.pow(2).mean(new long[] { -1 }, keepdim: true) + 1e-5);
}

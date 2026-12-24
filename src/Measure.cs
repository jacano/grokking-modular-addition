// What the trained network answers, and the figure of one answer's chances.

using TorchSharp;
using static TorchSharp.torch;

namespace Grokking;

internal static class Measure
{
    /// <summary>Print the answer for "a+b", the two runners-up, and whether the sum was trained.</summary>
    public static void Show(torch.nn.Module<Tensor, Tensor> model, string expression, HashSet<(long, long)> trained)
    {
        if (Parse(expression) is not (long a, long b)) return;
        double[] probs = Distribution(model, a, b);
        int[] ranked = [.. Enumerable.Range(0, probs.Length).OrderByDescending(i => probs[i]).Take(3)];
        string best = ranked[0] == (a + b) % Program.Modulus ? "ok" : "wrong";
        string kind = trained.Contains((a, b)) ? "trained" : trained.Contains((b, a)) ? "reversed" : "new";
        string top = string.Join(", ", ranked.Select(i => $"{i} ({probs[i] * 100:F0}%)"));
        Console.WriteLine($"inference {a}+{b} = {ranked[0]}  [{best}, {kind}]  top: {top}");
    }

    /// <summary>Draw the 53 chances the model gives to one sum, as one bar each.</summary>
    public static void Draw(torch.nn.Module<Tensor, Tensor> model, string expression, string directory)
    {
        if (Parse(expression) is not (long a, long b)) return;
        double[] probs = Distribution(model, a, b);
        int answer = (int)((a + b) % Program.Modulus);
        string path = Path.Combine(directory, "grokking-probabilities.svg");
        Plot.WriteDistribution(probs, answer, $"The chance the network gives to each answer, for {a} + {b}", path);
        Console.WriteLine($"drew {path}: {probs[answer] * 100:F1}% on {answer}");
    }

    /// <summary>One chance per answer, the way the network spreads them.</summary>
    private static double[] Distribution(torch.nn.Module<Tensor, Tensor> model, long a, long b)
    {
        using var scope = torch.NewDisposeScope();
        using (torch.no_grad())
        {
            Tensor prompt = torch.tensor(new long[] { a, b }).reshape(1, 2);
            Tensor probs = model.forward(prompt).squeeze(0).softmax(0);
            return [.. probs.data<float>().ToArray().Select(value => (double)value)];
        }
    }

    private static (long A, long B)? Parse(string expression)
    {
        string[] parts = expression.Split('+');
        if (parts.Length != 2 || !long.TryParse(parts[0].Trim(), out long a) || !long.TryParse(parts[1].Trim(), out long b))
            return null;
        return (((a % Program.Modulus) + Program.Modulus) % Program.Modulus, ((b % Program.Modulus) + Program.Modulus) % Program.Modulus);
    }
}

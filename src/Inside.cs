// What the network holds inside: which sums it gets right, and how it stores the numbers.
//
// A row of the embedding table is the list of 28 values that stands for one number.
// Read down the table, each column is a signal over the numbers 0 to 52, and any such
// signal is a sum of 26 waves plus a constant. A wave that goes round k times in 53
// numbers puts the numbers on a circle, and on a circle an addition is a turn.

using System.Globalization;
using TorchSharp;
using static TorchSharp.torch;

namespace Grokking;

internal static class Inside
{
    private const int P = Program.Modulus;
    private const int Waves = P / 2;

    /// <summary>One row per sum: its group, and whether the network answers it right at each step.</summary>
    public static void WriteSums(string path, HashSet<(long, long)> trained, SortedDictionary<int, bool[]> rightAt)
    {
        using var csv = new StreamWriter(path) { NewLine = "\n" };
        csv.WriteLine("a,b,group," + string.Join(',', rightAt.Keys.Select(step => $"right_{step}")));
        for (int a = 0; a < P; a++)
            for (int b = 0; b < P; b++)
            {
                string group = trained.Contains((a, b)) ? "training" : trained.Contains((b, a)) ? "reversed" : "new";
                csv.WriteLine($"{a},{b},{group}," + string.Join(',', rightAt.Values.Select(right => right[a * P + b] ? 1 : 0)));
            }
    }

    /// <summary>Whether the network answers each of the 2,809 sums right, in the order a * 53 + b.</summary>
    public static bool[] Right(torch.nn.Module<Tensor, Tensor> model)
    {
        using var scope = torch.NewDisposeScope();
        using (torch.no_grad())
        {
            Tensor all = torch.arange(P * P);
            Tensor a = all.div(P, RoundingMode.floor), b = all.remainder(P);
            Tensor right = model.forward(torch.stack([a, b], 1)).argmax(-1).eq((a + b).remainder(P));
            return right.data<bool>().ToArray();
        }
    }

    /// <summary>The place of each number on the largest circle of the end, at two steps.</summary>
    public static void WriteNumbers(string path, Tensor early, Tensor late)
    {
        int k = Largest(late)[0];
        (double X, double Y)[] before = Circle(early, k), after = Circle(late, k);
        using var csv = new StreamWriter(path) { NewLine = "\n" };
        csv.WriteLine("number,turns,early_x,early_y,late_x,late_y");
        for (int n = 0; n < P; n++)
            csv.WriteLine($"{n},{k},{Num(before[n].X)},{Num(before[n].Y)},{Num(after[n].X)},{Num(after[n].Y)}");
    }

    /// <summary>Print the four largest circles of the table and the share of it that each one holds.</summary>
    public static void Describe(int step, Tensor table)
    {
        double[] shares = Shares(table);
        int[] order = Largest(table);
        Console.WriteLine($"circles at step {step}: " +
                          string.Join(", ", order.Take(4).Select(k => $"{k} turns ({shares[k - 1] * 100:F1}%)")) +
                          $" | the first three together {order.Take(3).Sum(k => shares[k - 1]) * 100:F1}%");
    }

    /// <summary>Ask the new sums again with only the largest circles in the table, and with those taken out.</summary>
    public static void Test(Network model, int circles, Func<double> accuracy)
    {
        using var scope = torch.NewDisposeScope();
        using (torch.no_grad())
        {
            Tensor saved = model.Table.clone();
            int[] waves = Largest(saved)[..circles];
            model.Table.copy_(Filter(saved, waves, keep: true));
            double only = accuracy();
            model.Table.copy_(Filter(saved, waves, keep: false));
            double without = accuracy();
            model.Table.copy_(saved); // leave the network as it was
            Console.WriteLine($"new sums with only the {circles} largest: {only * 100:F1}% | without them: {without * 100:F1}%");
        }
    }

    private static int[] Largest(Tensor table)
    {
        double[] shares = Shares(table);
        return [.. Enumerable.Range(1, Waves).OrderByDescending(k => shares[k - 1])];
    }

    /// <summary>The share of the embedding table that each wave holds. The shares add up to 1.</summary>
    private static double[] Shares(Tensor table)
    {
        using var scope = torch.NewDisposeScope();
        using (torch.no_grad())
        {
            double[] power = new double[Waves];
            for (int k = 1; k <= Waves; k++) power[k - 1] = Wave(k).matmul(table).pow(2).sum().item<float>();
            double total = power.Sum();
            return [.. power.Select(p => p / total)];
        }
    }

    /// <summary>Where the 53 numbers fall when the table is seen from the side of one wave.</summary>
    private static (double X, double Y)[] Circle(Tensor table, int k)
    {
        using var scope = torch.NewDisposeScope();
        using (torch.no_grad())
        {
            // The two directions of the table that carry the wave, made perpendicular.
            Tensor sides = Wave(k).matmul(table);
            Tensor u = sides[0] / sides[0].norm();
            Tensor v = sides[1] - sides[1].dot(u) * u;
            v = v / v.norm();
            Tensor centred = table - table.mean([0], true);
            float[] x = centred.matmul(u).data<float>().ToArray(), y = centred.matmul(v).data<float>().ToArray();
            return [.. x.Zip(y, (i, j) => ((double)i, (double)j))];
        }
    }

    /// <summary>The table with only some waves left in it, or with only those taken out.</summary>
    private static Tensor Filter(Tensor table, int[] waves, bool keep)
    {
        using (torch.no_grad())
        {
            Tensor mean = table.mean([0], true), part = torch.zeros_like(table);
            foreach (int k in waves) part = part + Wave(k).t().matmul(Wave(k).matmul(table));
            return keep ? mean + part : table - part;
        }
    }

    /// <summary>The cosine and the sine that go round k times in 53 numbers, each of length 1.</summary>
    private static Tensor Wave(int k)
    {
        Tensor angle = torch.arange(P, ScalarType.Float32) * (2 * Math.PI * k / P);
        return torch.stack([angle.cos(), angle.sin()]) * Math.Sqrt(2.0 / P);
    }

    private static string Num(double value) => value.ToString("F6", CultureInfo.InvariantCulture);
}

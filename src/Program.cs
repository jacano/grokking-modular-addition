// Grokking in a tiny transformer: addition modulo 53.
//
//   dotnet run -c Release                 # train, log, draw the figures, answer
//   dotnet run -c Release -- --wd 0       # the control: no decay, no rule
//   dotnet run -c Release -- --seed 3     # another seed
//
// The model is one transformer block of 6,888 parameters. TorchSharp carries the
// autograd, the layers and the optimizer, so what is left here is what the model
// is and how it is trained. A run takes about 15 seconds, and the article is at
// https://jacano.github.io/blog/grokking-from-memory-to-rule/

using System.Globalization;
using TorchSharp;
using TorchSharp.Modules;
using static TorchSharp.torch;

namespace Grokking;

internal static class Program
{
    // Settings. The article uses exactly these values.
    internal const int Modulus = 53;            // the modulus: answers go from 0 to 52
    private const double TrainFrac = 0.2; // 20% of the sums train the model
    private const int Width = 28;         // how many numbers the vector at each position holds
    private const int Batch = 128;        // sums read per training step
    private const double Lr = 0.01;       // learning rate
    private const double Wd = 0.005;      // weight decay. It is what picks the rule over the table.
    private const int Steps = 12000;      // training steps
    private const int Anneal = 2000;      // the last N steps take the learning rate to zero
    private const int EvalEvery = 250;    // one logged row every N steps
    private const int Seed = 42;
    private const int Threads = 12;       // fixed, so every machine adds in the same order

    private const string CsvPath = "runs/grokking.csv";
    private const string SumsPath = "runs/grokking-sums.csv";       // every sum, right or wrong
    private const string NumbersPath = "runs/grokking-numbers.csv"; // where each number is stored
    private const string FigDir = "figures";

    // The steps the figures compare: memorized, half way, and the end.
    private static readonly int[] _snapshots = [1000, 5000, Steps];

    private static void Main(string[] args)
    {
        if (Array.IndexOf(args, "--help") >= 0 || Array.IndexOf(args, "-h") >= 0)
        {
            Usage();
            return;
        }

        string csvPath = StringArg(args, "out", CsvPath);

        if (Array.IndexOf(args, "--figures") >= 0)
        {
            Plot.WriteFigures(csvPath, FigDir);
            Plot.WriteInside(SumsPath, NumbersPath, FigDir);
            Console.WriteLine($"wrote the figures to {FigDir}/");
            return;
        }

        bool drawFigures = Array.IndexOf(args, "--no-figures") < 0;
        // The number of threads changes the order of the additions, and so the last digits.
        // This run is long enough to turn those digits into another result, so it is fixed.
        torch.set_num_threads((int)Flag(args, "threads", Threads));
        torch.manual_seed((int)Flag(args, "seed", Seed)); // the framework brings its own random numbers
        double wd = Flag(args, "wd", Wd);
        // The comparisons of the README. The article uses none of them.
        int batch = (int)Flag(args, "batch", Batch);
        bool frameworkInit = Array.IndexOf(args, "--framework-init") >= 0;
        int readoutAt = (int)Flag(args, "readout-at", -1);
        bool adamW = Array.IndexOf(args, "--adamw") >= 0;
        var started = DateTime.UtcNow;

        // ---- the task ----------------------------------------------------
        (Tensor allX, Tensor allY) = Pairs();
        int sums = (int)allY.shape[0];
        int cut = (int)(sums * TrainFrac + 0.5); // the first fifth trains; the rest is only measured
        Tensor trainX = allX.narrow(0, 0, cut), trainY = allY.narrow(0, 0, cut);
        Tensor testX = allX.narrow(0, cut, sums - cut), testY = allY.narrow(0, cut, sums - cut);
        // The network cannot tell a + b from b + a, so an unseen sum whose reverse is in
        // the training set is not new to it. The two groups are measured apart.
        HashSet<(long, long)> trained = Trained(trainX);
        (Tensor reversed, Tensor fresh) = SplitUnseen(testX, trained);
        Tensor reversedX = testX.index_select(0, reversed), reversedY = testY.index_select(0, reversed);
        Tensor newX = testX.index_select(0, fresh), newY = testY.index_select(0, fresh);
        Console.WriteLine($"task: addition modulo {Modulus} | {sums:N0} sums | train {cut:N0} | test {sums - cut:N0}" +
                          $" ({reversedY.shape[0]:N0} reversed, {newY.shape[0]:N0} new)");

        // ---- the network -------------------------------------------------
        var model = new Network(Modulus, Width, readoutAt);
        // The framework brings its own default initialisation: N(0,1) for an embedding,
        // a uniform range for a linear layer. This run starts every table from one narrow
        // normal instead, and that is what it needs: the same code without these
        // lines ends at 80.7% of the unseen sums instead of 100%.
        if (!frameworkInit)
            using (torch.no_grad())
                foreach ((string _, Parameter parameter) in model.named_parameters())
                    parameter.normal_(0, 0.08);
        Console.WriteLine($"network: {model.parameters().Sum(p => p.numel()):N0} params | width {Width} | one block");

        // ---- train, and log one row every EvalEvery steps ----------------
        var lossFn = new CrossEntropyLoss();
        // Adam with the decay added to the gradient, and the two betas this run was
        // tuned with. AdamW would shrink the weights after the step, and this task
        // never jumps that way: see the README.
        using optim.Optimizer optimiser = adamW
            ? optim.AdamW(model.parameters(), lr: Lr, beta1: 0.85, beta2: 0.99, weight_decay: wd)
            : optim.Adam(model.parameters(), lr: Lr, beta1: 0.85, beta2: 0.99, weight_decay: wd);
        Directory.CreateDirectory(Path.GetDirectoryName(csvPath) ?? ".");

        (double Loss, double Acc) Check(Tensor x, Tensor y)
        {
            using var scope = torch.NewDisposeScope();
            using (torch.no_grad())
            {
                Tensor logits = model.forward(x);
                double loss = lossFn.forward(logits, y).item<float>();
                double acc = logits.argmax(-1).eq(y).sum().item<long>() / (double)x.shape[0];
                return (loss, acc);
            }
        }

        // What the network is like at a few steps. Looking changes nothing in the training.
        SortedDictionary<int, bool[]> rightAt = [];
        SortedDictionary<int, Tensor> tableAt = [];

        using (var csv = new StreamWriter(csvPath)) // closed before the figures read it back
        {
            csv.NewLine = "\n";
            csv.WriteLine("step,train_loss,train_acc,test_loss,test_acc,param_norm,reversed_acc,new_loss,new_acc");

            void LogRow(int step)
            {
                (double trainLoss, double trainAcc) = Check(trainX, trainY);
                (double testLoss, double testAcc) = Check(testX, testY);
                (_, double reversedAcc) = Check(reversedX, reversedY);
                (double newLoss, double newAcc) = Check(newX, newY);
                double size = ParamSize(model);
                csv.WriteLine($"{step},{trainLoss:F6},{trainAcc:F6},{testLoss:F6},{testAcc:F6},{size:F4},{reversedAcc:F6},{newLoss:F6},{newAcc:F6}");
                csv.Flush();
                Console.WriteLine($"step {step,6} | train loss {trainLoss:F4} acc {trainAcc * 100,5:F1}% | reversed acc {reversedAcc * 100,5:F1}% | new loss {newLoss:F4} acc {newAcc * 100,5:F1}% | size {size:F3} | {(DateTime.UtcNow - started).TotalSeconds,5:F0}s");
            }

            LogRow(0);

            for (int step = 0; step < Steps; step++)
            {
                // The last steps take the learning rate to zero, so the run settles on
                // the solution it found instead of ending on a bad oscillation.
                if (step >= Steps - Anneal)
                    foreach (var group in optimiser.ParamGroups)
                        group.LearningRate = Lr * (Steps - step) / (double)Anneal;

                using var scope = torch.NewDisposeScope();
                Tensor index = torch.randint(0, trainY.shape[0], new long[] { batch });
                Tensor logits = model.forward(trainX.index_select(0, index));
                Tensor loss = lossFn.forward(logits, trainY.index_select(0, index));

                optimiser.zero_grad();
                loss.backward();   // the whole backward pass: one line
                optimiser.step();  // Adam and the decay, one line

                if ((step + 1) % EvalEvery == 0 || step == Steps - 1) LogRow(step + 1);
                if (Array.IndexOf(_snapshots, step + 1) >= 0)
                {
                    rightAt[step + 1] = Inside.Right(model);
                    tableAt[step + 1] = model.Table.detach().clone().DetachFromDisposeScope();
                }
            }
        }

        // ---- the figures, and what the network answers --------------------
        if (drawFigures)
        {
            Inside.WriteSums(SumsPath, trained, rightAt);
            Inside.WriteNumbers(NumbersPath, tableAt[_snapshots[0]], tableAt[Steps]);
            Plot.WriteFigures(csvPath, FigDir);
            Plot.WriteInside(SumsPath, NumbersPath, FigDir);
            Console.WriteLine($"wrote the figures to {FigDir}/");
        }
        foreach (int step in new[] { _snapshots[0], Steps }) Inside.Describe(step, tableAt[step]);
        foreach (int circles in new[] { 1, 3, 4 })
            Inside.Test(model, circles, () => Check(newX, newY).Acc);
        foreach (string sum in new[] { "12+35", "7+44", "50+50", "0+13" }) Measure.Show(model, sum, trained);
        if (drawFigures) Measure.Draw(model, "12+35", FigDir);
        Console.WriteLine($"total {(DateTime.UtcNow - started).TotalSeconds:F0}s");
    }

    // -----------------------------------------------------------------------

    /// <summary>Every sum once, in a shuffled order: two tokens and the number to give.</summary>
    private static (Tensor X, Tensor Y) Pairs()
    {
        // A pair is one index from 0 to 2,808: divide by 53 for the first number,
        // keep the remainder for the second.
        long[] order = torch.randperm(Modulus * Modulus).data<long>().ToArray();
        long[] tokens = new long[order.Length * 2];
        long[] answers = new long[order.Length];
        for (int i = 0; i < order.Length; i++)
        {
            long a = order[i] / Modulus, b = order[i] % Modulus;
            tokens[i * 2] = a;
            tokens[i * 2 + 1] = b;
            answers[i] = (a + b) % Modulus;
        }
        return (torch.tensor(tokens).reshape(order.Length, 2), torch.tensor(answers));
    }

    /// <summary>The pairs the network trains on.</summary>
    private static HashSet<(long, long)> Trained(Tensor trainX)
    {
        long[] tokens = trainX.contiguous().data<long>().ToArray();
        HashSet<(long, long)> pairs = [];
        for (int i = 0; i < tokens.Length; i += 2) pairs.Add((tokens[i], tokens[i + 1]));
        return pairs;
    }

    /// <summary>The rows of the unseen sums: the ones trained in the other order, and the new ones.</summary>
    private static (Tensor Reversed, Tensor Fresh) SplitUnseen(Tensor testX, HashSet<(long, long)> trained)
    {
        long[] tokens = testX.contiguous().data<long>().ToArray();
        List<long> reversed = [], fresh = [];
        for (int i = 0; i < tokens.Length; i += 2)
            (trained.Contains((tokens[i + 1], tokens[i])) ? reversed : fresh).Add(i / 2);
        return (torch.tensor(reversed.ToArray()), torch.tensor(fresh.ToArray()));
    }

    /// <summary>One number for the whole network: how large the parameters are together.</summary>
    private static double ParamSize(torch.nn.Module<Tensor, Tensor> model) =>
        Math.Sqrt((double)model.parameters().Sum(parameter => parameter.detach().pow(2).sum().item<float>()));

    /// <summary>A number from "--name value", or the fallback when the run was given none.</summary>
    private static double Flag(string[] args, string name, double fallback)
    {
        int at = Array.IndexOf(args, "--" + name);
        return at >= 0 && at + 1 < args.Length
            ? double.Parse(args[at + 1], CultureInfo.InvariantCulture)
            : fallback;
    }

    private static string StringArg(string[] args, string name, string fallback)
    {
        int at = Array.IndexOf(args, "--" + name);
        return at >= 0 && at + 1 < args.Length ? args[at + 1] : fallback;
    }

    private static void Usage()
    {
        Console.WriteLine("Usage: dotnet run -c Release -- [options]");
        Console.WriteLine("  --seed N      random seed (default 42)");
        Console.WriteLine("  --wd X        weight decay (default 0.005; 0 is the control)");
        Console.WriteLine("  --threads N   threads (default 12; another number can change the result)");
        Console.WriteLine("  --batch N     sums per training step (default 128)");
        Console.WriteLine("  --framework-init  start from the TorchSharp defaults");
        Console.WriteLine("  --readout-at N    read the answer from position 0 or 1 only");
        Console.WriteLine("  --adamw           decay outside the gradient");
        Console.WriteLine("  --out PATH    CSV path (default runs/grokking.csv)");
        Console.WriteLine("  --figures     redraw the figures that come from a CSV and exit");
        Console.WriteLine("  --no-figures  do not redraw the figures (for a seed run)");
        Console.WriteLine("  --help        show this text");
    }
}
